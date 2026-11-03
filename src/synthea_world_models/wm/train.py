"""World-model training.

AdamW with warmup and cosine decay, bf16 autocast, gradient clipping, validation loss on
fixed windows every ``eval_every`` steps (overall and per token type), early stopping on
patience, and the best checkpoint kept in the run directory.
"""

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F

from synthea_world_models.config import WorldModelConfig
from synthea_world_models.core.seeding import derive_seed
from synthea_world_models.runs import RunContext
from synthea_world_models.tokenizer.store import TokenStore, store_dir, tokenizer_path
from synthea_world_models.tokenizer.vocab import Tokenizer
from synthea_world_models.wm.data import Chunks, Windows, steps
from synthea_world_models.wm.model import GPT

CHECKPOINT = "checkpoint.pt"


def lr_at(step: int, cfg: WorldModelConfig) -> float:
    t = cfg.train
    if step < t.warmup_steps:
        return t.lr * (step + 1) / t.warmup_steps
    frac = min(1.0, (step - t.warmup_steps) / max(1, t.max_steps - t.warmup_steps))
    return t.lr * (t.min_lr_ratio + (1 - t.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * frac)))


def make_optimizer(model: GPT, cfg: WorldModelConfig, fused: bool) -> torch.optim.AdamW:
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.train.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.train.lr,
        betas=cfg.train.betas,
        fused=fused,
    )


@dataclass
class ValResult:
    loss: float
    tokens: int
    by_type: dict[str, float]


@torch.no_grad()
def evaluate(
    model: GPT,
    gpt: GPT,
    windows: Windows,
    chunks: Chunks,
    batches: list[np.ndarray],
    type_of: torch.Tensor,
    type_names: list[str],
    device: torch.device,
) -> ValResult:
    """Mean next-token loss on fixed validation windows, overall and by target token type."""
    model.eval()
    sums = torch.zeros(len(type_names), device=device, dtype=torch.float64)
    counts = torch.zeros(len(type_names), device=device, dtype=torch.float64)
    for idx in batches:
        ids, tgt = (x.to(device, non_blocking=True) for x in windows.tensors(chunks, idx))
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h, _ = model(ids)
        logits = gpt.logits(h).float()
        loss = F.cross_entropy(logits.transpose(1, 2), tgt, ignore_index=-100, reduction="none")
        m = tgt != -100
        types = type_of[tgt[m]]
        sums.index_add_(0, types, loss[m].double())
        counts.index_add_(0, types, torch.ones_like(types, dtype=torch.float64))
    model.train()
    total = float(sums.sum() / counts.sum())
    by_type = {n: float(sums[i] / counts[i]) for i, n in enumerate(type_names) if counts[i] > 0}
    return ValResult(total, int(counts.sum()), by_type)


def train(cfg: WorldModelConfig, run: RunContext, device: torch.device) -> dict[str, Any]:
    tok = Tokenizer.load(tokenizer_path(cfg.tokenizer))
    store = TokenStore.open(store_dir(cfg.tokenizer, cfg.population))
    ctx = cfg.model.context_length
    train_w = Windows(store, tok, "train", ctx)
    val_w = Windows(store, tok, "val", ctx)

    model = GPT(cfg.model, len(tok.vocab)).to(device)
    n_params = model.n_params()
    run.log(
        event="model", n_params=n_params, train_tokens=train_w.n_tokens, val_tokens=val_w.n_tokens
    )
    fwd = cast(GPT, torch.compile(model)) if cfg.train.compile else model
    opt = make_optimizer(model, cfg, fused=device.type == "cuda")

    types = tok.token_types()
    type_names = sorted(set(types))
    type_of = torch.tensor([type_names.index(t) for t in types], device=device)
    val_chunks = val_w.chunks(None)
    val_batches = val_w.micro_batches(val_chunks, cfg.train.micro_batch_tokens, None)

    best = math.inf
    best_step = -1
    bad = 0
    step = 0
    epoch = 0
    stop = False
    history: list[dict[str, Any]] = []
    t_last, tokens_since = time.perf_counter(), 0
    while not stop:
        rng = np.random.default_rng(derive_seed(cfg.seed, "epoch", epoch))
        chunks = train_w.chunks(rng)
        micro = train_w.micro_batches(chunks, cfg.train.micro_batch_tokens, rng)
        for group in steps(micro, chunks.lengths, cfg.train.tokens_per_step):
            lr = lr_at(step, cfg)
            for g in opt.param_groups:
                g["lr"] = lr
            batch = [train_w.tensors(chunks, idx) for idx in group]
            n_targets = sum(int((t != -100).sum()) for _, t in batch)
            loss_total = 0.0
            for ids, tgt in batch:
                ids, tgt = ids.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
                with torch.autocast(
                    device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    h, _ = fwd(ids)
                logits = model.logits(h).float()
                loss = (
                    F.cross_entropy(
                        logits.view(-1, logits.shape[-1]),
                        tgt.view(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    / n_targets
                )
                loss.backward()
                loss_total += float(loss.detach())
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip))
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            tokens_since += n_targets

            if step % 20 == 0:
                now = time.perf_counter()
                run.log(
                    event="train",
                    step=step,
                    epoch=epoch,
                    loss=loss_total,
                    lr=lr,
                    grad_norm=gnorm,
                    tokens_per_s=tokens_since / (now - t_last),
                )
                t_last, tokens_since = now, 0
            if step % cfg.train.eval_every == 0 or step >= cfg.train.max_steps:
                val = evaluate(
                    fwd, model, val_w, val_chunks, val_batches, type_of, type_names, device
                )
                improved = val.loss < best
                if improved:
                    best, best_step, bad = val.loss, step, 0
                    save_checkpoint(run.path(CHECKPOINT), model, cfg, step, val.loss)
                else:
                    bad += 1
                rec = {
                    "event": "val",
                    "step": step,
                    "epoch": epoch,
                    "loss": val.loss,
                    "tokens": val.tokens,
                    "by_type": val.by_type,
                    "best": best,
                }
                run.log(**rec)
                history.append(rec)
                print(
                    f"step {step} epoch {epoch} train {loss_total:.4f} val {val.loss:.4f}"
                    f"{' *' if improved else ''}",
                    flush=True,
                )
                if bad >= cfg.train.patience:
                    stop = True
                    break
            if step >= cfg.train.max_steps:
                stop = True
                break
        epoch += 1
    best_rec = next(h for h in history if h["step"] == best_step)
    return {
        "n_params": n_params,
        "steps": step,
        "epochs": epoch,
        "best_step": best_step,
        "best_val_loss": best,
        "best_val_by_type": best_rec["by_type"],
        "early_stopped": bad >= cfg.train.patience,
    }


def save_checkpoint(path: Path, model: GPT, cfg: WorldModelConfig, step: int, val: float) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "config": cfg.model_dump(mode="json"),
            "step": step,
            "val_loss": val,
            "vocab_size": model.vocab_size,
        },
        path,
    )


def load_checkpoint(run_dir: Path, device: torch.device) -> tuple[GPT, WorldModelConfig, Tokenizer]:
    ck = torch.load(run_dir / CHECKPOINT, map_location=device, weights_only=True)
    cfg = WorldModelConfig.model_validate(ck["config"])
    tok = Tokenizer.load(tokenizer_path(cfg.tokenizer))
    model = GPT(cfg.model, ck["vocab_size"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, cfg, tok
