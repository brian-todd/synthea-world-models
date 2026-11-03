"""Can an outcome be simulated, and what does tokenization cost it?

The world model only ever sees tokens, so a simulated future can satisfy an outcome only
through tokens that decode to matching events. Three checks per outcome:

1. **Tokens**: the vocabulary tokens that can decode to a matching event. None means the
   outcome can't be simulated (its codes all fall back to UNK, for example).
2. **Coverage**: the share of real matching events (train split) whose exact token is in the
   vocabulary rather than an UNK fallback.
3. **Agreement**: label each real future twice, from the raw events and from its tokens
   decoded back to events (exact token times, values drawn within their decile bins), and
   compare. This is the ceiling a perfect world model could reach on this outcome.

For value thresholds, the decile bin that contains each threshold is reported: if a threshold
falls inside a bin, the within-bin draw decides the label.
"""

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl

from synthea_world_models.core.events import Event, Role
from synthea_world_models.core.seeding import derive_seed
from synthea_world_models.tasks.spec import EventMatcher, OutcomeSpec
from synthea_world_models.tokenizer.codec import decode, parse_token
from synthea_world_models.tokenizer.store import TokenStore
from synthea_world_models.tokenizer.vocab import DEATH, Tokenizer, event_token_expr
from synthea_world_models.wm.simulate import TokenTables

T0 = datetime(2000, 1, 1, tzinfo=UTC)


def matching_tokens(m: EventMatcher, tok: Tokenizer) -> list[str]:
    """Tokens that can decode to an event matching ``m``, ignoring its value range.

    Encounter stops decode with the code of the open encounter, so their code isn't
    checked. Observations decode with the category the tokenizer stores for their code.
    """
    loose = m.model_copy(update={"value_min": None, "value_max": None})
    any_code = loose.model_copy(update={"codes": None})
    out = []
    for t in tok.vocab:
        if ":" not in t and t != DEATH:
            continue
        table, kind, code, cat = parse_token(t)
        enc_stop = table == "encounters" and kind == "stop"
        if code == "UNK" and not enc_stop:
            continue
        if table == "observations":
            cat = tok.categories.get(code)
        e = Event("p", T0, table, code, kind=kind, category=cat)
        if (any_code if enc_stop else loose).matches(e):
            out.append(t)
    return out


def coverage(events: pl.DataFrame, m: EventMatcher, tok: Tokenizer) -> dict[str, Any]:
    """Share of matching real events whose exact token is in the vocabulary."""
    hit = events.filter(m.expr())
    if hit.is_empty():
        return {"events": 0, "patients": 0, "with_token": None}
    exact = hit.select(event_token_expr().is_in(list(tok.index)).alias("ok"))["ok"]
    return {
        "events": hit.height,
        "patients": hit["patient_id"].n_unique(),
        "with_token": float(exact.cast(pl.Float64).to_numpy().mean()),
    }


def threshold_bins(m: EventMatcher, tok: Tokenizer) -> list[dict[str, Any]]:
    """For each code with a value threshold: the bin holding the threshold, and how much of
    that bin's train distribution lies on the outcome side of it."""
    if not m.has_value_range or m.codes is None:
        return []
    out = []
    for code in m.codes:
        cuts = tok.cuts.get(code)
        if cuts is None:
            out.append({"code": code, "binned": False})
            continue
        for side, v in (("min", m.value_min), ("max", m.value_max)):
            if v is None:
                continue
            b = int(np.searchsorted(cuts, v, side="right"))
            q = np.asarray(tok.value_quantiles[code][b], dtype=float)
            on_cut = bool(np.isclose(cuts, v).any())
            share = float((q >= v).mean() if side == "min" else (q <= v).mean())
            out.append(
                {
                    "code": code,
                    "side": side,
                    "threshold": v,
                    "bin": b,
                    "cuts": cuts,
                    "on_cut": on_cut,
                    "bin_share_on_outcome_side": share,
                }
            )
    return out


def agreement(
    rows: pl.DataFrame,
    outcomes: list[OutcomeSpec],
    store: TokenStore,
    tok: Tokenizer,
    roles: Mapping[str, Role],
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Raw-event labels (columns of ``rows``) vs labels from decoded real tokens."""
    tables = TokenTables(tok)
    compiled = [o.compile() for o in outcomes]
    h = max(o.horizon_days for o in outcomes)
    dec = {o.name: [] for o in outcomes}
    for pid, t in rows.select("patient_id", "index_time").iter_rows():
        tokens, times = store.patient(pid)
        s = int(t.timestamp())
        a = int(np.searchsorted(times, s, side="right"))
        b = int(np.searchsorted(times, s + h * 86_400, side="right"))
        rng = np.random.default_rng(derive_seed(seed, "audit", pid, s))
        d = decode(
            np.asarray(tokens[a:b]),
            t,
            pid,
            tok,
            roles,
            rng,
            tables.open_encounters(np.asarray(tokens[:a])),
            times=np.asarray(times[a:b]),
        )
        for o in compiled:
            dec[o.name].append(o.label(t, d.events))
    out = {}
    for o in outcomes:
        raw = rows[o.name].to_numpy()
        tk = np.asarray(dec[o.name], dtype=bool)
        both = int((raw & tk).sum())
        out[o.name] = {
            "index_times": len(raw),
            "raw_positive": int(raw.sum()),
            "decoded_positive": int(tk.sum()),
            "agreement": float((raw == tk).mean()) if len(raw) else None,
            "decoded_given_raw": both / int(raw.sum()) if raw.any() else None,
            "raw_given_decoded": both / int(tk.sum()) if tk.any() else None,
        }
    return out


def audit_sample(rows: pl.DataFrame, n: int, seed: int = 0) -> pl.DataFrame:
    """Up to ``n`` rows chosen by hash key, independent of row order."""
    if rows.height <= n:
        return rows
    keys = [
        derive_seed(seed, "audit-sample", p, t.isoformat())
        for p, t in rows.select("patient_id", "index_time").iter_rows()
    ]
    return (
        rows.with_columns(pl.Series("_k", keys, dtype=pl.UInt64))
        .sort("_k")
        .head(n)
        .drop("_k")
        .sort("patient_id", "index_time")
    )
