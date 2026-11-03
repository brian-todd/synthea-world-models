"""Token strings, the fitted ``Tokenizer`` artifact, and fitting on the training split.

Token scheme:

- Prefix: ``SEX_F | SEX_M | SEX_UNK``, then ``AGE_<bucket>`` (age at the window's first token).
- Events: ``<table>:<code>`` for point and start events, ``<table>.stop:<code>`` for stops.
  Encounters carry their class: ``encounters:<class>/<code>`` and ``encounters.stop:<class>``.
  Text observations have codes ``<loinc>=<value>`` and keep them only when the LOINC code
  has few distinct values in train; otherwise they fall back to ``observations:<loinc>``.
- A numeric observation is followed by ``Q<i>``, its bin among train deciles for that code.
- A gap token ``GAP_<b>`` sits between events at different times (bins from the config).
- ``DEATH`` is terminal; there is no end-of-record token.
- Rare tokens fall back to ``<table>:UNK`` (encounters: ``encounters:<class>/UNK``).
"""

import hashlib
import itertools
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from synthea_world_models.config import TokenizerConfig

PAD = "PAD"
DEATH = "DEATH"
SEXES = {"F": "SEX_F", "M": "SEX_M"}
SEX_UNK = "SEX_UNK"
STOP_TABLES = ("encounters", "conditions", "medications", "careplans")
EVENT_TABLES = (
    "encounters",
    "conditions",
    "observations",
    "procedures",
    "immunizations",
    "medications",
    "careplans",
)
SECONDS_PER_DAY = 86_400
NEXT_KINDS = ("encounter_start", "death", "other")


def age_tokens(edges: list[int]) -> list[str]:
    names = [f"AGE_<{edges[0]}"]
    names += [f"AGE_{lo}-{hi - 1}" for lo, hi in itertools.pairwise(edges)]
    names.append(f"AGE_{edges[-1]}+")
    return names


def gap_tokens(n_edges: int) -> list[str]:
    return [f"GAP_{i}" for i in range(n_edges + 1)]


def value_tokens(n_bins: int) -> list[str]:
    return [f"Q{i}" for i in range(n_bins)]


def event_token_expr() -> pl.Expr:
    """The exact token string for an event row (before any fallback)."""
    t, k, c, cat = pl.col("table"), pl.col("kind"), pl.col("code"), pl.col("category")
    return (
        pl.when(t == "death")
        .then(pl.lit(DEATH))
        .when((t == "encounters") & (k == "stop"))
        .then(pl.concat_str(pl.lit("encounters.stop:"), cat))
        .when(t == "encounters")
        .then(pl.concat_str(pl.lit("encounters:"), cat, pl.lit("/"), c))
        .when(k == "stop")
        .then(pl.concat_str(t, pl.lit(".stop:"), c))
        .otherwise(pl.concat_str(t, pl.lit(":"), c))
    )


def fallback_exprs() -> tuple[pl.Expr, pl.Expr]:
    """First and second fallbacks when the exact token isn't in the vocabulary."""
    t, k, c, cat = pl.col("table"), pl.col("kind"), pl.col("code"), pl.col("category")
    base = c.str.split_exact("=", 1).struct.field("field_0")
    first = (
        pl.when(t == "death")
        .then(pl.lit(DEATH))
        .when((t == "encounters") & (k == "stop"))
        .then(pl.lit("encounters.stop:UNK"))
        .when(t == "encounters")
        .then(pl.concat_str(pl.lit("encounters:"), cat, pl.lit("/UNK")))
        .when((t == "observations") & c.str.contains("=", literal=True))
        .then(pl.concat_str(pl.lit("observations:"), base))
        .when(k == "stop")
        .then(pl.concat_str(t, pl.lit(".stop:UNK")))
        .otherwise(pl.concat_str(t, pl.lit(":UNK")))
    )
    second = (
        pl.when(t == "encounters")
        .then(
            pl.when(k == "stop")
            .then(pl.lit("encounters.stop:UNK"))
            .otherwise(pl.lit("encounters:UNK/UNK"))
        )
        .when(k == "stop")
        .then(pl.concat_str(t, pl.lit(".stop:UNK")))
        .otherwise(pl.concat_str(t, pl.lit(":UNK")))
    )
    return first, second


def next_kind_expr() -> pl.Expr:
    """Kind of event a gap precedes, for conditional gap durations."""
    return (
        pl.when((pl.col("table") == "encounters") & (pl.col("kind") == "start"))
        .then(pl.lit("encounter_start"))
        .when(pl.col("table") == "death")
        .then(pl.lit("death"))
        .otherwise(pl.lit("other"))
    )


@dataclass
class Tokenizer:
    """The fitted tokenizer artifact. Everything here comes from the training split."""

    config: dict[str, Any]
    vocab: list[str]
    # numeric observation code -> sorted cut points (len = n_bins - 1)
    cuts: dict[str, list[float]]
    # numeric observation code -> per bin, quantiles of train values in that bin
    value_quantiles: dict[str, list[list[float]]]
    # "<bin>|<next kind>" -> quantiles of train gap durations in seconds
    gap_quantiles: dict[str, list[float]]
    # observation code -> most common unit
    units: dict[str, str]
    # observation code -> most common category (vital-signs, laboratory, survey, ...)
    categories: dict[str, str] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.index = {t: i for i, t in enumerate(self.vocab)}
        if len(self.index) != len(self.vocab):
            raise ValueError("duplicate tokens in vocabulary")
        if len(self.vocab) > np.iinfo(np.uint16).max:
            raise ValueError("vocabulary too large for uint16 storage")
        cfg = self.config
        self.gap_edges_s = np.asarray(cfg["gap_edges_days"], dtype=float) * SECONDS_PER_DAY
        self.age_edges = list(cfg["age_edges"])
        self.age_names = age_tokens(self.age_edges)
        self.gap_names = gap_tokens(len(cfg["gap_edges_days"]))
        self.q_names = value_tokens(cfg["n_value_bins"])
        self.pad_id = self.index[PAD]
        self.death_id = self.index[DEATH]
        self.gap_ids = np.array([self.index[g] for g in self.gap_names])
        self.q_ids = np.array([self.index[q] for q in self.q_names])
        self.prefix_ids = np.array(
            [self.index[t] for t in [*SEXES.values(), SEX_UNK, *self.age_names]]
        )

    # ------------------------------------------------------------------ lookups

    def id(self, token: str) -> int:
        return self.index[token]

    def sex_id(self, sex: str | None) -> int:
        return self.index[SEXES.get(sex or "", SEX_UNK)]

    def age_id(self, age_years: float) -> int:
        b = int(np.searchsorted(self.age_edges, age_years, side="right"))
        return self.index[self.age_names[b]]

    def gap_bin(self, seconds: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.gap_edges_s, seconds, side="right")

    def is_value(self, ids: np.ndarray) -> np.ndarray:
        return np.isin(ids, self.q_ids)

    def token_types(self) -> list[str]:
        """A coarse type per token id, for per-type validation loss."""
        out = []
        for t in self.vocab:
            if t == PAD:
                out.append("pad")
            elif t.startswith(("SEX_", "AGE_")):
                out.append("prefix")
            elif t.startswith("GAP_"):
                out.append("gap")
            elif t in self.q_names:
                out.append("value")
            elif t == DEATH:
                out.append("death")
            else:
                table = t.split(":", 1)[0]
                out.append(table)
        return out

    # ------------------------------------------------------------------ io

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        d = asdict(self)
        path.write_text(json.dumps(d) + "\n")

    @classmethod
    def load(cls, path: Path) -> Tokenizer:
        return cls(**json.loads(path.read_text()))


# ---------------------------------------------------------------------- fitting


def _ids_digest(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def fit(
    events: pl.LazyFrame,
    sexes: list[str],
    train_ids: set[str],
    cfg: TokenizerConfig,
    meta: dict[str, Any] | None = None,
) -> Tokenizer:
    """Fit the vocabulary, value bins, and gap and value distributions.

    ``events`` must contain only training patients; anything else raises. ``events`` must be
    sorted by ``patient_id, time, ord`` (as written by the pipeline).
    """
    stray = (
        events.filter(~pl.col("patient_id").is_in(list(train_ids)))
        .select(pl.len())
        .collect()
        .item()
    )
    if stray:
        raise ValueError(f"fit got {stray} events from patients outside the training split")

    ev = events.select(
        "patient_id", "time", "table", "code", "value", "unit", "kind", "category", "ord"
    )
    toks = ev.with_columns(event_token_expr().alias("token"))

    # ---- vocabulary
    counts = toks.group_by("token").agg(pl.len().alias("n")).collect()
    count_of = dict(zip(counts["token"], counts["n"], strict=True))
    text = (
        toks.filter(
            (pl.col("table") == "observations") & pl.col("code").str.contains("=", literal=True)
        )
        .with_columns(pl.col("code").str.split_exact("=", 1).struct.field("field_0").alias("base"))
        .group_by("base")
        .agg(pl.col("code").n_unique().alias("n_values"), pl.len().alias("n"))
        .collect()
    )
    categorical_text = {
        b for b, k in zip(text["base"], text["n_values"], strict=True) if k <= cfg.max_text_values
    }
    base_counts = dict(zip(text["base"], text["n"], strict=True))

    keep: dict[str, int] = {}
    for tok, n in count_of.items():
        if n < cfg.min_code_count or tok == DEATH:
            continue
        if tok.startswith("observations:") and "=" in tok:
            base = tok.split(":", 1)[1].split("=", 1)[0]
            if base not in categorical_text:
                continue
        keep[tok] = n
    # Fallback base tokens for text observations (sum over their values).
    for base, n in base_counts.items():
        tok = f"observations:{base}"
        total = n + count_of.get(tok, 0)
        if total >= cfg.min_code_count:
            keep[tok] = max(keep.get(tok, 0), total)

    classes = sorted(
        ev.filter(pl.col("table") == "encounters")
        .select(pl.col("category").unique())
        .collect()["category"]
        .drop_nulls()
        .to_list()
    )
    unk = [f"{t}:UNK" for t in EVENT_TABLES if t != "encounters"]
    unk += [f"{t}.stop:UNK" for t in STOP_TABLES if t != "encounters"]
    unk += [f"encounters:{c}/UNK" for c in classes] + ["encounters:UNK/UNK", "encounters.stop:UNK"]
    specials = [PAD, *SEXES.values(), SEX_UNK, *age_tokens(cfg.age_edges)]
    specials += gap_tokens(len(cfg.gap_edges_days)) + value_tokens(cfg.n_value_bins) + [DEATH]
    specials += unk
    events_sorted = sorted((t for t in keep if t not in specials), key=lambda t: (-keep[t], t))
    vocab = specials + events_sorted

    # ---- numeric value bins (per observation code in the vocabulary)
    numeric = ev.filter((pl.col("table") == "observations") & pl.col("value").is_not_null())
    probs = np.linspace(0, 1, cfg.n_value_bins + 1)[1:-1]
    qs = (
        numeric.group_by("code")
        .agg(
            pl.len().alias("n"),
            *[
                pl.col("value").quantile(float(p), "linear").alias(f"q{i}")
                for i, p in enumerate(probs)
            ],
        )
        .collect()
    )
    cuts: dict[str, list[float]] = {}
    for row in qs.iter_rows(named=True):
        if f"observations:{row['code']}" not in keep:
            continue
        c = sorted({float(row[f"q{i}"]) for i in range(len(probs))})
        cuts[row["code"]] = c
    cut_table = pl.DataFrame(
        {"code": list(cuts), "cuts": [cuts[c] for c in cuts]},
        schema={"code": pl.String, "cuts": pl.List(pl.Float64)},
    )
    vals = numeric.select("code", "value").collect().join(cut_table, on="code", how="inner")
    value_quantiles: dict[str, list[list[float]]] = {}
    vq = np.linspace(0, 1, cfg.value_quantiles)
    for (code,), g in vals.group_by(["code"]):
        c = np.asarray(cuts[code])
        v = g["value"].to_numpy()
        b = np.searchsorted(c, v, side="right")
        per_bin = []
        for i in range(len(c) + 1):
            vi = v[b == i]
            per_bin.append(np.quantile(vi, vq).tolist() if len(vi) else [])
        value_quantiles[code] = per_bin

    # ---- units
    unit_rows = (
        ev.filter((pl.col("table") == "observations") & pl.col("unit").is_not_null())
        .group_by("code", "unit")
        .agg(pl.len().alias("n"))
        .sort(["code", "n", "unit"], descending=[False, True, False])
        .group_by("code", maintain_order=True)
        .first()
        .collect()
    )
    units = dict(zip(unit_rows["code"], unit_rows["unit"], strict=True))
    cat_rows = (
        ev.filter((pl.col("table") == "observations") & pl.col("category").is_not_null())
        .group_by("code", "category")
        .agg(pl.len().alias("n"))
        .sort(["code", "n", "category"], descending=[False, True, False])
        .group_by("code", maintain_order=True)
        .first()
        .collect()
    )
    categories = dict(zip(cat_rows["code"], cat_rows["category"], strict=True))

    # ---- gaps: one per change of timestamp, keyed by the kind of the first event after it
    new_time = (pl.col("patient_id") != pl.col("patient_id").shift(1)) | (
        pl.col("time") != pl.col("time").shift(1)
    )
    firsts = (
        ev.filter(new_time.fill_null(True))
        .with_columns(
            (pl.col("time") - pl.col("time").shift(1).over("patient_id"))
            .dt.total_seconds()
            .alias("gap_s"),
            next_kind_expr().alias("next_kind"),
        )
        .filter(pl.col("gap_s").is_not_null())
        .select("gap_s", "next_kind")
        .collect()
    )
    edges = np.asarray(cfg.gap_edges_days, dtype=float) * SECONDS_PER_DAY
    gs = firsts["gap_s"].to_numpy().astype(float)
    nk = firsts["next_kind"].to_numpy()
    gb = np.searchsorted(edges, gs, side="right")
    gq = np.linspace(0, 1, cfg.gap_quantiles)
    gap_q: dict[str, list[float]] = {}
    gap_n: dict[str, int] = {}
    for b in range(len(edges) + 1):
        pool = gs[gb == b]
        if len(pool) == 0:
            raise ValueError(f"no train gaps in bin {b}")
        gap_q[f"{b}|*"] = np.quantile(pool, gq).tolist()
        gap_n[f"{b}|*"] = len(pool)
        for k in NEXT_KINDS:
            sub = gs[(gb == b) & (nk == k)]
            gap_n[f"{b}|{k}"] = len(sub)
            src = sub if len(sub) >= cfg.min_gap_pool else pool
            gap_q[f"{b}|{k}"] = np.quantile(src, gq).tolist()

    meta = dict(meta or {})
    meta |= {
        "n_train_patients": len(train_ids),
        "train_ids_sha256": _ids_digest(list(train_ids)),
        "gap_pool_sizes": gap_n,
        "n_text_codes_categorical": len(categorical_text),
        "sexes_seen": sorted(set(sexes)),
    }
    return Tokenizer(
        config=cfg.model_dump(mode="json"),
        vocab=vocab,
        cuts=cuts,
        value_quantiles=value_quantiles,
        gap_quantiles=gap_q,
        units=units,
        categories=categories,
        meta=meta,
    )
