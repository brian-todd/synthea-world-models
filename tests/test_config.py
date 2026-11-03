from pathlib import Path

import pytest
from pydantic import ValidationError

from synthea_world_models.config import CONFIG_DIR, SyntheaConfig, load_config, load_synthea_config


def test_synthea_config_loads() -> None:
    cfg = load_synthea_config()
    assert set(cfg.populations) == {"dev", "main", "ood"}
    assert cfg.populations["ood"].state != cfg.populations["main"].state
    seeds = [(p.seed, p.clinician_seed) for p in cfg.populations.values()]
    assert len(set(seeds)) == len(seeds)


def test_unknown_keys_rejected(tmp_path: Path) -> None:
    text = (CONFIG_DIR / "synthea.toml").read_text() + '\nunexpected = "x"\n'
    # Top-level key appended after a table lands inside that table; either way it must fail.
    path = tmp_path / "bad.toml"
    path.write_text(text)
    with pytest.raises(ValidationError):
        load_config(SyntheaConfig, path)
