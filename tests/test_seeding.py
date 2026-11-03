from hypothesis import given
from hypothesis import strategies as st

from synthea_world_models.core.seeding import derive_seed


def test_stable_value() -> None:
    # Pinned so an accidental change to the derivation (which would silently change every
    # sampled index time and simulation) fails loudly.
    assert derive_seed(0, "patient-a") == derive_seed(0, "patient-a")
    assert derive_seed(0, "patient-a") == 8311026121720915454


def test_part_boundaries_matter() -> None:
    assert derive_seed("a", "bc") != derive_seed("ab", "c")
    assert derive_seed("a\x1fb") != derive_seed("a", "b")


@given(st.lists(st.text(), max_size=4))
def test_range(parts: list[str]) -> None:
    assert 0 <= derive_seed(*parts) < 2**63
