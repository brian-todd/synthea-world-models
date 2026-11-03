"""Order-independent seed derivation.

Seeds are derived from stable identifiers rather than drawn in processing order, so results
don't depend on row order or batch composition. Python's ``hash()`` is salted per process,
so it is never used for this.
"""

import hashlib


def derive_seed(*parts: object) -> int:
    """Return a 63-bit seed from ``parts``, stable across processes and platforms.

    Parts are converted with ``str`` and joined with a separator that can't appear in them
    unescaped, so ``("a", "bc")`` and ``("ab", "c")`` give different seeds.
    """
    encoded = "\x1f".join(str(p).replace("\\", "\\\\").replace("\x1f", "\\x1f") for p in parts)
    digest = hashlib.sha256(encoded.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") >> 1
