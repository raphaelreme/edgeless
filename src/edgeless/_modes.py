"""Boundary-mode vocabulary shared across the convolution pipeline.

``mode``: 'ignore' (no data outside), 'constant' (outside = cval),
'reflect' (d c b a | a b c d | d c b a), 'mirror' (d c b | a b c d | c b a),
'nearest' (a a a | a b c d | d d d), 'wrap' (a b c d | a b c d | a b c d).
The ndimage 'grid-*' aliases are accepted.
"""

from __future__ import annotations

from typing import Literal, TypeAlias

PaddingMode: TypeAlias = Literal[
    "ignore", "reflect", "constant", "nearest", "mirror", "wrap", "grid-constant", "grid-mirror", "grid-wrap"
]

_MODE_ALIASES: dict[PaddingMode, PaddingMode] = {
    "ignore": "ignore",
    "constant": "constant",
    "grid-constant": "constant",
    "reflect": "reflect",
    "grid-mirror": "reflect",
    "mirror": "mirror",
    "nearest": "nearest",
    "wrap": "wrap",
    "grid-wrap": "wrap",
}
