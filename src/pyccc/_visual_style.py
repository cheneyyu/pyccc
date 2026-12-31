from __future__ import annotations

from collections.abc import Iterable
from typing import TypeVar


Label = TypeVar("Label")

# Keep the established first eight pyccc colors, then extend the sequence so
# dense cell atlases receive the same deterministic colors in every backend.
CELL_COLORS = (
    "#9a5b4f",
    "#2c7fb8",
    "#8dd3c7",
    "#fdb462",
    "#7b6bb1",
    "#4daf4a",
    "#e78ac3",
    "#a6cee3",
    "#b3a2c8",
    "#fb9a99",
    "#1f78b4",
    "#33a02c",
    "#ff7f00",
    "#6a3d9a",
    "#b15928",
    "#cab2d6",
    "#ffff99",
    "#b2df8a",
    "#fdbf6f",
    "#e31a1c",
)

PROB_COLORS = (
    "#5e4fa2",
    "#3288bd",
    "#66c2a5",
    "#abdda4",
    "#e6f598",
    "#ffffbf",
    "#fee08b",
    "#fdae61",
    "#f46d43",
    "#d53e4f",
    "#9e0142",
)
EXPR_COLORS = ("#f7f7f7", "#fee8c8", "#fdbb84", "#e34a33", "#7f0000")

DIFF_LOW = "#2b6cb0"
DIFF_MID = "#f7f7f7"
DIFF_HIGH = "#b8323b"
INK = "#202124"
MUTED = "#6b7280"
PANEL_BG = "#fbfbfd"
TERMINAL_COLOR = MUTED


def categorical_palette(labels: Iterable[Label], *, offset: int = 0) -> dict[Label, str]:
    """Return a deterministic categorical palette while preserving label order."""

    unique = list(dict.fromkeys(labels))
    return {
        label: CELL_COLORS[(offset + index) % len(CELL_COLORS)]
        for index, label in enumerate(unique)
    }
