"""Standalone full-clip pure-vision video summarization and tagging package."""

from .taxonomy import ClipTagRecord, TAXONOMY_SPEC
from .sources import ClipItem, load_clip_items

__all__ = [
    "ClipItem",
    "ClipTagRecord",
    "TAXONOMY_SPEC",
    "load_clip_items",
]
