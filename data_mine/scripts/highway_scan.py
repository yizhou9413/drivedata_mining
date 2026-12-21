#!/usr/bin/env python3
"""Dispatch the three highway scenario screens."""

KINDS = ("highway_go_straight", "highway_straight_lane_change", "roundabout")


def main(kind):
    if kind not in KINDS:
        raise ValueError(f"Unknown highway scenario {kind!r}. Expected one of {KINDS}.")
    if kind == "highway_go_straight":
        from filter_highway_map import main as run
    elif kind == "highway_straight_lane_change":
        from filter_highway_straight_lane_change import main as run
    else:
        from filter_roundabout_map import main as run
    return run(kind)
