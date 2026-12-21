#!/usr/bin/env python3
"""Top-level reusable CLI entrypoint for 乡道 (rural_road) scenario screening.

By default screens the 3 human-label CSVs (human_label_63k.csv, human_label_ruqi.csv,
human_label_shujutang.csv) and exports results/human_label_3csv_mining/rural_road.csv
strictly disjoint from highway_go_straight / highway_straight_lane_change / roundabout.

Pass one or more --input-csv paths to run the same rural_road filter on any other CSV.
"""
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR / "human_label_3csv"))

from mine_rural_road_3csv import main  # noqa: E402

if __name__ == "__main__":
    main()
