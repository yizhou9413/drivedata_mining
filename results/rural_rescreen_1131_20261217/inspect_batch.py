"""Rebuild three-frame grids for the reviewed shortlist."""

from frames import ROOT, render
from concurrent.futures import ThreadPoolExecutor
import json

if __name__ == "__main__":
    groups = json.loads((ROOT / "shortlist.json").read_text())
    with ThreadPoolExecutor(5) as pool:
        tasks = [
            pool.submit(render, ids, (0, 1, 2), 238, 2, 20, name) for name, ids in groups.items()
        ]
        for task in tasks:
            task.result()
