"""Print rows of configs/plan.json for the shell drivers (no jq needed).

    python scripts/plan.py runs    [panel ...]   ->  panel<TAB>run<TAB>config
    python scripts/plan.py measure [panel ...]   ->  panel<TAB>run<TAB>config<TAB>step
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plan = json.load(open(os.path.join(HERE, "configs", "plan.json")))
mode, panels = sys.argv[1], set(sys.argv[2:])
known = {p["panel"] for p in plan}
unknown = panels - known
if unknown:
    sys.exit(f"unknown panel(s) {sorted(unknown)}; known: {sorted(known)}")
for p in plan:
    if panels and p["panel"] not in panels:
        continue
    if mode == "runs":
        print(p["panel"], p["run"], p["config"], sep="\t")
    else:
        for s in p["measure_steps"]:
            print(p["panel"], p["run"], p["config"], s, sep="\t")
