"""Recompute Table 3 from scored cases with only the Python standard library."""
import csv
from pathlib import Path
from statistics import mean
from itertools import product
import json

root = Path(__file__).resolve().parent
with (root/"scores.csv").open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))
with (root/"by_condition.csv").open(encoding="utf-8-sig", newline="") as f:
    summary = {r["condition"]:r for r in csv.DictReader(f)}
proto = json.loads((root.parent/"protocol.json").read_text(encoding="utf8"))
design = set(product(proto["crop_xyxy"], proto["prompts"], proto["seeds"], proto["conditions"]))
keys = {(r["ref_id"],r["prompt_id"],int(r["seed"]),r["condition"]) for r in rows}
assert keys == design and len(keys) == len(rows) == 128
assert len({r["output_path"] for r in rows}) == 100
print("condition  r16      margin16   clip100")
for mode in ("off", "mid", "init", "full"):
    subset = [r for r in rows if r["condition"] == mode]
    assert len(subset) == 32
    assert len({r["output_sha256"] for r in subset}) == (4 if mode == "off" else 32)
    values = []
    for metric in ("r16","margin16","clip100"):
        value = mean(float(r[metric]) for r in subset)
        assert abs(value - float(summary[mode][metric])) < 1.e-10
        values.append(0.0 if abs(value) < 1.e-12 else value)
    print(f"{mode:8} {values[0]: .3f}    {values[1]: .3f}    {values[2]:.2f}")
