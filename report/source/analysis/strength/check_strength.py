"""Verify recorded strength sweeps and their four controls without loading models."""
import csv
import json
from itertools import product
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
INIT = ("off", "i25", "i50", "i75", "init")
MID = ("init", "m25", "m50", "m75", "full")
LEVELS = (0, 0.25, 0.5, 0.75, 1)
METRICS = ("r16", "r32", "r128", "other_r16", "margin16", "clip100")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def index(rows, keys):
    data = {(r["ref_id"], r["prompt_id"], r["seed"], r["condition"]): r for r in rows}
    require(len(data) == len(rows) and data.keys() == keys, "Missing, extra or duplicate rows")
    return data


def verify(protocol, rows, summaries, previous):
    conditions = {name: [a, 0] for name, a in zip(INIT, LEVELS)}
    conditions.update({name: [1, a] for name, a in zip(MID, LEVELS)})
    conditions["mid"] = [0, 1]
    require(protocol["conditions"] == conditions, "Unexpected strength settings")
    refs, prompts, seeds = protocol["crop_xyxy"], protocol["prompts"], protocol["seeds"]
    require(len(refs) == 8 and len(prompts) == 2 and sorted(seeds) == [42, 123], "Case design")
    axes = (refs, prompts, tuple(map(str, seeds)))
    scores = index(rows, set(product(*axes, conditions)))
    controls = index(previous, set(product(*axes, ("off", "init", "mid", "full"))))
    outputs = {}
    for key, row in scores.items():
        ref, prompt, seed, mode = key
        owner = "shared" if mode == "off" else ref
        path = f"outputs/{owner}__{prompt}__{seed}__{mode}.png"
        require(row["prompt"] == prompts[prompt] and row["output_path"] == path, key)
        pair = row["output_sha256"], float(row["clip100"])
        require(outputs.setdefault(path, pair) == pair, f"Inconsistent shared control: {path}")
        values = [float(row[m]) for m in METRICS]
        require(all(abs(x) <= b + 1e-9 for x, b in zip(values, (1, 1, 1, 1, 2, 100))), key)
        require(abs(values[0] - values[3] - values[4]) < 1e-9, f"Bad margin: {key}")
        if key in controls:
            old = controls[key]
            require(row["output_sha256"] == old["output_sha256"], f"Output changed: {key}")
            for m in METRICS:
                # Allow small FP32 differences when CLIP images are batched differently.
                tol = 1e-4 if m == "clip100" else 1e-9
                require(abs(float(row[m]) - float(old[m])) <= tol, f"{m} changed: {key}")
    require(len(outputs) == len({v[0] for v in outputs.values()}) == 292, "Distinct outputs")
    table = {r["condition"]: r for r in summaries}
    require(len(summaries) == 10 and table.keys() == conditions.keys(), "Summary rows")
    means = {}
    for mode, summary in table.items():
        group = [r for r in rows if r["condition"] == mode]
        count = len({r["output_path"] for r in group})
        require(int(summary["n"]) == len(group) == 32 and int(summary["unique_outputs"]) == count, mode)
        means[mode] = {m: mean(float(r[m]) for r in group) for m in METRICS}
        for m, value in means[mode].items():
            require(abs(value - float(summary[m])) < 1e-9, f"Wrong mean: {mode} {m}")
    return means


if __name__ == "__main__":
    results = verify(json.loads((ROOT / "protocol.json").read_text(encoding="utf-8-sig")),
                     read_csv(ROOT / "scores.csv"), read_csv(ROOT / "by_condition.csv"),
                     read_csv(ROOT.parent / "extra" / "scores.csv"))
    print("Verified 320 scores, 292 distinct outputs and 128 shared endpoint rows.")
    for title, modes in (("Initialization (mid = 0)", INIT), ("Mid-block (init = 1)", MID)):
        print(f"\n{title}\nstrength    mode        r16   margin16    clip100")
        for level, mode in zip(LEVELS, modes):
            r = results[mode]
            print(f"{level:8.2f} {mode:>7} {r['r16']:10.6f} {r['margin16']:10.6f} {r['clip100']:10.6f}")
