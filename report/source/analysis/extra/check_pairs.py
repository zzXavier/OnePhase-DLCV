"""Check matched contrasts in Table 3. Counts are descriptive, not independent trials."""
import csv
from itertools import combinations, product
from pathlib import Path
from statistics import mean

REFERENCES = ("astronaut", "chelsea", "coffee", "camera", "rocket", "eagle", "earth", "owl")
CASES = tuple(product(REFERENCES, ("desert", "falls"), ("42", "123")))
BASELINES = ("init", "mid", "off")
METRICS = ("r16", "margin16", "clip100")


def read_scores(rows):
    missing = set(product(CASES, (*BASELINES, "full")))
    scores, controls, hashes = {}, {}, set()
    for row in rows:
        case = row["ref_id"], row["prompt_id"], row["seed"]
        key = case, row["condition"]
        if key not in missing:
            raise ValueError(f"Duplicate or unexpected row: {key}")
        missing.remove(key)
        values = {m: float(row[m]) for m in METRICS}
        for m, limit in zip(METRICS, (1, 2, 100)):
            if not abs(values[m]) <= limit + 1e-9:
                raise ValueError(f"Invalid {m} for {key}")
        scores[key] = values
        hashes.add(row["output_sha256"])
        if row["condition"] == "off":
            control = row["output_sha256"], values["clip100"]
            if controls.setdefault(case[1:], control) != control:
                raise ValueError(f"Inconsistent shared control: {case[1:]}")
    if missing:
        raise ValueError(f"Missing {len(missing)} rows, including {min(missing)}")
    if len(hashes) != 100:
        raise ValueError("Expected 4 shared controls and 96 other distinct outputs")
    return scores


def summarize(scores, baseline):
    diff = {c: {m: scores[c, "full"][m] - scores[c, baseline][m] for m in METRICS}
            for c in CASES}
    print(f"\nfull - {baseline} ({len(diff)} matched cases)")
    print("metric      mean delta   up  down  tied")
    for m in METRICS:
        values = [d[m] for d in diff.values()]
        up = sum(v > 0 for v in values)
        down = sum(v < 0 for v in values)
        print(f"{m:10} {mean(values):+11.6f} {up:4} {down:5} {values.count(0):5}")
    print("joint changes              all up  all down")
    for group in (*combinations(METRICS, 2), METRICS):
        up = sum(all(d[m] > 0 for m in group) for d in diff.values())
        down = sum(all(d[m] < 0 for m in group) for d in diff.values())
        print(f"{'+'.join(group):26} {up:6} {down:9}")
    if baseline == "init":
        print("\nMean full - init across two prompts and two seeds per reference")
        print("reference          r16    margin16     clip100")
        for ref in REFERENCES:
            group = [d for c, d in diff.items() if c[0] == ref]
            print(f"{ref:10}", *(f"{mean(d[m] for d in group):+11.6f}" for m in METRICS))


if __name__ == "__main__":
    with Path(__file__).with_name("scores.csv").open(encoding="utf-8-sig", newline="") as f:
        data = read_scores(csv.DictReader(f))
    print(f"Verified {len(data)} rows across {len(CASES)} matched cases.")
    for mode in BASELINES:
        summarize(data, mode)
