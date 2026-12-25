"""Score the fixed OnePhase experiment locally. No weights are fetched.

Paths in CSV files are relative to this script. --clip and --results resolve
relative to the invoking directory. --check-only never imports the CLIP model.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "protocol.json"
MANIFEST = ROOT / "inputs/sources.csv"
P = json.loads(PROTOCOL.read_text(encoding="utf-8-sig"))
REFS = list(P["crop_xyxy"])
GRIDS = (P["primary_grid"], *P["other_grids"])
METRICS = ("r16", "r32", "r128", "other_r16", "margin16", "clip100")
SHARING = ("For off, a single text-only output per prompt and seed is scored "
           "against every reference. Repeated rows are not independent generations.")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plan():
    sources = read_csv(MANIFEST)
    src = {s["id"]: s for s in sources}
    require(len(src) == len(sources) == 8 and set(src) == set(REFS), "Reference IDs")
    require(GRIDS == (16, 32, 128) and P["conditions"]["off"] == [0, 0], "Protocol")
    for ref, prompt, seed, mode in itertools.product(REFS, P["prompts"], P["seeds"], P["conditions"]):
        generated_for = "shared" if mode == "off" else ref
        yield dict(ref_id=ref, prompt_id=prompt, seed=seed, condition=mode,
                   prompt=P["prompts"][prompt], generated_for=generated_for,
                   source_path="inputs/" + src[ref]["filename"], source_sha256=src[ref]["sha256"],
                   ref_path=f"refs/{ref}.png",
                   output_path=f"outputs/{generated_for}__{prompt}__{seed}__{mode}.png")


def block_means(gray, n):
    """Exact area-weighted averages including fractional cell boundaries."""
    side = len(gray)
    require(gray.shape == (side, side), "Expected a square crop or output")
    if side % n == 0:
        return gray.reshape(n, side // n, n, side // n).mean(axis=(1, 3)).ravel()
    edges = np.linspace(0, side, n + 1)
    x = np.arange(side)
    overlap = np.minimum(x + 1, edges[1:, None]) - np.maximum(x, edges[:-1, None])
    w = np.maximum(0, overlap) * (n / side)
    return (w @ gray @ w.T).ravel()


def vectors(rgb):
    # Center and unit-normalize only the grid vectors to compute Pearson r.
    gray = np.asarray(rgb, dtype=np.float64) @ [0.299, 0.587, 0.114]
    result = []
    for n in GRIDS:
        cells = block_means(gray, n)
        centered = cells - cells.mean()
        norm = np.linalg.norm(centered)
        require(norm > 1e-10, f"Undefined correlation at grid size {n}")
        result.append(centered / norm)
    return result


def structure(rows):
    hashes = {}
    for row in rows:
        for kind in ("source", "ref", "output"):
            path = row[kind + "_path"]
            # Original downloads are optional when verifying the published crops and outputs.
            if kind == "source" and not (ROOT / path).is_file():
                continue
            if path not in hashes:
                hashes[path] = digest(ROOT / path)
            key = kind + "_sha256"
            require(row.setdefault(key, hashes[path]) == hashes[path], f"Hash mismatch: {path}")
    refs = []
    for ref in REFS:
        with Image.open(ROOT / f"refs/{ref}.png") as im:
            refs.append(vectors(im.convert("RGB")))
    bank = np.asarray([ref[0] for ref in refs])
    outputs = {}
    for row in rows:
        path = row["output_path"]
        if path not in outputs:
            with Image.open(ROOT / path) as im:
                require(im.size == (P["width"], P["height"]), f"Wrong resolution: {path}")
                outputs[path] = vectors(im.convert("RGB"))
        v = outputs[path]
        i = REFS.index(row["ref_id"])
        corr = [np.dot(a, b) for a, b in zip(v, refs[i])]
        other = np.delete(bank @ v[0], i).mean()
        for name, score in zip(METRICS, [*corr, other, corr[0] - other]):
            row[name] = float(score)


def clip_scores(rows, directory):
    import torch
    import transformers
    from torch.nn.functional import normalize
    from transformers import CLIPModel, CLIPProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    processor = CLIPProcessor.from_pretrained(directory, local_files_only=True)
    model = CLIPModel.from_pretrained(directory, local_files_only=True,
                                      use_safetensors=True, torch_dtype=torch.float32).to(device).eval()
    paths = list(dict.fromkeys(r["output_path"] for r in rows))
    scores = {}
    prompts = list(P["prompts"])
    with torch.inference_mode():
        tokens = processor(text=list(P["prompts"].values()), padding=True, return_tensors="pt")
        text = normalize(model.get_text_features(**tokens.to(device)), dim=-1)
        for start in range(0, len(paths), 4):
            batch = paths[start:start+4]
            images = []
            for name in batch:
                with Image.open(ROOT / name) as im:
                    images.append(im.convert("RGB"))
            pixels = processor(images=images, return_tensors="pt").pixel_values.to(device)
            features = normalize(model.get_image_features(pixel_values=pixels), dim=-1)
            scores.update(zip(batch, (100 * (features @ text.T)).cpu().tolist()))
    for row in rows:
        row["clip100"] = scores[row["output_path"]][prompts.index(row["prompt_id"])]
    return dict(device=device, precision="FP32", batch=4, torch=torch.__version__,
                transformers=transformers.__version__, numpy=np.__version__,
                safetensors_sha256=digest(directory / "model.safetensors"))


def tables(rows):
    def means(keys):
        groups = {}
        for r in rows:
            groups.setdefault(tuple(r[k] for k in keys), []).append(r)
        for values, group in groups.items():
            summary = dict(zip(keys, values))
            summary.update(n=len(group), unique_outputs=len({r["output_path"] for r in group}))
            for m in METRICS:
                summary[m] = math.fsum(float(r[m]) for r in group) / len(group)
            yield summary
    return {"by_condition.csv": list(means(["condition"])),
            "by_reference.csv": list(means(["ref_id", "condition"]))}


def check(results, design):
    rows = read_csv(results / "scores.csv")
    require(len(rows) == len(design), "Row count")
    info = json.loads((results / "metadata.json").read_text(encoding="utf-8"))
    require(info["protocol_sha256"] == digest(PROTOCOL) and info["sources_sha256"] == digest(MANIFEST),
            "Protocol or source manifest changed")
    clips = {}
    for row, expected in zip(rows, design):
        require(all(row[k] == str(v) for k, v in expected.items()), f"Design mismatch: {expected}")
        values = [float(row[m]) for m in METRICS]
        require(all(abs(x) <= bound + 1e-6 for x, bound in zip(values, (1, 1, 1, 1, 2, 100))), "Range")
        require(abs(values[0] - values[3] - values[4]) < 1e-9, "Margin")
        pair = row["output_sha256"], row["clip100"]
        require(clips.setdefault(row["output_path"], pair) == pair, "Shared control mismatch")
    if all((ROOT / folder).is_dir() for folder in ["refs", "outputs"]):
        structure(design)
        for r, d in zip(rows, design):
            for k in ("ref_sha256", "output_sha256", *METRICS[:-1]):
                require(r[k] == d[k] if k.endswith("sha256") else abs(float(r[k])-d[k]) < 1e-9,
                        f"Mismatch: {r['output_path']} {k}")
        print("Crop and output hashes, available originals and structural metrics verified.")
    else:
        print("Image directories absent. Checking CSV records only.")
    summaries_by_file = tables(rows)
    controls = next(r for r in summaries_by_file["by_condition.csv"] if r["condition"] == "off")
    require(abs(controls["margin16"]) < 1e-9, "Shared-control margin should average to zero")
    for name, summaries in summaries_by_file.items():
        require(read_csv(results / name) == [{k: str(v) for k, v in r.items()} for r in summaries], name)
    print("Verified design, shared controls, ranges and means. CLIP inference was not repeated.")


def self_test():
    x = np.arange(9, dtype=float).reshape(3, 3)
    np.testing.assert_allclose(block_means(x, 2), [4/3, 8/3, 16/3, 20/3])
    np.testing.assert_allclose(block_means(x, 3), x.ravel())
    rgb = np.random.default_rng(42).integers(0, 256, (256, 256, 3))
    for a, b in zip(vectors(rgb), vectors(255-rgb)):
        np.testing.assert_allclose([a @ a, a @ b], [1, -1], atol=1e-10)
    demo = list(plan())
    for row in demo:
        row.update(dict.fromkeys(METRICS, 0.0))
    groups = tables(demo)
    require(len(groups["by_reference.csv"]) == 32, "Reference summaries")
    for row in groups["by_condition.csv"]:
        expected = 4 if row["condition"] == "off" else 32
        require(row["unique_outputs"] == expected and row["n"] == 32, "Shared controls")
    print("Synthetic grid, Pearson correlation and design tests passed.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--clip", type=Path, help="Local CLIP directory containing model.safetensors")
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--self-test", action="store_true")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    args = p.parse_args()
    rows = list(plan())
    require(len(rows) == 128 and len({r["output_path"] for r in rows}) == 100, "Design counts")
    if args.self_test:
        return self_test()
    if args.check_only:
        return check(args.results, rows)
    structure(rows)
    execution = clip_scores(rows, args.clip.resolve())
    summaries = tables(rows)
    info = dict(protocol_sha256=digest(PROTOCOL), sources_sha256=digest(MANIFEST),
                clip=P["clip"], execution=execution, comparisons=len(rows), unique_outputs=100,
                sharing=SHARING, paths="Relative to score.py", margin16="r16 minus mean r16 to seven other refs",
                clip100="100 times cosine similarity of the image and matching prompt embeddings")
    args.results.mkdir(exist_ok=True, parents=True)
    write_csv(args.results / "scores.csv", rows)
    for name, data in summaries.items():
        write_csv(args.results / name, data)
    (args.results / "metadata.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summaries["by_condition.csv"], indent=2))


if __name__ == "__main__":
    main()
