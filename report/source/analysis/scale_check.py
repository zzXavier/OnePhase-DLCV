"""Recompute the small, descriptive analysis of the seven panels in Fig. 1.

No model, GPU, network access, or original benchmark files are needed.
Run with Python 3.10+ and PyMuPDF, Pillow, and NumPy. No image is modified.
"""
from pathlib import Path
from io import BytesIO
import argparse
import csv
import sys

import fitz
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["portrait", "snowy mountains", "stones", "forests", "grassy mountain",
         "waterfall", "canyon", "meadow"]
GRIDS = (16, 32, 128)


def extract():
    """Identify panels by row and horizontal position, not PDF object ID."""
    with fitz.open(ROOT / "onephase-figures" / "figure-1.pdf") as doc:
        page = doc[0]
        images = sorted(page.get_image_info(xrefs=True),
                        key=lambda obj: (obj["bbox"][1] > page.rect.height / 3,
                                         obj["bbox"][0]))
        assert len(images) == len(NAMES)
        for label, obj in zip(NAMES, images):
            embedded = doc.extract_image(obj["xref"])
            data = embedded["image"]
            with Image.open(BytesIO(data)) as im:
                assert im.width == im.height
                gray = np.asarray(im.convert("RGB"), dtype=np.float64) @ [0.299, 0.587, 0.114]
            yield label, gray, data, embedded["ext"]


def block_means(image, n):
    """Exact area averages on an n x n grid, including fractional boundary pixels."""
    side = image.shape[0]
    bounds = np.linspace(0.0, side, n + 1)
    left = np.arange(side)
    overlap = (np.minimum(left + 1, bounds[1:, None])
               - np.maximum(left, bounds[:-1, None]))
    weights = np.maximum(0, overlap) * (n / side)
    np.testing.assert_allclose(weights.sum(axis=1), np.ones(n), atol=1e-12)
    return (weights @ image @ weights.T).ravel()


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--extract-panels", action="store_true",
                      help="Restore any missing Figure 7 inputs from Figure 1.")
    flags = args.parse_args()
    images = []
    for label, gray, data, ext in extract():
        images.append(gray)
        if flags.extract_panels and label in {"portrait", "stones", "waterfall", "canyon"}:
            out = ROOT / "onephase-figures" / f"panel-{label}.{ext}"
            if not out.exists():
                out.write_bytes(data)
            elif out.read_bytes() != data:
                raise FileExistsError(f"Existing panel differs: {out}")
    rows = np.array([np.corrcoef([block_means(im, n) for im in images])[0, 1:]
                     for n in GRIDS]).T
    assert np.isfinite(rows).all()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["panel"] + [f"pearson_r_{n}x{n}" for n in GRIDS])
    for name, values in zip(NAMES[1:] + ["median"], np.vstack((rows, np.median(rows, axis=0)))):
        writer.writerow([name] + [f"{v:.6f}" for v in values])


if __name__ == "__main__":
    main()
