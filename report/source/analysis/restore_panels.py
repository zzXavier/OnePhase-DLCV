"""Extract original panel bytes, never resample or synthesize an illustration.

Only required to restore missing panels. Pre-extracted files are bundled.
"""
from pathlib import Path
import fitz

FIG = Path(__file__).resolve().parents[1] / "onephase-figures"
PANELS = {
    1: [["portrait", "snow", "stones", "forest"],
        ["grass", "waterfall", "canyon", "meadow"]],
    3: [[f"ablation-{row}-{mode}" for mode in
         ("ref", "mid", "init", "full", "before", "after")] for row in (1, 2)],
    5: [[f"{row}-{method}" for method in
         ("ref", "swift", "pix", "sdxl", "pt", "onephase")] for row in ("desert", "meadow", "marsh")],
}
for num, names in PANELS.items():
    with fitz.open(FIG / f"figure-{num}.pdf") as doc:
        objects = sorted(doc[0].get_image_info(xrefs=True), key=lambda o: o["bbox"][1])
        ncols = len(names[0])
        assert len(objects) == len(names) * ncols
        for i, row in enumerate(names):
            panels = sorted(objects[i*ncols:(i+1)*ncols], key=lambda o: o["bbox"][0])
            assert max(o["bbox"][1] for o in panels)-min(o["bbox"][1] for o in panels)<3
            for key, obj in zip(row, panels):
                info = doc.extract_image(obj["xref"])
                path = FIG / ("panel-" + key + "." + info["ext"])
                if path.is_file():
                    if path.read_bytes()!=info["image"]:
                        raise ValueError(f"Existing panel differs: {path}")
                else:
                    path.write_bytes(info["image"])
    print(f"Fig. {num}: verified {len(objects)} panels")
