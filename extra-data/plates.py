"""Publication PDFs from the scored, lossless outputs. No selection by score.

Usage: python plates.py --dest results
Requires PyMuPDF 1.28. The compressed plates are for reading only.
"""
import argparse
import csv
import json
from pathlib import Path
import fitz

ROOT = Path(__file__).resolve().parent
P = json.loads((ROOT / "protocol.json").read_text())
LABELS = dict(astronaut="Portrait", chelsea="Cat", coffee="Cup", camera="Camera",
              rocket="Rocket", eagle="Eagle", earth="Earth", owl="Owl")
INK = (0.078, 0.20, 0.176)
MUTED = (0.26, 0.37, 0.33)
ACCENT = (0.06, 0.40, 0.32)
LIGHT = (0.78, 0.83, 0.81)


def label(pg, x, y, text, size=9, bold=False, centered=False, color=INK, font=None):
    face = font or ("hebo" if bold else "helv")
    width = fitz.get_text_length(text, fontname=face, fontsize=size)
    x = x - width / 2 if centered else x
    assert x > 0 and x + width < pg.rect.width, (text,x,width)
    pg.insert_text((x,y),text,fontname=face,fontsize=size,color=color)


def tile(pg, left, top, width, path):
    assert Path(path).is_file()
    pg.insert_image(fitz.Rect(left,top,left+width,top+width),filename=str(path))


def publish(doc, out, dpi):
    # Isolate repeated reference XObjects. Whole-document downsampling can
    # otherwise reduce the same object once per page in some PyMuPDF builds.
    final = fitz.open()
    for n in range(len(doc)):
        page = fitz.open()
        page.insert_pdf(doc,from_page=n,to_page=n)
        page.rewrite_images(dpi_threshold=dpi+5,dpi_target=dpi,quality=95)
        final.insert_pdf(page)
        page.close()
    final.save(out, garbage=4, deflate=True, use_objstms=1)
    final.close()
    doc.close()


def plate(rows, out):
    doc = fitz.open()
    pg = doc.new_page(width=504, height=232)
    for col,ref in enumerate(P["crop_xyxy"]):
        x = 66 + col*55
        label(pg, x+25.5, 9, LABELS[ref], 8.5, True, True)
        tile(pg,x,14,51,ROOT/"refs"/(ref+".png"))
        for row,(key,mode) in enumerate([("desert","init"),("desert","full"),("falls","full")]):
            target = rows[ref,key,42,mode]
            tile(pg,x,69+row*55,51,ROOT/target["output_path"])
    label(pg,2,42,"Reference",9,True,color=INK)
    for y,prompt,condition in [(92,"Desert","Init only"),(147,"Desert","Both"),(202,"Waterfall","Both")]:
        label(pg,2,y,prompt,9,True,color=INK)
        label(pg,2,y+12,condition,8.5,True,color=ACCENT)
    publish(doc,out,420)


def summary(rows, out):
    doc=fitz.open()
    for k,prompt in P["prompts"].items():
        for seed in P["seeds"]:
            pg=doc.new_page(width=720,height=1070)
            label(pg,32,30,f"ONEPHASE    /    ADDITIONAL PHOTOGRAPHS                                           SEED  {seed}",10,True,color=ACCENT)
            label(pg,32,65,"Desert" if k=="desert" else "Waterfall",26,font="tibo")
            label(pg,32,85,prompt,12)
            label(pg,32,106,"Each row uses one reference crop. The text-only result at right is shared across all eight rows.",11,color=MUTED)
            tile(pg,595,18,88,ROOT / rows["astronaut",k,seed,"off"]["output_path"])
            label(pg,639,119,"Text only",9,True,True)
            pg.draw_line((32,129),(688,129),color=ACCENT,width=.85)
            centers=(171,317,463,609)
            for cx,t in zip(centers,("Reference","Mid-block only","Initialization only","Both controls")):
                label(pg,cx,146,t,11,True,True,color=ACCENT if cx==609 else INK)
            for j,(ref,crop) in enumerate(LABELS.items()):
                top=155+105*j
                label(pg,32,top+30,crop,12,True)
                off=rows[ref,k,seed,"off"]
                label(pg,32,top+49,"Text only",9,color=MUTED)
                label(pg,32,top+63,f"r = {float(off['r16']):.3f}",9,color=MUTED)
                label(pg,32,top+77,f"C = {float(off['clip100']):.2f}",9,color=MUTED)
                tile(pg,centers[0]-42,top,84,ROOT/off['ref_path'])
                for cx,mode in zip(centers[1:],("mid","init","full")):
                    row=rows[ref,k,seed,mode]
                    tile(pg,cx-42,top,84,ROOT/row["output_path"])
                    label(pg,cx,top+96,f"r = {float(row['r16']):.3f}    C = {float(row['clip100']):.2f}",9,False,True)
                pg.draw_line((32,top+100),(688,top+100),color=LIGHT,width=.45)
            label(pg,32,1010,"r measures correlation with the reference on a 16 x 16 grid. C is CLIP ViT-B/32 cosine similarity to the prompt times 100.",10,color=MUTED)
            label(pg,32,1026,"Both scores describe the original 1024 x 1024 outputs. Neither measures human recognition. See inputs/sources.csv for credits.",10,color=MUTED)
            label(pg,32,1050,"SDXL-Turbo    /    1 step    /    R = 0.24    /    transition width = 0.06",9,True)
            label(pg,664,1050,f"{len(doc)} / 4",9,True,True)
    publish(doc,out,340)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, default=ROOT/"results")
    opt=parser.parse_args()
    with (opt.dest/"scores.csv").open(encoding="utf-8-sig",newline="") as f:
        rows={(r["ref_id"],r["prompt_id"],int(r["seed"]),r["condition"]):r for r in csv.DictReader(f)}
    assert len(rows)==128 and set(P["crop_xyxy"])==set(LABELS)
    plate(rows, opt.dest/"figure-7.pdf")
    summary(rows, opt.dest/"OnePhase_Extra_Results.pdf")


if __name__ == "__main__":
    main()
