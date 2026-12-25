"""Run the supplied OnePhase operators on the additional photographs.

The frozen SDXL-Turbo components are executed in stages to fit an 8 GiB GPU.
Reference and text encodings are cached, but every image gets one U-Net pass.
Run from any directory. See README.md for model revisions and commands.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys

from PIL import Image
import numpy as np

BASE = Path(__file__).resolve().parent
P = json.loads((BASE / "protocol.json").read_text(encoding="utf8"))
IDS = list(P["crop_xyxy"])
REFS = BASE / "refs"
CODE = BASE / "code"
SHA = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


def prepare():
    for key, digest in P["files_sha256_lf"].items():
        assert hashlib.sha256((CODE/key).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == digest
    REFS.mkdir(exist_ok=True)
    sources = BASE / "inputs" / "sources.csv"
    with sources.open(encoding="utf-8-sig", newline="") as f:
        rows = {line["id"]:line for line in csv.DictReader(f)}
    assert list(rows) == IDS and len(rows) == 8
    for name in IDS:
        row = rows[name]
        path = BASE / "inputs" / row["filename"]
        assert SHA(path) == row["sha256"], path.name
        l, t, r, b = P["crop_xyxy"][name]
        with Image.open(path) as orig:
            assert orig.size == (int(row["width"]), int(row["height"]))
            assert 0 <= l < r <= orig.width and 0 <= t < b <= orig.height and b-t == r-l
            ref = orig.convert("RGB").crop((l, t, r, b))
            dest = REFS / (name+".png")
            if dest.is_file():
                with Image.open(dest) as saved:
                    assert np.array_equal(np.asarray(ref), np.asarray(saved)), name
            else:
                ref.save(dest)
    print("Verified reference crops and code", len(IDS))


def jobs():
    for prompt in P["prompts"]:
        for seed in P["seeds"]:
            for mode in ["full", "off", "init", "mid"]:
                for ref in (["shared"] if mode == "off" else IDS):
                    yield (ref, prompt, seed, mode)


def job_key(item):
    return "__".join(map(str,item))


def generate(args):
    import torch
    from diffusers import StableDiffusionXLPipeline
    from safetensors.torch import load_file, save_file
    sys.path.insert(0, str(CODE))
    import run
    assert torch.cuda.is_available()
    assert P["sdxl"]["revision"] == run.DEFAULT_MODEL_REVISION
    model = args.model.resolve()
    assert (model / "model_index.json").is_file()
    assert run.CONFIG["num_inference_steps"] == P["steps"] == 1
    assert run.CONFIG["guidance_scale"] == P["cfg"] == 0
    assert run.CONFIG["reference_preprocess_lowfreq"] == P["lowfreq"]
    assert P["width"] == P["height"] == 1024 and P["batch"] == 1
    manifest = BASE / "model-files.json"
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    if manifest.is_file():
        for q in json.loads(manifest.read_text())["sdxl"]:
            f = model / q["name"]
            if not f.is_file() or f.stat().st_size != q["bytes"]:
                raise OSError("Missing or incorrect checkpoint component " + q["name"])
            if args.verify_weights:
                with f.open("rb") as stream:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
                assert actual == q["sha256"]
    dev = torch.device("cuda:0")
    dtype = torch.float16
    device_name = torch.cuda.get_device_name(dev)
    out = BASE / args.output
    if args.smoke:
        out = out / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    todo = list(jobs())
    if args.smoke:
        todo = [todo[i] for i in (0, 8, 9, 17)]
    assert len(todo) == len(set(todo))
    print(device_name, "tasks", len(todo), flush=True)
    # Only one component group occupies the GPU at a time. Explicit placement
    # prevents a parked CPU text encoder from becoming the scheduler's device.
    class StagedSDXL(StableDiffusionXLPipeline):
        @property
        def _execution_device(self):
            return dev

    pipe = StagedSDXL.from_pretrained(str(model), variant="fp16", torch_dtype=dtype,
                                    use_safetensors=True, local_files_only=True)
    pipe.set_progress_bar_config(disable=True)
    assert pipe.watermark is None
    assert pipe.vae.config.force_upcast
    assert getattr(pipe.vae.config, "latents_mean", None) is None
    assert getattr(pipe.vae.config, "latents_std", None) is None
    versions = {p: importlib.metadata.version(p) for p in
                ["torch","torchvision","accelerate","safetensors","diffusers","transformers",
                 "huggingface-hub","Pillow","numpy","tokenizers"]}
    details = dict(device=device_name, cuda=torch.version.cuda, os=platform.system(),
                   python=platform.python_version(), packages=versions,
                   scheduler=pipe.scheduler.__class__.__name__,
                   unet="fp16", batch=1, cpu_staging=True, vae_tiling=args.vae_tiling,
                   manifest_sha256=SHA(manifest), sources_sha256=SHA(BASE/"inputs"/"sources.csv"),
                   protocol_sha256=SHA(BASE/"protocol.json"), source_sha256=SHA(BASE/"generate.py"))
    cache_id = hashlib.sha256(json.dumps(details,sort_keys=True).encode()).hexdigest()[:20]
    cache = args.cache.resolve() / cache_id
    cache.mkdir(parents=True, exist_ok=True)
    statefile = out / "environment.json"
    if statefile.is_file():
        assert json.loads(statefile.read_text()) == details, "Use a fresh output folder for a changed setup."
    save_json(statefile, details)
    if args.vae_tiling:
        pipe.vae.tile_sample_min_size = 512
        pipe.vae.tile_latent_min_size = 64
        pipe.enable_vae_tiling()
    def clear_gpu():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    def latfile(j):
        return cache / (job_key(j)+".safetensors")

    def imagefile(j):
        return out / (job_key(j)+".png")

    def pending(j):
        return not imagefile(j).is_file() and not latfile(j).is_file()

    with torch.inference_mode():
        if any(pending(j) for j in todo):
            print("VAE encoding", flush=True)
            pipe.vae.to(dev)
            refs = {}
            for name in IDS:
                rgb = run.preprocess_reference(REFS/(name+".png"),width=P["width"],height=P["height"],
                                               lowfreq=P["lowfreq"])
                refs[name] = run.encode_reference_latents(pipe, rgb, device=dev, dtype=dtype)
                assert torch.isfinite(refs[name]).all()
            pipe.vae.to("cpu")
            clear_gpu()
            print("Text encoding", flush=True)
            pipe.text_encoder.to(dev)
            pipe.text_encoder_2.to(dev)
            texts = {}
            for k, prompt in P["prompts"].items():
                text, _, pooled, _ = pipe.encode_prompt(prompt=prompt, device=dev,
                                    num_images_per_prompt=1, do_classifier_free_guidance=False,
                                    negative_prompt="")
                texts[k]=(text,pooled)
            pipe.text_encoder.to("cpu")
            pipe.text_encoder_2.to("cpu")
            clear_gpu()
            print("Denoising", flush=True)
            pipe.unet.to(dev)
            for i,j in enumerate(todo,1):
                if not pending(j):
                    continue
                name,k,seed,mode=j
                init,mid=P["conditions"][mode]
                ref=refs[IDS[0] if name=="shared" else name]
                run.set_seed(seed)
                noise = run.make_initial_noise(pipe,width=P["width"],height=P["height"],
                                              seed=seed,device=dev,dtype=dtype)
                spectral = {k:P[k] for k in ("R","delta_R","gamma")}
                z=run.soft_radial_phase_fusion(noise,ref,alpha=float(init),**spectral)
                if name=="shared":
                    # Confirm that alpha=0 really is independent of every reference.
                    for r in refs.values():
                        assert torch.equal(z,run.soft_radial_phase_fusion(noise,r,alpha=0.,**spectral))
                h=run.register_midblock_phase_injection(pipe,ref,alpha=1.,**spectral) if mid else None
                before = len(pipe.unet.mid_block._forward_hooks) - int(mid)
                try:
                    text,pooled=texts[k]
                    z_out = pipe(prompt_embeds=text,pooled_prompt_embeds=pooled,
                                 negative_prompt="",num_inference_steps=P["steps"],guidance_scale=P["cfg"],
                                 width=P["width"],height=P["height"],latents=z.clone(),
                                 output_type="latent").images
                finally:
                    if h is not None:
                        h.remove()
                assert len(pipe.unet.mid_block._forward_hooks) == before
                assert z_out.shape==z.shape and torch.isfinite(z_out).all()
                tmp=latfile(j).with_suffix(".tmp")
                save_file({"z":z_out.cpu().contiguous()},str(tmp))
                tmp.replace(latfile(j))
                print("latent",i,job_key(j),flush=True)
            pipe.unet.to("cpu")
            clear_gpu()

        print("Decoding", flush=True)
        pipe.vae.to(dev)
        # Exactly the FP16 force_upcast path in StableDiffusionXLPipeline 0.32.2.
        pipe.upcast_vae()
        vae_dtype=next(iter(pipe.vae.post_quant_conv.parameters())).dtype
        for i,j in enumerate(todo,1):
            if imagefile(j).is_file():
                continue
            z=load_file(str(latfile(j)))["z"].to(device=dev,dtype=vae_dtype)
            x=pipe.vae.decode(z/pipe.vae.config.scaling_factor,return_dict=False)[0]
            assert torch.isfinite(x).all(), j
            img=pipe.image_processor.postprocess(x,output_type="pil")[0]
            assert np.asarray(img).std()>1 and img.size==(P["width"],P["height"])
            tmp=imagefile(j).with_suffix(".tmp")
            img.save(tmp,format="PNG",compress_level=3)
            tmp.replace(imagefile(j))
            print("image",i,job_key(j),flush=True)
    records={}
    for j in todo:
        with Image.open(imagefile(j)) as im:
            assert im.size == (P["width"],P["height"])
            im.verify()
        records[imagefile(j).name]=SHA(imagefile(j))
    save_json(out/"sha256.json",records)
    print("Complete",len(records),"image files",torch.cuda.max_memory_allocated(dev)//(1024**2),"MiB peak allocated")


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--model",type=Path)
    ap.add_argument("--cache",type=Path,default=BASE/".latent-cache")
    ap.add_argument("--output",default="outputs")
    ap.add_argument("--prepare-only",action="store_true")
    ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--verify-weights",action="store_true")
    ap.add_argument("--vae-tiling",action="store_true")
    args=ap.parse_args()
    prepare()
    if not args.prepare_only:
        if not args.model:
            ap.error("provide an offline SDXL-Turbo model folder")
        generate(args)
