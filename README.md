# OnePhase · DLCV

[Open the two-image fusion demo](https://zzxavier.github.io/OnePhase-DLCV/)

This course release combines the existing OnePhase implementation with an additional experiment on eight public photographs. The inference code and requirements come from [JadeonLunowhy/DLCV-Project at 08ce3e3](https://github.com/JadeonLunowhy/DLCV-Project/tree/08ce3e361c7817a3b2aa9670606fe70be8f44015). See the [upstream contributors](https://github.com/JadeonLunowhy/DLCV-Project/graphs/contributors) for implementation credit and the [source history](https://github.com/JadeonLunowhy/DLCV-Project/commits/main/) for development history.

## Browser demo

Choose a textured scene for A and a high-contrast subject for B. Compare the two viewing sizes, try Hybrid image and Phase only, and save the 512 × 512 PNG. The [self-contained page](docs/index.html) runs locally in the browser. It demonstrates pixel-space fusion. The SDXL-Turbo model, text conditioning and U-Net controls belong to the separate Python experiment.

## Eight-photo experiment

The [experiment guide](extra-data/README.md) includes the fixed prompts, crop coordinates, model revisions and scoring procedure. The [photo credits](extra-data/inputs/sources.csv), [input crops](extra-data/refs/), [100 generated PNGs](extra-data/outputs/) and [per-case scores](extra-data/results/scores.csv) support the comparisons below.

| Phase control | Grayscale correlation | Matched minus other references | CLIP similarity × 100 |
| --- | ---: | ---: | ---: |
| Text only | 0.009 | 0.000 | 30.26 |
| Mid-block only | 0.073 | 0.083 | 30.61 |
| Initialization only | 0.297 | 0.275 | 30.34 |
| Both controls | 0.259 | 0.273 | 31.03 |

Each setting covers the same 32 cases, with four text-only outputs shared across references. Grayscale correlation measures spatial agreement on a 16 × 16 grid. Recognition by human viewers was not tested on these eight photographs.

| Reference | Initialization only | Both controls |
| :---: | :---: | :---: |
| ![Cup and saucer](extra-data/refs/coffee.png) | ![Desert with ring outlines](extra-data/outputs/coffee__desert__42__init.png) | ![Desert with curved ridges](extra-data/outputs/coffee__desert__42__full.png) |

To verify the published means with the Python standard library, run `python extra-data/results/check_table.py` from the repository root.

## Single-image inference

Use a CUDA-compatible PyTorch environment and install the remaining dependencies from the repository root.

```sh
python -m pip install -r requirements.txt
python run.py --input-image inputs/reference.jpg --prompt "a grassy mountain landscape, blue sky, realistic" --seed 42 --radius 0.24 --transition-width 0.06 --output-path outputs/example.png
```

The experiment uses `--transition-width 0.06` at both stages. The original command-line default is 0.02. Keep the explicit flag when reproducing the experiment. To reuse local weights, add `--model-path PATH_TO_SDXL_TURBO --local-files-only`. Without those flags the script can fetch [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo) under the model's terms. Check the printed input path, as a missing file can trigger a fallback to the first image in `inputs/`.

The Python implementation applies soft spectral phase fusion to the initial noise and to the U-Net mid-block. See [preprocessing](OnePhase/image_preprocess.py), [phase fusion](OnePhase/sspf.py), [the mid-block hook](OnePhase/midblocksspf.py), and [model utilities](OnePhase/model_utils.py).
