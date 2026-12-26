# OnePhase · DLCV

[Try OnePhase with your own photo](https://colab.research.google.com/github/zzXavier/OnePhase-DLCV/blob/main/OnePhase_Demo.ipynb)

Upload one reference photo, describe a scene, and generate a new image with OnePhase. Select a GPU runtime in Colab. Run Step 1 once per photo; to change only the scene, edit the prompt and rerun Step 2.

This course release combines the existing OnePhase implementation with an additional experiment on eight public photographs. The inference code and requirements come from [JadeonLunowhy/DLCV-Project at 08ce3e3](https://github.com/JadeonLunowhy/DLCV-Project/tree/08ce3e361c7817a3b2aa9670606fe70be8f44015). See the [upstream contributors](https://github.com/JadeonLunowhy/DLCV-Project/graphs/contributors) for implementation credit and the [source history](https://github.com/JadeonLunowhy/DLCV-Project/commits/main/) for development history.

## Project report

**OnePhase: Dual-Scale Phase Control for One-Step Hidden Image Generation**

[Read the paper](report/OnePhase_Final_Report.pdf) · [Browse the LaTeX source](report/source/OnePhase_Final_Report.tex) · [Download the Overleaf ZIP](report/OnePhase_Report_Source.zip) · [Build and edit the figures](report/source/README.md)

OnePhase transfers phase at two spatial scales during a single SDXL-Turbo pass. The [method diagram](report/source/onephase-figures/figure-2.tex) shows how the initial noise and the U-Net mid-block use the same reference encoding. The [editable grids](report/source/onephase-figures/panels.tex) include the matched crops in Figures 3 and 5.

To build the report, run the following from the repository root. The prebuilt grids and plots are included.

```sh
cd report/source
pdflatex -halt-on-error -interaction=nonstopmode OnePhase_Final_Report.tex
pdflatex -halt-on-error -interaction=nonstopmode OnePhase_Final_Report.tex
```

## Colab demo

The notebook runs [`run.py`](run.py) on your Colab GPU. The first run downloads SDXL-Turbo and may take a few minutes. If a GPU is unavailable, try again later.

Try the default desert scene, then change the prompt to `a waterfall flowing over dark rocks in a green forest`. Compare each landscape with its **Step back** thumbnail to see the shape of your reference photo.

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

The [comparison sheets](report/OnePhase_Extra_Results.pdf) show the two prompts and two seeds. To verify the published means with the Python standard library, run `python extra-data/results/check_table.py` from the repository root.

## Phase strength study

[Study design and commands](strength-study/README.md) · [Input credits](strength-study/inputs/sources.csv) · [All outputs](strength-study/outputs/) · [Measurements](strength-study/results/scores.csv) · [Reproduction ZIP](report/OnePhase_Strength_Reproduction.zip)

Figure 8 tests whether adjusting initialization alone can recover the same combination of text alignment and structural correspondence. Two five-level sweeps share the initialization-only endpoint. With the mid-block-only control, the study covers ten settings. The 292 distinct outputs include the 100 images above and 192 additional images. The four text-only images are scored against all eight references, giving 320 rows.

![Mean grayscale correlation and CLIP similarity across the two sweeps](report/source/onephase-figures/strength.png)

Run these checks from the repository root with Python 3.11. They use the bundled scores and require no model weights.

```sh
python report/source/analysis/extra/check_pairs.py
python report/source/analysis/strength/check_strength.py
```

## Single-image inference

Use a CUDA-compatible PyTorch environment and install the remaining dependencies from the repository root.

```sh
python -m pip install -r requirements.txt
python run.py --input-image inputs/reference.jpg --prompt "a grassy mountain landscape, blue sky, realistic" --seed 42 --radius 0.24 --transition-width 0.06 --output-path outputs/example.png
```

The experiment uses `--transition-width 0.06` at both stages. The original command-line default is 0.02. Keep the explicit flag when reproducing the experiment. To reuse local weights, add `--model-path PATH_TO_SDXL_TURBO --local-files-only`. Without those flags the script can fetch [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo) under the model's terms. Check the printed input path, as a missing file can trigger a fallback to the first image in `inputs/`.

The Python implementation applies soft spectral phase fusion to the initial noise and to the U-Net mid-block. See [preprocessing](OnePhase/image_preprocess.py), [phase fusion](OnePhase/sspf.py), [the mid-block hook](OnePhase/midblocksspf.py), and [model utilities](OnePhase/model_utils.py).
