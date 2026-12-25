# OnePhase additional photographs

This experiment uses eight square crops from public photographs collected separately from the 280-pair benchmark. The [source manifest](inputs/sources.csv) records the original files, credits, download URLs, rights information, dimensions, acquisition dates, and SHA-256 hashes. The square crops used for scoring are in [refs](refs/). Run `python restore_inputs.py` to fetch the original photographs from their public sources and verify every SHA-256 hash. The actual boxes in [protocol.json](protocol.json) use left/top inclusive and right/bottom exclusive coordinates.

## Design

Two prompts and seeds 42 and 123 give four cases per photograph. We hold these pairs fixed across conditions and use one image per generation. The prompts are “rocky desert with distant hills, realistic” and “waterfall in a rocky canyon, natural scenery, realistic”. The resolution is 1024 × 1024, with one SDXL-Turbo denoising step, R = 0.24, transition width = 0.06, gamma = 1, guidance scale = 0 and reference preprocessing ratio = 0.20.

| Condition | Phase initialization strength | Mid-block hook | Distinct output files |
| --- | ---: | --- | ---: |
| off | 0 | Disabled | 4 |
| mid | 0 | Enabled, strength 1 | 32 |
| init | 1 | Disabled | 32 |
| full | 1 | Enabled, strength 1 | 32 |

With initialization strength zero, the supplied code still performs its Fourier round trip and noise moment matching. The reference contribution to the blended phase is zero. The runner checks that these starting latents are identical across all eight references. When the hook is disabled too, one output per prompt and seed is shared. Thus 128 matched comparisons use 100 output files. The 32 cases per condition share images, prompts and seeds and should not be analyzed as independent participants.

## Code and execution

The files in `code/` are the inference code and dependency list supplied in the project ZIP. Their contents match [DLCV-Project at 08ce3e3](https://github.com/JadeonLunowhy/DLCV-Project/tree/08ce3e361c7817a3b2aa9670606fe70be8f44015) after newline normalization. The script passes 0.06 to the two operators explicitly because the upstream example defaults to 0.02. The inference files are unchanged.

The runner imports the original reference preprocessing, VAE encoding, noise sampling, latent fusion and mid-block hook. It caches prompt embeddings and reference latents, then runs the frozen U-Net and VAE decoder in separate GPU stages. All stages use a local checkpoint. This arrangement accommodates the 8 GiB GPU, and timing comparisons against the original V100 benchmark would be misleading.

## Metrics

- **r16** is the Pearson correlation between corresponding cell means of a reference crop and an output on a 16 × 16 grid. Grayscale uses weights 0.299, 0.587 and 0.114. Cell averages include fractional pixel areas when the dimensions are not divisible by the grid size. The 32 × 32 and 128 × 128 grids are secondary checks.
- **margin16** is the matched r16 minus the mean r16 against the other seven reference crops. For any one text-only image this difference averages to zero by construction across the eight crops.
- **clip100** is 100 times the cosine similarity between the output and its generating prompt using the specified CLIP ViT-B/32 checkpoint. The original benchmark did not identify a CLIP checkpoint. Compare this score only within the new experiment.

The measured [condition means](results/by_condition.csv) are based on the [128 scored rows](results/scores.csv). Browse the [100 lossless outputs](outputs/) or run `python plates.py --dest results` to create the comparison sheets locally with PyMuPDF 1.28.0.

These structural measures are sensitive to brightness patterns and contrast. They cannot establish whether people recognize the hidden subject or find the image natural. The new test includes no new human ratings.

## Reproduction

Use a CUDA-enabled Python 3.11 environment. The exact versions are in `outputs/environment.json`. The model IDs and revisions are in `protocol.json`. Download the FP16 Diffusers files for [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo/tree/71153311d3dbb46851df1931d3ca6e939de83304) and the [CLIP subfolder](https://huggingface.co/sentence-transformers/clip-ViT-B-32/tree/327ab6726d33c0e22f920c83f2ff9e4bd38ca37f/0_CLIPModel) listed in `model-files.json`. Model weights are excluded from both deliverables.

From this directory, verify the included table with `python results/check_table.py`. Run `python score.py --check-only` with NumPy and Pillow to validate the crops and output hashes and recompute the structural scores. Downloaded originals are also checked when present.

To run new inference, work in a separate copy of this directory without `outputs/`. Existing generations are reused. Keep the included results to compare against.

```powershell
python restore_inputs.py
python generate.py --prepare-only
python score.py --self-test
python generate.py --model "PATH_TO_SDXL_TURBO" --verify-weights
python score.py --clip "PATH_TO_0_CLIPModel" --results results
python score.py --check-only --results results
python spot_check.py --model "PATH_TO_SDXL_TURBO"
python plates.py --dest results
```

A spot check reran the first portrait/desert case (seed 42, both controls) through the supplied run.main() with Diffusers model CPU offload. All RGB values matched. The test is recorded in [spot.json](results/spot.json).

The last command uses PyMuPDF 1.28.0 to generate the paper figure and the four-page supplement. Only display copies in PDFs are downsampled. Scores use lossless PNG outputs. The CSV files allow checking the means without models. With input and output folders present, the check also recomputes the structural measures and verifies file hashes. Numerical differences across software and GPU versions are possible.
