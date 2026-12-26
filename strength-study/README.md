# OnePhase phase strength study

This directory extends the separate eight-photo experiment for Figure 8. It contains the exact scripts, source photographs and model manifests. The full working directory retains the rendered PNGs. The portable reproduction archive includes the measurements and [output hashes](results/output_sha256.json), with the model weights and generated images omitted.

## Study design

The question is whether reducing the strength of the initial transfer can recover the combination of prompt alignment and reference structure attained by intervening again in the U-Net. This is a descriptive follow-up on the same eight new photographs used in Table 3. It is separate from the 280-pair evaluation. The prompts, fixed crops, 1024 by 1024 resolution, seeds 42 and 123, guidance 0, batch size 1, one denoising step, R = 0.24 and transition width 0.06 are in [protocol.json](protocol.json).

| Series | Init | Mid-block | Names |
| --- | --- | --- | --- |
| Initialization | 0, .25, .50, .75, 1 | 0 | off, i25, i50, i75, init |
| Mid-block | 1 | 0, .25, .50, .75, 1 | init, m25, m50, m75, full |
| Mid-block alone | 0 | 1 | mid |

The sweeps intersect at (1, 0). The extra mid-only condition completes the four endpoint controls. These ten settings give 320 scored rows. The text-only setting reuses four prompt and seed outputs across eight references, so there are 292 distinct image files. Of the original 100 images, we reused 98 and regenerated the astronaut/desert/42 init and full images for a consistency check. Both SHA-256 values matched. The six intermediate settings add 192 new images. All 292 images were scored together. The four endpoint conditions reuse the same cases as Table 3. They are not an independent test.

## Reproduce

Use the versions in [the execution record](results/environment.json) and a CUDA device. The run used an RTX 4060 Laptop GPU with 8 GiB. The [model manifest](model-files.json) records the local SDXL-Turbo and CLIP files. Use the model revisions in the protocol. Paths for CLIP point to the extracted 0_CLIPModel folder. All inference uses local weights. Official sources and photo credits are recorded in [the image manifest](inputs/sources.csv).

Use a fresh extraction for an independent run. The generator reuses existing images. Keep the packaged results as a reference and send rescored data to a separate directory.

```sh
python generate.py --prepare-only
python score.py --self-test
python generate.py --model PATH_TO_SDXL_TURBO --verify-weights
python score.py --clip PATH_TO_0_CLIPModel --results rescored
python score.py --check-only --results rescored
```

The code in `code/` is unchanged from the original extra-data experiment. The driver iterates over protocol conditions and passes fractional strength directly to both phase operations. It checks that each temporary hook has been removed. The model components are staged on the GPU as in the original run.

## Read the results

[Scores](results/scores.csv) list every reference, prompt, seed and setting. [Condition means](results/by_condition.csv) and [reference means](results/by_reference.csv) are unweighted across the corresponding rows. The 16 by 16 Pearson correlation uses grayscale cell averages. The margin subtracts the mean correlation to the seven unmatched references. CLIP-Sim uses the cosine similarity to the generating prompt times 100 with CLIP ViT-B/32. No human ratings are available for the sweeps. The main evaluation did not record its CLIP checkpoint, so compare these scores only within this study.

For independent verification without model weights, the report source package includes analysis/strength/check_strength.py and the original endpoint records. Figure 8 can be regenerated from the condition means with analysis/plot_results.py.
