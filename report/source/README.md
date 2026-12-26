# OnePhase report source

Compile `OnePhase_Final_Report.tex` twice with pdfLaTeX. This report has five pages of text and figures, plus one page of references. All 34 bibliography entries, image panels and vector plots are bundled. Compilation does not require Python, Comic Sans MS, model weights or a network connection once the TeX packages are installed. Select this main file if importing the ZIP into Overleaf.

```sh
pdflatex -halt-on-error -interaction=nonstopmode OnePhase_Final_Report.tex
pdflatex -halt-on-error -interaction=nonstopmode OnePhase_Final_Report.tex
```

## Edit the figures

The main file contains the 9 pt Times-style captions. Each caption has a bold figure number and a short bold title. The explicit column breaks keep each experiment beside its evidence. Check pagination after editing.

- Figures 1, 3, 5 and 7 are the four pages of [panels.pdf](onephase-figures/panels.pdf). To edit the grid labels, run `xelatex panels.tex` inside `onephase-figures/` on a system with Comic Sans MS. [The editable grids](onephase-figures/panels.tex) use the original image files. Figure 1 selects four of the seven scenes to enlarge the illustrations. Figure 3 enlarges the same lower-center region in both outputs. Figure 5 shows the same normalized eye region at the different source resolutions. Figure 7 retains all eight reference crops and the three rows of outputs at seed 42.
- Figure 2 uses [the TikZ source](onephase-figures/figure-2.tex) when available. The two spatial resolutions follow from the 1024-pixel SDXL-Turbo configuration. A PDF fallback is bundled. To update it, run `pdflatex build-method.tex` in the main directory and copy `build-method.pdf` to `onephase-figures/figure-2.pdf`.
- Figures 4 and 8 are vector plots. Run `python analysis/plot_results.py` with Matplotlib (tested with 3.10.9) to generate PDF and 300 dpi PNG copies. The timing chart uses the original two V100 means. The strength plot reads the full precision condition means. Figure 6 retains the original user-study chart. No individual ratings or timing distributions were reconstructed.
- The complete original plates remain under `onephase-figures/figure-{1,3,4,5,6}.pdf`. The two optional scripts `python analysis/restore_panels.py` and `python analysis/scale_check.py` use PyMuPDF, Pillow and NumPy. The former verifies or restores 38 original image files. The latter reproduces the earlier seven-scene illustration analysis, separate from the new photographs.

## Verify the measurements

These checks use only the Python standard library. Run them from the main source directory.

```sh
python analysis/extra/check_table.py
python analysis/extra/check_pairs.py
python analysis/strength/check_strength.py
```

Table 3 uses [the original four controls](analysis/extra/scores.csv) on eight new references, two prompts and two seeds. The scripts verify 128 rows and 100 outputs and compute paired differences by reference, prompt and seed. [The original protocol](analysis/extra/protocol.json) and [image credits](analysis/extra/sources.csv) identify the inputs.

Figure 8 uses [two strength sweeps](analysis/strength/protocol.json). The [320 rows](analysis/strength/scores.csv) include those same 128 endpoint rows and 192 additional cases. The 292 distinct image files include four shared text-only outputs. The strength check recomputes the means and compares the endpoint hashes and scores with the original study. It allows a tolerance of 0.0001 for CLIP-Sim when the FP32 batch order changes. The companion strength reproduction archive contains the image inputs, generation code and scoring scripts. The sweeps have no new human ratings.

## Scope

The main evaluation, runtime and viewer study retain the team's aggregate results. The 280 original pairs, tuning logs, CLIP checkpoint name, individual V100 timings and raw ratings were unavailable. The extra study uses its own CLIP ViT-B/32 checkpoint. Compare those scores only within that study.

The [course repository](https://github.com/zzXavier/OnePhase-DLCV) and its [extra-data release](https://github.com/zzXavier/OnePhase-DLCV/tree/9dd346d5dca69cbef1fb691bfe34cd7abf931e33/extra-data) cover the original four conditions. The inference implementation comes from [DLCV-Project](https://github.com/JadeonLunowhy/DLCV-Project/tree/08ce3e361c7817a3b2aa9670606fe70be8f44015). Set `--radius 0.24 --transition-width 0.06` explicitly. The Python demo uses a default width of 0.02. The [browser illustration](https://zzxavier.github.io/OnePhase-DLCV/) demonstrates pixel-space fusion without a diffusion model.
