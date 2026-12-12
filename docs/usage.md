# Building the M-SWIR-RGB Data Descriptor

## Compile and check the papers

Run from the repository root with Python 3.11 or 3.12, Git, Poppler, latexmk and a TeX Live installation that provides XeLaTeX, BibTeX, TeX Gyre, ctex and Fandol. The manuscript build reads only the committed figures, tables, bibliography and supporting records. No image archives or trained models are needed.

```sh
python -m pip install -r requirements.txt
python scripts/check_environment.py
python scripts/check_tex_structure.py
latexmk -norc -xelatex -bibtex -interaction=nonstopmode -halt-on-error -outdir=build/en main_en.tex
latexmk -norc -xelatex -bibtex -interaction=nonstopmode -halt-on-error -outdir=build/en supplementary_en.tex
latexmk -norc -xelatex -bibtex -interaction=nonstopmode -halt-on-error -outdir=build/zh main_zh.tex
latexmk -norc -xelatex -bibtex -interaction=nonstopmode -halt-on-error -outdir=build/zh supplementary_zh.tex
python scripts/qa_manuscripts.py --language both
python -m unittest discover -s tests
```

The checks read the final build logs and PDF page boundaries. They recalculate the site totals, all 15 pairs at three thresholds, the known translation response and the earlier window overlap from saved records. They compare the rendering summary with the manuscript. Additional checks on older experiment files preserve the provenance of earlier work. Those neural model comparisons are outside the current Data Descriptor.

## Reproduce the measurements

Use the [extracted release instructions](../scripts/portable_README.md) and run the validator in a separate output directory. The distributed per-tile tables are also saved in [figures/source_data/descriptor](../figures/source_data/descriptor/). The release has three independent starting points.

| Input | What can be checked |
| --- | --- |
| Mosaics and support archives | Intensity masks, privacy exclusions, window sampling, site membership, local displacements and the added translations |
| All three archives | Frame projection, the original frame examples and replay of rendered mosaics with the stored transforms and gains |
| Original acquisition and processing workspaces | Selection among unretained colour candidates, original pose estimation and preparation of a new release |

Run `python scripts/descriptor_tables.py` from this repository to regenerate the site, threshold, processing and perturbation tables. The 15-pair table is also checked against each underlying measurement by `scripts/qa_descriptor.py`. To generate the five figures in a separate directory, replace `EXTRACTED_ROOT` with the directory that contains `data/` and `metadata/`.

```sh
python scripts/descriptor_figures.py EXTRACTED_ROOT --lang en --out build/figures
```

For Chinese labels, use `--lang zh` with Microsoft YaHei, Noto Sans CJK SC, SimHei or WenQuanYi Zen Hei. The code records the selected display regions. Changes to display contrast do not enter the numerical analyses.

## Interpret the checks

Each row in [mosaic_replay.csv](../figures/source_data/descriptor/mosaic_replay.csv) compares one decoded TIFF with one replay. The count is over individual values, so each colour pixel supplies three values. The 54 mosaics at C1–C9 were identical in the reference run. Separate redactions and JPEG re-encoding affect C10. Use the distributed C10 mosaics and masks as the reference. A machine with other numerical libraries may differ in rounding.

The [archive correspondence record](../figures/source_data/bench_20261124/archive_rgb_correspondence.json) describes the 70 earlier RGB patches. The [window list](../figures/source_data/bench_20261124/data_quality_windows.csv) supports the historical coverage calculation. Neither the selected samples nor the window overlap estimate identifies the original exposure times.
