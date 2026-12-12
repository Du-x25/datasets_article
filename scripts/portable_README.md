# Validating M-SWIR-RGB from an extracted release

Use the directory containing `data/mosaics/`, `usability_masks/`, `metadata/`, `support/` and `benchmarks/` as the working directory. The 60 mosaic TIFFs and the masks, metadata, support and benchmark files suffice for these checks. The selected source frames are optional for this workflow.

In a Python 3.11 or 3.12 environment, run

```sh
python -m pip install -r benchmarks/scripts/portable_requirements.txt
python benchmarks/scripts/portable_validate.py --root . --out ../mswir_validation
```

For a quick check of image digests, masks, fold membership and windows, append `--skip-geometry` and use a separate output folder. This skips the two phase-correlation analyses. The script processes one site at a time on CPU. The reference run used Python 3.12.4, NumPy 1.26.4, Pillow 10.3.0, PyYAML 6.0.1, SciPy 1.13.1 and scikit-image 0.23.2. Other numerical libraries can yield small differences in shifts or correlations near thresholds.

## Reading a paired C1 window

The first admissible C1 window is `C1_w000000`. Its upper-left pixel is (0, 0) and it contains 43,922 jointly valid pixels. To read the example from the output folder while still in the release root, run the following in Python.

```python
import numpy as np
from PIL import Image

with np.load("../mswir_validation/portable_c1_window.npz", allow_pickle=False) as sample:
    x, y = map(int, sample["xy"])
    rgb, swir, joint = sample["rgb"], sample["swir"], sample["joint"]
    assert str(sample["window_id"]) == "C1_w000000"
    assert rgb.shape == (256, 256, 3) and swir.shape == (256, 256, 5)
    assert joint.dtype == bool and joint.sum() == 43922
    print(swir[joint].mean(axis=0))  # mean DN for B1 through B5

with Image.open("data/mosaics/C1/scene1_band1.tif") as im:
    b1 = np.asarray(im.crop((x, y, x + 256, y + 256)))
np.testing.assert_array_equal(swir[..., 0], b1)
```

Coordinates are zero-based, x increases to the right and y increases downward. NumPy indexing is `image[y:y+height, x:x+width]`. Both image stacks contain uncalibrated uint8 digital numbers. Apply the joint mask when scoring.

## What is checked

* `portable_site_summary.csv` gives dimensions, redaction counts, joint support and window totals. The validator verifies SHA-256 for all 60 TIFFs against `metadata/dataset_manifest.csv`. It reconstructs the six DN masks using 0 < DN < 250 on every channel, draws the half-open mosaic redaction boxes from the packaged YAML configurations and checks the joint mask pixel by pixel. In `redaction.png`, 255 marks excluded pixels. In the six DN masks, the joint mask and the geometry/privacy support, 255 marks retained pixels. The final common crop supplies the geometric extent. The legacy draft package had outdated C2 and C5 geometry-mask dimensions. Only for those two known draft rasters the script reports a warning and reconstructs support from the crop and boxes in memory.
* The `logged_` columns come from the recorded pipeline diagnostics. The validator scales the recorded RGB–B1 holdout P95 by the longest mosaic edge divided by 1,200. It does not rerun feature matching, bundle adjustment or mosaicking.
* `portable_windows.csv` lists all 5,893 admitted windows, including 256 × 256 image coordinates and the joint-pixel count. The 128-pixel grid includes the final legal start in each dimension. A window must avoid every privacy box and contain at least 50% joint support. `portable_folds.csv` lists the five 6/2/2 site partitions. Join these files by `site` and select a fold to assign roles. Each site enters the test role once. Window IDs, boxes and roles are compared against the distributed tables and the saved benchmark protocol where available.
* `portable_summary.json` records totals, ranges, validated protocol files and the first C1 window. The ten sites contain 88,861,466 jointly valid pixels. A discrepancy in the mask reconstruction, TIFF integrity, protocol comparison or expected totals raises an error.
* `portable_geometry_checks.csv` provides one row per tile and unordered modality pair. The separate audit grid uses 256 × 256 full tiles at stride 256 without an appended edge tile. Tiles require at least 95% joint support. The 432 tiles give 6,480 checks across 15 pairs. Sobel gradient magnitudes are computed on the mosaics using greyscale RGB (0.299 R + 0.587 G + 0.114 B). Each gradient tile is demeaned and multiplied by a separable Hann window before phase correlation with tenfold DFT upsampling. Estimated shifts are corrections applied to the second modality. For shifts up to 16 output pixels in Euclidean norm, the validator measures normalized cross-correlation of the original gradient magnitudes after linear translation, omitting a 16-pixel border. Blank correlations indicate shifts outside this range.
* `portable_geometry_summary.csv` reports total, excluded and judgeable checks plus conditional medians, RMSE, 95th percentiles and shares at most 2 pixels. Filter by `site`, `group_or_pair` and `min_r_grad` (0.20, 0.25 or 0.30). `ALL` pools tile-pair checks. Sites with more judgeable tiles contribute more observations. Missing values indicate no judgeable checks.
* `portable_shift_checks.csv` and `portable_shift_summary.csv` test whether the estimated correction changes as expected when each of the 2,160 RGB–SWIR pairs is perturbed. The SWIR intensity tile is translated four output pixels right and three up by integer shifts with reflected edges (SciPy `reflect`), then the gradient and phase estimate are recomputed. RGB and the list of eligible tiles stay fixed. Both estimates must satisfy the 16-pixel and 0.25 correlation criteria. The error is the Euclidean distance between the observed change in the correction vector and the expected increment (−4, +3). Statistics and the share within 1 pixel use only these dual-pass pairs. This tests the estimator's response to a known additional translation. It cannot establish absolute registration accuracy or the location of corresponding landmarks.

The numerical checks cover the supplied mosaics and evaluation support. They do not evaluate source-frame privacy by visual inspection, train models or reproduce neural predictions.
