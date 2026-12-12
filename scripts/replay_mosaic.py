"""Replay one released mosaic from distributed frames, transforms and gains."""
from pathlib import Path
import argparse
import json
import sys
import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/"src"))
from swir_rgb_mosaic.io_utils import read_gray, read_rgb
from swir_rgb_mosaic.pipeline import _apply_midtone_gain, _apply_privacy_redactions
from render_scene import render


def compare(root, site, band):
    d = json.loads((HERE/"render_parameters.json").read_text(encoding="utf-8"))[site]
    matrices = {int(k): np.array(v) for k, v in d["transforms"][band].items()}
    gains = {int(k): np.asarray(v) for k, v in d["gains"][band].items()}
    rgb = band == "RGB"
    name = "rgb.jpg" if rgb else band + ".png"
    read = read_rgb if rgb else read_gray
    frames = {k: read(root/"data/source_frames"/site/f"{k:02d}"/name) for k in matrices}
    out, valid = render(frames, matrices, tuple(d["size"]), gains, _apply_midtone_gain,
                        tone=128 if rgb else 72, post_crop=d["post_crop"])
    if site == "C10":
        cfg = yaml.safe_load((root/"benchmarks/configs/c10.yaml").read_text(encoding="utf-8"))
        out, _ = _apply_privacy_redactions(out, band, cfg["privacy"])
    filename = f"scene{site[1:]}" + ("" if rgb else f"_band{band[1:]}") + ".tif"
    ref = read(root/"data/mosaics"/site/filename)
    if out.shape != ref.shape or not valid.all():
        raise ValueError(f"Unexpected canvas or incomplete coverage for {site} {band}")
    delta = np.abs(out.astype(np.int16) - ref.astype(np.int16))
    return {"site": site, "modality": band, "shape":list(out.shape),
            "different_values":int(np.count_nonzero(delta)), "max_abs_DN":int(delta.max()),
            "mean_abs_DN":float(delta.mean())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", choices=[f"C{i}" for i in range(1,11)])
    parser.add_argument("band", choices=["RGB","B1","B2","B3","B4","B5"])
    parser.add_argument("--root", type=Path, default=HERE.parents[1])
    args = parser.parse_args()
    cv2.setNumThreads(4)
    print(json.dumps(compare(args.root, args.site, args.band)))
