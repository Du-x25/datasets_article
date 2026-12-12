"""Prepare reproducible release extras from a local production working tree."""
import argparse
import json
import shutil
from pathlib import Path

def stage(mosaic, gen, dest):
    dest.mkdir(exist_ok=True, parents=True)
    pkg = Path("src/swir_rgb_mosaic")
    (dest / pkg).mkdir(exist_ok=True, parents=True)
    for f in (mosaic/pkg).glob("*.py"):
        shutil.copyfile(f, dest/pkg/f.name)
    for filename in ("requirements.txt", "run.py"):
        shutil.copyfile(mosaic/filename, dest/filename)
    shutil.copyfile(gen/"v3_pipeline/render_scene.py", dest/"render_scene.py")
    shutil.copyfile(Path(__file__).with_name("replay_mosaic.py"), dest/"replay_mosaic.py")
    # The C5 add-on was run between estimating the first transforms and the final crop.
    code = (gen/"work/refine_c5_rgb.py").read_text(encoding="utf-8")
    code = code[:code.index("scale=.25")]
    code = code.replace("sys.path.insert(0,'D:/A_projects/swir_rgb_scene_mosaic/src')",
                        "root = Path(__file__).resolve().parent\nsys.path.insert(0, str(root/'src'))")
    code = code.replace("root=Path('D:/A_projects/swir_rgb_scene_mosaic');base=root/'work/repair_20260924/C5'",
                        "base=root/'work/C5'")
    code = code.replace("root/'configs/repair_20260924/c5.yaml'", "root.parent/'configs/c5.yaml'")
    code = code.replace("f'D:/Data_dir/SWIR-RGB/rawdata/C5/swir/{k:02d}/B1.png'",
                        "root.parent.parent/f'data/source_frames/C5/{k:02d}/B1.png'")
    assert 'D:/' not in code
    (dest/"refine_c5_rgb.py").write_text(code, encoding="utf8")
    records = {}
    for i in range(1, 11):
        site = f"C{i}"
        folder = mosaic/"work/current_v3"/site
        geo = json.loads((folder/"geometry/geometry.json").read_text(encoding="utf8"))
        bm = json.loads((folder/"qa/blend_diagnostics.json").read_text(encoding="utf8"))
        records[site] = dict(size=geo["canvas_size"], post_crop=geo.get("post_refinement_crop"),
                             transforms={"RGB":geo["rgb_transforms"], **geo["band_transforms"]},
                             gains={k:bm[k]["gains"] for k in ["RGB","B1","B2","B3","B4","B5"]})
    (dest/"render_parameters.json").write_text(json.dumps(records,indent=2)+"\n",encoding="utf8")
    (dest/"README.md").write_text("""# From individual frames to the released canvas

The selected source frames, final projection matrices and frozen gains permit a rendering check without recovering the acquisition archive. Install the dependencies in requirements.txt. From the extracted release root run

    python benchmarks/mosaicking/replay_mosaic.py C3 B1

Change B1 to RGB or any of B2 through B5. Each invocation compares a single
rendered array to its TIFF and reports pixel differences. No input files are
changed. C5 is blended on its pre-trim canvas and cropped after rendering.
C10 was separately redacted at frame and mosaic levels. The frame redaction
changes input values and interpolation near masks. Do not expect exact C10
reconstruction. The shipped TIFFs and joint masks define the reference data.
Rounding can vary by numerical library and hardware.

## From acquisition files

The src/ tree and run.py document the production algorithm. The YAMLs in
../configs use the acquisition layout. They retain the design of the camera
bursts and cannot be used unchanged with the selected-frame directory.
The original 441 unused RGB candidates are excluded. Use replay_mosaic.py
for the distributed inputs. render_parameters.json stores the final native
frame-to-canvas matrices in row-major order, gains indexed by view, output
width and height, and the post-blending trim. render_scene.py replays the
two-scale seam blend using these parameters. Matrix coordinates already
include the final crop. See ../../metadata/geometry_README.md.

For provenance, refine_c5_rgb.py documents the C5-only additional fit. It
uses the pre-refinement geometry and intermediate selected RGB files in a
production workspace, which are not needed for the released replay. For C5
the fitted colour projections were used to re-render before cropping to
[2,2,8123,1628) in the 8133 by 1630 canvas. The final projections include
the translation of the output origin. The production CLI includes optional
publishing utilities for internal workspaces. Do not run publication steps
on the distributed copy.
""", encoding="utf8")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mosaic", type=Path)
    ap.add_argument("gen", type=Path)
    ap.add_argument("--dest", type=Path, default=Path("build/release_extras/benchmarks/mosaicking"))
    a = ap.parse_args()
    stage(a.mosaic, a.gen, a.dest)
