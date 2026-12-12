"""Export frame mappings from the ten final build records into a staging directory.

Requires Python 3.10+, NumPy and Pillow. Only release-relative paths and numeric
metadata are written. The source build and the image archive are read-only.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image


MODALITIES = ("RGB", "B1", "B2", "B3", "B4", "B5")
STAGE = Path(__file__).resolve().parents[1] / "build" / "release_extras"


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked_path(release, name, expected, shape):
    require(name == expected, f"Unexpected archive path for {expected}")
    path = release / name
    with Image.open(path) as image:
        require(image.size == shape, f"Unexpected dimensions for {name}")
    return path


def verify_geometry(scene, g):
    # Both sets of final matrices have already been translated into cropped coordinates.
    # Reconstruct B1 independently from the pre-crop reference records as a consistency check.
    x0, y0, x1, y1 = g["crop"]["crop_box_xyxy_uncropped"]
    size = [x1 - x0, y1 - y0]
    if scene == "C5":
        extra = g["post_refinement_crop"]
        require(g["rgb_joint_refinement"]["success"] and extra["from_canvas"] == size,
                "Missing C5 joint refinement")
        left, top, right, bottom = extra["box_xyxy"]
        require([left, top, right, bottom] == [2, 2, 8123, 1628], "Unexpected final C5 crop")
        x0 += left
        y0 += top
        size = [right-left, bottom-top]
    require(size == g["canvas_size"] == g["crop"]["cropped_canvas_size"],
            f"Crop size mismatch at {scene}")
    shift = np.array([[1., 0., -x0], [0., 1., -y0], [0., 0., 1.]])
    for pos, reference in g["reference_to_output"].items():
        predicted = shift @ np.asarray(reference, dtype=float)
        np.testing.assert_allclose(predicted / predicted[2, 2], g["band_transforms"]["B1"][pos],
                                   atol=1e-9, rtol=0, err_msg=f"Crop mismatch at {scene}/{pos}")
    return tuple(size)


def collect(work, release):
    frames = read_table(release/"metadata"/"rawdata_release_manifest.csv")
    mosaics = read_table(release/"metadata"/"dataset_manifest.csv")
    require(len(frames) == 140 and len(mosaics) == 60, "Expected 140 views and 60 mosaics")
    files = {(r["scene"], r["modality"]): r for r in mosaics}
    axis = np.arange(32, 2048, 64)
    xy = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    grid = np.column_stack((xy, np.ones(len(xy))))
    transforms, coverage = [], []
    for index in range(1, 11):
        scene = f"C{index}"
        base = work / scene
        g = json.loads((base/"geometry"/"geometry.json").read_text(encoding="utf-8"))
        mw, mh = verify_geometry(scene, g)
        inputs = read_table(base/"manifests"/"input_manifest.csv")
        original = {(int(r["position"]), r["band"], r["frame"]): r["sha256"] for r in inputs}
        views = sorted((r for r in frames if r["scene"] == scene), key=lambda r: int(r["position"]))
        require({str(int(r["position"])) for r in views} == set(g["rgb_transforms"]),
                f"View mismatch at {scene}")
        for mod in MODALITIES:
            suffix = "" if mod == "RGB" else "_band" + mod[1]
            name = f"scene{index}{suffix}.tif"
            rec = files[scene, mod]
            path = checked_path(release, rec["filename"], f"data/mosaics/{scene}/{name}", (mw, mh))
            require(sha256(path) == rec["sha256"] == sha256(base/"candidate"/scene/name),
                    f"Mosaic hashes disagree at {scene}/{mod}")
        for row in views:
            pos = int(row["position"])
            for mod in MODALITIES:
                rgb = mod == "RGB"
                fw, fh = (2048, 2048) if rgb else (640, 512)
                name = "rgb.jpg" if rgb else mod + ".png"
                src = row["published_rgb" if rgb else "published_" + mod]
                path = checked_path(release, src, f"data/source_frames/{scene}/{pos:02d}/{name}", (fw, fh))
                digest = sha256(path)
                candidate = row["rgb_frame_index_within_position"] if rgb else ""
                initial = original[pos, mod, candidate]
                if rgb:
                    require(digest == row["rgb_sha256"], f"Unexpected RGB hash for {src}")
                if scene == "C10":
                    require(digest != initial, f"Found an unmodified original C10 frame at {src}")
                else:
                    require(digest == initial, f"Unexpected source change at {src}")
                matrices = g["rgb_transforms"] if rgb else g["band_transforms"][mod]
                matrix = np.asarray(matrices[str(pos)], dtype=float)
                require(matrix.shape == (3, 3) and np.isfinite(matrix).all() and matrix[2, 2] != 0,
                        f"Invalid transform at {src}")
                matrix /= matrix[2, 2]
                corners = np.array([[x, y, 1] for x in (0, fw-1) for y in (0, fh-1)])
                require((corners @ matrix[2] > 0).all(), f"Singular projection at {src}")
                record = dict(scene=scene, position=f"{pos:02d}", modality=mod, source_frame=src,
                              mosaic=files[scene, mod]["filename"], frame_width=fw, frame_height=fh,
                              mosaic_width=mw, mosaic_height=mh, anchor_position=f"{g['anchor_position']:02d}")
                record.update({f"h{i}{j}": repr(float(matrix[i,j])) for i in range(3) for j in range(3)})
                transforms.append(record)
                if rgb:
                    q = grid @ matrix.T
                    uv = q[:, :2] / q[:, 2:]
                    inside = ((uv >= 0) & (uv < [mw, mh])).all(axis=1)
                    coverage.append(dict(scene=scene, position=f"{pos:02d}", source_frame=src,
                                         frame_width=fw, frame_height=fh, sampled_points=len(grid),
                                         points_in_published_canvas=int(inside.sum()),
                                         frame_fraction_published=f"{inside.mean():.4f}",
                                         mosaic_canvas_width=mw, mosaic_canvas_height=mh))
    return transforms, coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="Build root containing C1 to C10")
    parser.add_argument("--release", type=Path, required=True, help="Extracted archive with data/ and metadata/")
    parser.add_argument("--out", type=Path, default=STAGE, help="Separate staging directory")
    args = parser.parse_args()
    for source in (args.work.resolve(), args.release.resolve()):
        require(not args.out.resolve().is_relative_to(source), "Write to a separate staging directory")
    transforms, coverage = collect(args.work, args.release)
    metadata = args.out / "metadata"
    write_table(metadata/"frame_transforms.csv", transforms)
    write_table(metadata/"frame_to_mosaic_coverage.csv", coverage)
    command = args.out/"benchmarks"/"scripts"/"map_frame.py"
    command.parent.mkdir(parents=True, exist_ok=True)
    command.write_text(MAP_FRAME, encoding="utf-8", newline="\n")
    (metadata/"geometry_README.md").write_text(GUIDE, encoding="utf-8", newline="\n")
    subprocess.run([sys.executable, str(command), "--check"], check=True)
    old = read_table(args.release/"metadata"/"frame_to_mosaic_coverage.csv")
    old_counts = {(r["scene"], int(r["position"])): int(r["points_in_published_canvas"]) for r in old}
    changed = sum(old_counts[r["scene"], int(r["position"])] != r["points_in_published_canvas"]
                  for r in coverage)
    print(f"Compared with input release, {changed} of {len(coverage)} sampled RGB counts differ.")


# The release client is self-contained and never reads the production build.
MAP_FRAME = r'''"""Map native-frame and cropped-mosaic pixel coordinates (Python 3.9+, NumPy)."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def project(matrix, xy):
    points = np.atleast_2d(np.asarray(xy, dtype=float))
    mapped = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    if not np.isfinite(mapped).all() or np.any(np.abs(mapped[:, 2]) < 1e-12):
        raise ValueError("Non-finite coordinates or point at infinity")
    return mapped[:, :2] / mapped[:, 2:]


def inside(xy, width, height):
    return ((xy >= 0) & (xy < [width, height])).all(axis=-1)


def load_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def H(row):
    return np.array([[float(row[f"h{i}{j}"]) for j in range(3)] for i in range(3)])


def rgb_coverage(matrix, width, height):
    axis = np.arange(32, 2048, 64)
    grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    return int(inside(project(matrix, grid), width, height).sum())


def check(rows, coverage):
    counts = {(r["scene"], r["position"]): int(r["points_in_published_canvas"]) for r in coverage}
    keys = {(r["scene"], r["position"], r["modality"]) for r in rows}
    expected = {(s, p, m) for s, p in counts for m in ("RGB", "B1", "B2", "B3", "B4", "B5")}
    if len(rows) != 840 or len(counts) != len(coverage) or len(counts) != 140 or keys != expected:
        raise ValueError("Incorrect number or identities of frame records")
    anchors = set()
    maximum = 0.0
    for row in rows:
        matrix = H(row)
        w, h = int(row["frame_width"]), int(row["frame_height"])
        points = np.array([[x, y] for x in (0, w/2, w-1) for y in (0, h/2, h-1)])
        restored = project(np.linalg.inv(matrix), project(matrix, points))
        maximum = max(maximum, float(np.abs(restored - points).max()))
        if row["modality"] == "RGB":
            tally = rgb_coverage(matrix, int(row["mosaic_width"]), int(row["mosaic_height"]))
            if tally != counts[row["scene"], row["position"]]:
                raise ValueError(f"Footprint mismatch for {row['source_frame']}")
        if row["modality"] == "B1" and row["position"] == row["anchor_position"]:
            anchors.add(row["scene"])
            if not np.allclose(matrix[:, :2], [[3.2, 0], [0, 3.2], [0, 0]], atol=1e-10, rtol=0):
                raise ValueError(f"Anchor scale mismatch for {row['scene']}")
    if len(anchors) != 10 or maximum > 1e-8:
        raise ValueError("Failed anchor or numerical inverse check")
    return dict(transforms=len(rows), anchors=len(anchors), rgb_counts=len(counts),
                max_round_trip_error_px=maximum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="*", help="SCENE POSITION MODALITY X Y")
    parser.add_argument("--inverse", action="store_true", help="Project from mosaic to frame")
    parser.add_argument("--check", action="store_true", help="Check matrix inverses, scales and coverage")
    parser.add_argument("--metadata", type=Path, default=Path(__file__).resolve().parents[2]/"metadata")
    args = parser.parse_args()
    rows = load_table(args.metadata / "frame_transforms.csv")
    if args.check:
        if args.query or args.inverse:
            parser.error("Use --check by itself or with --metadata")
        print(json.dumps(check(rows, load_table(args.metadata / "frame_to_mosaic_coverage.csv"))))
        return
    if len(args.query) != 5:
        parser.error("Expected SCENE POSITION MODALITY X Y, e.g. C5 05 B1 320 256")
    scene, position, modality, x, y = args.query
    key = (scene.upper(), position.zfill(2), modality.upper())
    row = next((r for r in rows if (r["scene"], r["position"], r["modality"]) == key), None)
    if not row:
        parser.error("No such scene, position and modality")
    matrix = H(row)
    try:
        point = np.array([float(x), float(y)])
        result = project(np.linalg.inv(matrix) if args.inverse else matrix, point)[0]
    except ValueError as error:
        parser.error(str(error))
    frame, mosaic = (result, point) if args.inverse else (point, result)
    print(json.dumps(dict(source_frame=row["source_frame"], mosaic=row["mosaic"],
                          frame_xy=frame.tolist(), mosaic_xy=mosaic.tolist(),
                          in_frame=bool(inside(frame, int(row["frame_width"]), int(row["frame_height"]))),
                          in_mosaic=bool(inside(mosaic, int(row["mosaic_width"]), int(row["mosaic_height"]))))))


if __name__ == "__main__":
    main()
'''

GUIDE = r'''# Frame and mosaic coordinates

`metadata/frame_transforms.csv` contains 840 transformations, one per released
source frame. Identify a row by `scene`, `position` (two digits) and `modality`
(RGB, B1, B2, B3, B4 or B5). The paths `source_frame` and `mosaic` are relative
to the release root. Widths and heights are in pixels. `anchor_position`
identifies the view whose B1 frame defines the common scale for its scene.

## Example

Run these commands from the release root with Python 3.9 or newer and NumPy.
The coordinate queries only require the CSV and script. The check also reads
`metadata/frame_to_mosaic_coverage.csv`.

```console
python benchmarks/scripts/map_frame.py C5 05 B1 320 256
python benchmarks/scripts/map_frame.py C5 05 B1 3900.8 814.6 --inverse
python benchmarks/scripts/map_frame.py C5 05 RGB 1024 1024
python benchmarks/scripts/map_frame.py --check
```

The first command maps B1 (320, 256) to mosaic (3900.8, 814.6). The second
recovers the source coordinates. The RGB example gives approximately
(3711.249, 830.994) on the same mosaic grid. The final command checks all
840 numerical inverses at nine source locations per frame, the ten B1
anchor scales and all 140 sampled RGB footprint counts. These are numerical
consistency checks. They cannot establish physical registration accuracy.

## Mapping convention

Coordinates are zero-based pixel centres. The top-left centre is (0, 0),
x increases rightward and y downward. Read `h00` through `h22` as the three
rows of H. Use double precision and retain fractional coordinates.

```text
[a, b, c]^T = H [x, y, 1]^T
(u, v) = (a/c, b/c)
```

For the reverse mapping, choose a particular frame and apply the same rule
with the inverse of H to (u, v). To move from frame A to frame B of the same
scene, the composite matrix is inverse(H_B) H_A. Check the bounds in both
frames and in the shared mosaic. The command reports membership using
0 <= x < width and 0 <= y < height. Multiple frames can cover a location.
The mapping describes geometry only. It omits seam weights and changes in
brightness, and cannot establish which frame contributed intensity at a pixel.

Use the native frame dimensions directly, 2048 by 2048 for RGB and 640 by
512 for SWIR. Each H already incorporates the RGB matching scale where
applicable, the per-view transformation and the final crop. Do not resize the
frame or subtract crop offsets again. At the B1 anchor, one native pixel spans
3.2 output pixels per axis. Elsewhere the local scale can vary.

C2 uses its final bundle-adjusted homographies. C5 includes joint RGB refinement
and a second common crop from 8133 by 1630 to 8121 by 1626, with origin (2, 2)
relative to the intermediate mosaic. These adjustments are already included in H.

## Footprints and masks

The coverage table samples a 32 by 32 grid on each selected RGB frame at
coordinates 32, 96, ..., 2016 on both axes. The numerator counts projections
inside the final mosaic bounds. `frame_fraction_published` is this count divided
by 1024, rounded to four decimals. This estimates geometric coverage of a frame,
without accounting for seams, clipping or redaction. Version 1.0.1 corrects
a second subtraction of the crop origin in the earlier coverage calculation.
The correction affects the metadata only.

Use `usability_masks/<scene>/redaction.png` to exclude masked mosaic regions and
`usability_masks/<scene>/joint.png` to select jointly usable pixels. Frame
redaction and mosaic redaction were applied separately. Projection of a mosaic
mask cannot replace the frame-level privacy treatment. Geometric projection
does not recover occluded, clipped, blended or redacted content.
'''


if __name__ == "__main__":
    main()
