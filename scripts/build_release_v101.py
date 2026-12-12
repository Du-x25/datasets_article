"""Build the M-SWIR-RGB v1.0.1 distribution from the v1.0.0 upload files.

    python scripts/build_release_v101.py --source <v1.0.0> --output <v1.0.1>
    python scripts/build_release_v101.py --source <v1.0.0> --output <v1.0.1> --verify-only

Python 3.10+, NumPy and Pillow. The source archives are read only. All image
ZIPs are copied byte-for-byte. No paths outside the output folder are written.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from PIL import Image

VERSION = "1.0.1"
LEGACY = "1.0.0"
MOSAICS, SOURCES, SUPPORT = "mosaics_60tiffs", "source_frames_840", "masks_metadata_support_benchmarks"
GUIDE = "README.md"
CHECKSUMS = "SHA256SUMS.txt"
DATA_LICENSE, CODE_LICENSE = "LICENSE_DATA_CC_BY_4.0.txt", "LICENSE_CODE_MIT.txt"
TOP = [GUIDE, DATA_LICENSE, CODE_LICENSE]
SITES = [f"C{i}" for i in range(1, 11)]
MODES = ["RGB", "B1", "B2", "B3", "B4", "B5"]
ROLES = ["train", "validation", "test"]
GEOMETRY = "support/v3_geometric_privacy_support"
BENCH = "benchmarks/source_data/results_20261109"
TOOLS = ["portable_validate.py", "portable_requirements.txt", "portable_README.md"]
ROOT = Path(__file__).resolve().parent
TITLE = ("M-SWIR-RGB: Scene-Level Paired RGB and Five-Band Short-Wave "
         "Infrared Dataset for Cross-Spectral Synthesis")
WINDOW = {"size": 256, "stride": 128, "append_last_start": True,
          "geometry_privacy_all_pixels_valid": True, "dynamic_range_minimum_fraction": 0.5,
          "all_pixels_valid": False}
ENCODING = {
    "RGB.png": "255 if every RGB channel satisfies 0 < DN < 250, else 0",
    "B1.png..B5.png": "255 if the respective band satisfies 0 < DN < 250, else 0",
    "redaction.png": "255 = privacy exclusion, 0 = no registered exclusion",
    "joint.png": "255 = all six modality masks are 255 and redaction.png is 0, else 0",
    "geometric_privacy_support": "255 = inside the published cropped canvas and redaction.png is 0, else 0",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def name(module, version=VERSION):
    return f"M-SWIR-RGB_v{version}_{module}.zip"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def hash_file(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_json(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def read_csv(data):
    return list(csv.DictReader(data.decode("utf-8-sig").splitlines()))


def to_csv(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def to_mask(data):
    with Image.open(io.BytesIO(data)) as img:
        a = np.asarray(img)
        require(img.mode == "L" and not np.any((a != 0) & (a != 255)), "Unexpected mask encoding")
        return a == 255


def as_png(mask):
    buf = io.BytesIO()
    Image.fromarray(mask.astype(np.uint8) * 255).save(buf, format="PNG")
    return buf.getvalue()


def parse_sums(directory):
    lines = (directory / CHECKSUMS).read_text(encoding="utf-8-sig").splitlines()
    pairs = [line.split(None, 1) for line in lines]
    values = {file: h for h, file in pairs}
    require(len(values) == len(lines), "Repeated file in SHA256SUMS")
    return values


def check_files(directory, version):
    """Hash all members, also validating CRC and duplicate paths, without extracting."""
    sums, size, count = parse_sums(directory), 0, 0
    for module, expected in [(MOSAICS, 60), (SOURCES, 840), (SUPPORT, None)]:
        with ZipFile(directory / name(module, version)) as archive:
            if expected is not None:
                require(len(archive.infolist()) == expected, f"Wrong member count in {module}")
            for item in archive.infolist():
                path = item.filename
                require(not path.startswith("/") and "\\" not in path and ":" not in path and
                        ".." not in path.split("/") and not item.is_dir(), f"Unsafe path {path}")
                require(digest(archive.read(item)) == sums.pop(path, None), f"Digest mismatch {path}")
                size += item.file_size
                count += 1
    for path in TOP:
        require(hash_file(directory / path) == sums.pop(path, None), f"Digest mismatch {path}")
        size += (directory / path).stat().st_size
        count += 1
    require(not sums, f"Missing files {list(sums)[:5]}")
    return count, size


def parts(directory, version):
    with ZipFile(directory / name(SUPPORT, version)) as archive:
        return {k: archive.read(k) for k in archive.namelist()}


def starts(n):
    grid = list(range(0, n - 255, 128))
    if grid[-1] != n - 256:
        grid.append(n - 256)
    return grid


def derive_windows(site, joint, geom):
    h, w = joint.shape
    rows = []
    for y in starts(h):
        for x in starts(w):
            region = np.s_[y:y+256, x:x+256]
            if geom[region].all() and np.count_nonzero(joint[region]) >= 32768:
                rows.append(dict(window_id=f"{site}_w{len(rows):06d}", site=site,
                                 x=x, y=y, width=256, height=256))
    return rows


def formal_protocol(files):
    protocol = json.loads(files[f"{BENCH}/protocols.json"])
    folds, roles = [], []
    for number, sets in enumerate(protocol["folds"], 1):
        require(list(map(len, sets)) == [6, 2, 2], "Fold ratio")
        fold = {"fold": number}
        for role, ids in zip(ROLES, sets):
            fold[role] = [f"C{i}" for i in ids]
            roles.extend(dict(fold=number, site=site, role=role) for site in fold[role])
        require(sorted(sum(sets, [])) == list(range(1, 11)), f"Fold {number} is not site-disjoint")
        folds.append(fold)
    require(len(folds) == 5 and sorted(r["site"] for r in roles if r["role"] == "test") == sorted(SITES),
            "Each site must be held out exactly once")
    inventory = json.loads(files[f"{BENCH}/training_inventory.json"])
    main = [run for run in inventory if run["task"]["experiment"] == "EX2"]
    require(len(main) == 225 and len(inventory) == 270, "Run counts disagree")
    for run in main:
        task, params = run["task"], run["scientific_parameters"]
        fold = folds[task["fold"] - 1]
        require(run["updates_done"] == params["max_updates"] == 16680 and params["batch_size"] == 8
                and task["train_seed"] == 11 and params["augmentation"] == "D4_uniform_8"
                and params["checkpoint_selection"] == "fixed_validation_windows_site_equal_psnr"
                and all(task[key] == fold[role] for key, role in zip(["train_sites", "val_sites", "test_sites"], ROLES)),
                f"Training inventory mismatch {task['task_id']}")
    active = {
        "revision": VERSION, "status": "released_evaluation_protocol", "physical_sites": 10,
        "site_identity_evidence": "author confirmation of distinct sites",
        "folds": folds, "fold_file": "support/folds.csv", "window_file": "support/windows.csv",
        "coordinates": "zero-based top-left x,y on the published mosaic, width,height in pixels",
        "training_window": WINDOW, "window_count": len(protocol["windows"]),
        "validation_rule": protocol["validation_rule"], "max_validation_per_site": protocol["max_validation_per_site"],
        "evaluation_pixels": "joint.png == 255", "evaluation_total": 88861466,
        "geometry_and_privacy": f"{GEOMETRY}/manifest.json",
        "reference_benchmark": {
            "models": ["DRUNet", "pix2pix", "TFD-GAN"], "seeds": [11], "batch_size": 8,
            "updates_per_run": 16680, "augmentation": "D4_uniform_8",
            "selection": "Validation-based checkpoint and input selection. Report test scores with equal weight per site.",
            "runs": len(main), "inventory": f"{BENCH}/training_inventory.json",
            "historical_protocols": f"{BENCH}/protocols.json",
            "random_split_controls": "EX3 entries are separate overlap diagnostics."
        }
    }
    return active, roles, protocol["windows"]


def masks_and_protocol(files):
    """Regenerate full-canvas support and compare all coordinates to the frozen benchmark."""
    active, roles, reference = formal_protocol(files)
    stats, sites, windows = [], [], []
    for site in SITES:
        root = f"usability_masks/{site}"
        redaction = to_mask(files[f"{root}/redaction.png"])
        joint = to_mask(files[f"{root}/joint.png"])
        geom = ~redaction
        h, w = geom.shape
        path = f"{GEOMETRY}/{site}.png"
        files[path] = as_png(geom)
        sites.append(dict(site=site, pixels=int(geom.sum()), width=w, height=h, path=path,
                          sha256=digest(files[path])))
        selected = derive_windows(site, joint, geom)
        windows.extend(selected)
        stats.append(dict(site=site, width=w, height=h, pixels=h*w, redacted_pixels=int(redaction.sum()),
                          joint_pixels=int(joint.sum()), joint_fraction=float(joint.mean()), windows=len(selected)))
    require(len(windows) == len(reference) == 5893, "Wrong window count")
    require(sum(s["joint_pixels"] for s in stats) == 88861466, "Joint count differs")
    for row, recorded in zip(windows, reference):
        require([row["x"], row["y"], row["width"], row["height"]] == recorded["box"]
                and row["site"] == recorded["site"] and row["window_id"] == recorded["id"],
                f"Wrong source coordinate {row}")
    files["support/current_protocol.json"] = to_json(active)
    files["support/windows.csv"] = to_csv(windows)
    files["support/folds.csv"] = to_csv(roles)
    files[f"{GEOMETRY}/manifest.json"] = to_json({
        "version": VERSION, "status": "cropped_canvas_minus_registered_privacy_exclusions",
        "encoding": ENCODING["geometric_privacy_support"],
        "scope": "Arithmetic complement of redaction.png. No local alignment or motion certification.",
        "sites": sites})
    files["metadata/usability_masks_manifest.json"] = to_json({
        "version": VERSION, "snapshot": "data/mosaics", "encoding": ENCODING,
        "window": WINDOW, "protocol": "support/current_protocol.json", "stats": stats})
    files["metadata/site_summary.csv"] = to_csv(stats)


def metadata(files, sums):
    def table(key):
        return read_csv(files[f"metadata/{key}.csv"])

    def save(key, rows):
        files[f"metadata/{key}.csv"] = to_csv(rows)

    # YAML path substitutions and newline normalization change the distributed bytes.
    for k, data in files.items():
        if k.startswith("benchmarks/configs/") and k.endswith(".yaml"):
            files[k] = data.replace(b"\r\r\n", b"\n").replace(b"\r\n", b"\n")
    mosaics = table("dataset_manifest")
    for row in mosaics:
        row["original_config_sha256"] = row["config_sha256"]
        row["config_sha256"] = digest(files[row["config"]])
    save("dataset_manifest", mosaics)
    frames = table("rawdata_release_manifest")
    frame_by_id = {(r["scene"], r["position"]): r for r in frames}
    require(len(frame_by_id) == 140, "Source positions")
    for row in frames:
        row["pre_redaction_selection_verified_bit_exact"] = row.pop("selection_verified_bit_exact")
        row["released_rgb_is_unmodified"] = str(row["privacy_redacted"] == "False")
        for band in MODES[1:]:
            row[f"{band}_sha256"] = sums[row[f"published_{band}"]]
    save("rawdata_release_manifest", frames)
    # The legacy table subtracted a crop offset that was already present in
    # the transforms. Only include the corrected table produced by --extras.
    del files["metadata/frame_to_mosaic_coverage.csv"]
    provenance = table("source_provenance")
    for row in provenance:
        base = "data/source_frames/" + row["scene"]
        row["rgb_source"] = base + "/{position}/rgb.jpg"
        row["swir_source"] = base + "/{position}/{band}.png"
    save("source_provenance", provenance)
    acquisition = table("acquisition_provenance")
    for row in acquisition:
        if row["scene"] == "C8":
            require(row["acquisition_date"] == "2025-04-30", "C8 date")
            row["date_evidence"] = "author_confirmation_2026-10-15"
        row["metadata_revision"] = VERSION
    save("acquisition_provenance", acquisition)
    save("scene_quality_summary", table("scene_quality_summary"))
    key = "metadata/privacy_redaction_layers.json"
    privacy = json.loads(files[key])
    privacy["source_of_truth"] = "benchmarks/configs/c10.yaml privacy.boxes_xyxy for cropped mosaics"
    privacy["mask_encoding"] = ENCODING
    privacy["attestation"] = (
        "The author reports visual screening of the mosaics and selected frames. The seven C10 "
        "mosaic exclusions and eight source-frame exclusions have different fields of view. "
        "The stored boxes do not certify the absence of other identifiers."
    )
    files[key] = to_json(privacy)
    files["support/tiepoint_validation_template.csv"] = to_csv(read_csv(files["support/tiepoint_validation_template.csv"]))


def validate_arrays(files, image_zip):
    """Compare the published raster values to all masks and regenerate per-site statistics."""
    result = []
    with ZipFile(image_zip) as archive:
        for site in SITES:
            root = f"usability_masks/{site}"
            redaction = to_mask(files[f"{root}/redaction.png"])
            joint = to_mask(files[f"{root}/joint.png"])
            geom = to_mask(files[f"{GEOMETRY}/{site}.png"])
            require(np.array_equal(geom, ~redaction), f"{site} coverage mask")
            valid, any_swir_high = np.ones_like(joint), np.zeros_like(joint)
            for index, mode in enumerate(MODES):
                suffix = f"_band{index}" if index else ""
                path = f"data/mosaics/{site}/scene{site[1:]}{suffix}.tif"
                with Image.open(io.BytesIO(archive.read(path))) as im:
                    arr = np.asarray(im)
                require(arr.shape == (joint.shape if index else (*joint.shape, 3)) and arr.dtype == np.uint8,
                        f"Shape or type mismatch {path}")
                mask = (arr > 0) & (arr < 250)
                if not index:
                    mask = np.all(mask, axis=2)
                    rgb_high = np.any(arr >= 250, axis=2).mean()
                    rgb_low = np.any(arr <= 2, axis=2).mean()
                else:
                    any_swir_high |= arr >= 250
                require(np.array_equal(mask, to_mask(files[f"{root}/{mode}.png"])), f"Mask mismatch {site} {mode}")
                valid &= mask
            require(np.array_equal(valid & geom, joint), f"{site} joint mask")
            result.append(dict(scene=site, pixels=joint.size, rgb_any_channel_ge250=float(rgb_high),
                               rgb_any_channel_le2=float(rgb_low), any_swir_ge250=float(any_swir_high.mean()),
                               all_six_in_range=float(valid.mean()), joint_after_privacy=float(joint.mean())))
    return to_csv(result)


def check_frame_layout(files, frame_zip):
    """Inspect all frame encodings and the interiors of the registered C10 boxes."""
    details = json.loads(files["metadata/privacy_redaction_layers.json"])["source_frames_privacy"]
    boxes = details["c10_per_position_boxes"]
    require(len(boxes) == 15 and len({v for b in boxes.values() for v in b["plates"]}) == 8,
            "Unexpected C10 privacy registration")
    checks = 0
    with ZipFile(frame_zip) as archive:
        for row in read_csv(files["metadata/rawdata_release_manifest.csv"]):
            site, pos = row["scene"], row["position"]
            for band in ["rgb", *MODES[1:]]:
                rgb = band == "rgb"
                path = row[f"published_{band}"]
                shape = (2048, 2048) if rgb else (640, 512)
                with Image.open(io.BytesIO(archive.read(path))) as im:
                    require(im.format == ("JPEG" if rgb else "PNG") and im.mode == "RGB"
                            and im.size == shape, f"Frame encoding {path}")
                    if not rgb:
                        values = np.asarray(im)
                        require(np.array_equal(values[:, :, 0], values[:, :, 1])
                                and np.array_equal(values[:, :, 0], values[:, :, 2]), f"SWIR planes {path}")
                    if site == "C10":
                        regions = (boxes[pos]["rgb_boxes_xyxy"] if rgb else
                                   boxes[pos]["swir_boxes_xyxy"][band])
                        a = np.asarray(im.convert("L"))
                        for x0, y0, x1, y1 in regions:
                            require(0 <= x0 < x1 <= im.width and 0 <= y0 < y1 <= im.height,
                                    f"Invalid source box {path}")
                            # The JPEG boundary is affected by compression.
                            margin = min(20, (x1-x0)//4, (y1-y0)//4)
                            interior = a[y0+margin:y1-margin, x0+margin:x1-margin]
                            require(np.ptp(interior) == 0, f"Nonuniform registered box interior {path}")
                            checks += 1
    require(checks == 216, f"Unexpected registered frame box count {checks}")
    return checks


def extras_for_package(directory, files):
    if directory is not None:
        require(directory.is_dir(), f"Missing extras directory {directory}")
        for f in sorted(directory.rglob("*")):
            rel = f.relative_to(directory)
            if f.is_dir() or "__pycache__" in rel.parts or f.suffix in {".pyc", ".pyo"}:
                continue
            require(f.resolve().is_relative_to(directory.resolve()) and not f.is_symlink(),
                    f"Invalid extra file {rel}")
            path = rel.as_posix()
            require(rel.parts[0] in {"metadata", "benchmarks", "support"} and path not in files,
                    f"Invalid or duplicate extra {path}")
            require(not any(s.startswith(".") for s in rel.parts), f"Unexpected hidden file {path}")
            files[path] = f.read_bytes()


def docs(files):
    additions = []
    correction = ""
    if "metadata/frame_to_mosaic_coverage.csv" in files:
        additions.append("- ~metadata/frame_to_mosaic_coverage.csv~ estimates how much of each "
                         "selected RGB frame lies inside the published canvas.")
        correction = ("\nFrame coverage was recomputed with the final projections. This corrects an\n"
                      "earlier double subtraction of the crop origin in the coverage table.\n"
                      "The TIFF images and the transforms used to render them are unchanged.\n")
    if "metadata/frame_transforms.csv" in files:
        additions.append("- See ~metadata/frame_transforms.csv~ and ~metadata/geometry_README.md~ for "
                         "the transformations between selected frames and mosaic coordinates.")
    if "benchmarks/scripts/map_frame.py" in files:
        additions.append("- ~benchmarks/scripts/map_frame.py~ maps coordinates using the archived transformations.")
    if "benchmarks/scripts/descriptor_figures.py" in files:
        additions.append("- ~benchmarks/scripts/descriptor_figures.py~ provides figure-generation code.")
    if any(p.startswith("metadata/validation/") for p in files):
        additions.append("- ~metadata/validation/~ contains reference outputs for technical validation. "
                         "The imposed shifts test the estimator under known perturbations.")
    if any(p.startswith("benchmarks/mosaicking/") for p in files):
        additions.append("- ~benchmarks/mosaicking/README.md~ describes how to replay rendering from "
                         "the selected frames. Redacting C10 at both stages can change pixel values.")
    info = "\n".join(additions)
    readme = f"""# {TITLE}

Version {VERSION}

Hu Du, Xiao Liu, Lili Du and Hu Cui

Ten sites (C1 to C10) include 140 camera positions, 840 selected frames and
60 registered, uncompressed 8-bit TIFF mosaics. The data support image registration,
image fusion and comparisons of SWIR-to-RGB appearance synthesis at held-out sites.
The five SWIR exposures at each position were acquired sequentially. Moving objects
can be displaced across bands. The images contain uncalibrated 8-bit digital numbers,
with no absolute reflectance or measured end-to-end spectral response. The nominal
passbands in nm are B1 1000–1050, B2 1050–1100, B3 1225–1275, B4 1525–1575 and B5 1625–1675.

## Getting started

Save all seven downloads in one directory. Extract each ZIP into that same
directory, retaining its internal paths. Check that the file
~data/mosaics/C1/scene1.tif~ and the directory ~usability_masks/~ are both
accessible from the release root. The three archives are

- ~{name(MOSAICS)}~ with the six mosaics per site in ~data/mosaics/~.
- ~{name(SOURCES)}~ with 140 RGB and 700 SWIR files in ~data/source_frames/~.
- ~{name(SUPPORT)}~ with masks, metadata, protocols and scripts.

From the release root, use ~sha256sum -c SHA256SUMS.txt~ to verify all extracted
files and the three document files. The checksum list excludes itself and the ZIP
containers. For a Python check, see ~benchmarks/scripts/portable_README.md~.
The commands below install dependencies and run the validation into a separate
directory. Add ~--skip-geometry~ to skip phase correlation.

~~~sh
python -m pip install -r benchmarks/scripts/portable_requirements.txt
python benchmarks/scripts/portable_validate.py --root . --out ../mswir_validation
~~~

## Reading a pair

For each site, ~sceneN.tif~ contains RGB channels and ~sceneN_bandK.tif~ contains
SWIR band K. N is the site number from 1 to 10. K ranges from 1 to 5. Coordinates
start at the upper left, x increases rightwards and y downwards. Shapes below
refer to published mosaics, after all cropping and resampling.

~~~python
from pathlib import Path
import numpy as np
from PIL import Image

root = Path("data/mosaics/C1")
rgb = np.asarray(Image.open(root / "scene1.tif"))
b1 = np.asarray(Image.open(root / "scene1_band1.tif"))
valid = np.asarray(Image.open("usability_masks/C1/joint.png")) == 255
assert rgb.shape[:2] == b1.shape == valid.shape
print(rgb.shape, b1.shape, int(valid.sum()))
~~~

Selected RGB frames are 2048 × 2048 JPEGs. Each 640 × 512 SWIR source PNG
stores the same single-band values in three identical channels. Read one
channel when loading these PNGs. Each SWIR mosaic TIFF is already single-channel.

## Masks and exclusions

~usability_masks/CN/~ contains eight images for each site. All are unsigned 8-bit PNGs.

| Image | 255 | 0 |
| --- | --- | --- |
| RGB.png | All three channels satisfy 0 < DN < 250 | Outside that range in any channel |
| B1.png ... B5.png | The named band satisfies 0 < DN < 250 | Band outside that range |
| redaction.png | Exclude this registered privacy region | No registered exclusion |
| joint.png | All six modality masks are 255 and redaction is 0 | Exclude from shared evaluation |

Use ~joint.png~ for cross-modal comparisons. Per-modality masks alone can include
redacted regions. Each ~support/v3_geometric_privacy_support/CN.png~ has 255 inside
the final cropped canvas wherever ~redaction.png~ is zero. It records the footprint
after the common crop and privacy exclusions. It does not measure local alignment
accuracy or flag scene motion. The ten joint masks contain 88,861,466 usable pixels.

The authors report visual privacy checks of the selected views. C10 has seven
licence-plate boxes in its mosaics, covering 302,985 pixels. Eight vehicle plates
are registered across its selected source frames because the uncropped images
show an additional vehicle. The boxes were filled with border medians. See
~metadata/privacy_redaction_layers.json~ for the distinction between the mosaic
coordinates and the per-frame boxes. Earlier candidate images are outside the release.

## Site-disjoint protocol

Use ~support/current_protocol.json~, ~support/windows.csv~ and ~support/folds.csv~.
The window file has 5,893 rows with window_id, site, x, y, width and height in pixels.
Read a patch as ~image[y:y+height, x:x+width]~. Start a 256-pixel window at zero
on each axis, move by 128 pixels, and append the final start (length minus 256)
if absent. The complete window must avoid registered redactions, and at least
32,768 pixels must be valid in the joint mask. Window counts measure spatially
overlapping samples. They do not represent independent acquisitions.

Each fold has six training sites, two validation sites and two test sites. Join the
two CSV files by site within each fold. Each site is tested once. The reference
benchmark uses validation-based selection and site-equal averaging. Full-scene
test scores use the joint support. Do not count overlapping training windows as
independent tests. ~support/tiepoint_validation_template.csv~ is an empty annotation
form. ~support/archive_rgb_correspondence.json~ records spatial comparisons to an
earlier seven-scene archive. The source images of that archive are outside this release.

## Provenance and reproducibility

- ~metadata/dataset_manifest.csv~ links each TIFF to its dimensions, hash and configuration.
  The field ~config_sha256~ covers the distributed YAML bytes. ~original_config_sha256~
  preserves the previous manifest fingerprint recorded before this correction.
- ~metadata/rawdata_release_manifest.csv~ has one row per selected position with six
  relative paths and six SHA-256 hashes. Selection indices refer to the acquisition
  sequence before privacy edits. ~pre_redaction_selection_verified_bit_exact~ refers to
  the selection check only. C10 RGB frames were redacted and JPEG-encoded again
  (~released_rgb_is_unmodified~ is false). The distributed hashes refer to the
  files after privacy treatment.
- ~metadata/acquisition_provenance.csv~ describes acquisition, pose models and cropping.
  C8 uses an author-confirmed calendar date. The other dates are based on recorded
  file modification times and do not resolve exposure timestamps.
- ~metadata/source_provenance.csv~ uses a two-digit ~{{position}}~ and band names
  ~B1~ through ~B5~ in its path patterns.
- ~metadata/scene_quality_summary.csv~ reports automated diagnostics. Use
  ~metadata/site_summary.csv~ for counts, ~metadata/usability_masks_manifest.json~
  for mask conventions and ~metadata/dynamic_range_usability.csv~ for per-site fractions.
  ~all_six_in_range~ uses strict 0 < DN < 250 before privacy exclusion.
  ~joint_after_privacy~ includes that exclusion.
{info}

~benchmarks/configs/~ preserves processing settings. Input patterns such as
~pco/~ and ~swir/~ describe the original acquisition tree. The selected release
uses ~data/source_frames/CN/PP/rgb.jpg~ and ~B1.png~ through ~B5.png~. Some
original acquisition choices, including burst selection, cannot be repeated from
the distributed subset. Rebuilding the mosaics byte for byte is outside the
scope of the portable validation.

The historical results and code excerpts in ~benchmarks/source_data/~ and earlier
analysis scripts in ~benchmarks/scripts/~ document individual analyses. They may
refer to earlier splits, local paths and external model files. They are optional
for the portable checks. The full model training environment, model weights and
earlier seven-scene archive are not included. Use the release protocol in
~support/~ for new comparisons. The historical ~{BENCH}/protocols.json~
contains the original matching windows and additional random-split controls.

## Changes in version {VERSION}

The image ZIP contents and the 80 usability masks are unchanged from v1.0.0.
The C2 and C5 geometric support rasters now match the published canvas sizes.
This revision clarifies mask polarity, updates the protocol and file fingerprints,
and provides explicit window and fold tables plus portable validation code.
{correction}
## Citation and terms

Cite Hu Du, Xiao Liu, Lili Du and Hu Cui, *{TITLE}*, version {VERSION}, Zenodo.
Use the dataset DOI shown in the repository record for this version.
The dataset uses CC BY 4.0. The authors' accompanying code uses the MIT licence.
See ~LICENSE_DATA_CC_BY_4.0.txt~ and ~LICENSE_CODE_MIT.txt~.
""".replace("~", chr(96))
    return {
        GUIDE: readme.encode(),
        DATA_LICENSE: f"""Creative Commons Attribution 4.0 International (CC BY 4.0)

{TITLE}
Hu Du, Xiao Liu, Lili Du and Hu Cui, version {VERSION}.

The data, including images, masks, metadata and evaluation supports, are made
available under CC BY 4.0. Give appropriate credit, link to the licence and
indicate if changes were made. See the full licence for the applicable terms.
https://creativecommons.org/licenses/by/4.0/
https://creativecommons.org/licenses/by/4.0/legalcode

The authors' code is distributed separately under the terms in LICENSE_CODE_MIT.txt.
""".encode(),
        CODE_LICENSE: b"""MIT License

Copyright (c) 2026 Hu Du, Xiao Liu, Lili Du, Hu Cui

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
    }


def target_files():
    return set(TOP + [CHECKSUMS, name(MOSAICS), name(SOURCES), name(SUPPORT)])


def ensure_output(src, dst):
    require(src != dst and not dst.is_relative_to(src) and not src.is_relative_to(dst),
            "Source and destination must be separate")
    if dst.exists() and any(dst.iterdir()):
        require({p.name for p in dst.iterdir()} == target_files()
                and (dst / GUIDE).read_text(encoding="utf-8").startswith(f"# {TITLE}\n\nVersion {VERSION}\n")
                and all(p.is_file() and not p.is_symlink() for p in dst.iterdir()),
                f"Refusing to touch unrelated folder {dst}")
        # A manual change to an already built distribution must not be silently overwritten.
        check_files(dst, VERSION)


def build(src, dst, extras):
    ensure_output(src, dst)
    check_files(src, LEGACY)
    files, original = parts(src, LEGACY), parse_sums(src)
    metadata(files, original)
    masks_and_protocol(files)
    files["metadata/dynamic_range_usability.csv"] = validate_arrays(files, src / name(MOSAICS, LEGACY))
    for file in TOOLS:
        files[f"benchmarks/scripts/{file}"] = (ROOT / file).read_bytes()
    extras_for_package(extras, files)
    documents = docs(files)
    checks = {k: v for k, v in original.items() if k.startswith("data/")}
    checks.update({k: digest(v) for k, v in {**files, **documents}.items()})
    documents[CHECKSUMS] = "".join(f"{checks[k]}  {k}\n" for k in sorted(checks)).encode()
    dst.mkdir(parents=True, exist_ok=True)
    for module in [MOSAICS, SOURCES]:
        dest, origin = dst / name(module), src / name(module, LEGACY)
        if dest.exists():
            require(hash_file(dest) == hash_file(origin), f"Changed payload {dest}")
        else:
            shutil.copyfile(origin, dest)
    out = dst / name(SUPPORT)
    temp = dst / (out.name + ".new")
    with ZipFile(temp, "x", compression=ZIP_DEFLATED) as archive:
        for path, data in sorted(files.items()):
            item = ZipInfo(path, date_time=(2026, 12, 12, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            archive.writestr(item, data, compress_type=ZIP_DEFLATED, compresslevel=6)
    os.replace(temp, out)
    for k, data in documents.items():
        temp = dst / (k + ".new")
        with temp.open("xb") as stream:
            stream.write(data)
        os.replace(temp, dst / k)


def verify(src, dst, extras):
    require({p.name for p in dst.iterdir()} == target_files(), "Upload folder must contain seven files")
    count, size = check_files(dst, VERSION)
    for module in [MOSAICS, SOURCES]:
        require(hash_file(src / name(module, LEGACY)) == hash_file(dst / name(module)),
                f"Changed image ZIP {module}")
    data = parts(dst, VERSION)
    sums = parse_sums(dst)
    previous = parts(src, LEGACY)
    for path, payload in previous.items():
        if path.startswith("usability_masks/"):
            require(data[path] == payload, f"Changed usability mask {path}")
    original_configs = {row["filename"]: row["config_sha256"]
                        for row in read_csv(previous["metadata/dataset_manifest.csv"])}
    mosaics = read_csv(data["metadata/dataset_manifest.csv"])
    frames = read_csv(data["metadata/rawdata_release_manifest.csv"])
    image_paths = set()
    for row in mosaics:
        path = row["filename"]
        require(sums[path] == row["sha256"] and sums[row["config"]] == row["config_sha256"]
                and row["original_config_sha256"] == original_configs[path], f"Mosaic entry {path}")
        image_paths.add(path)
    for row in frames:
        require(row["released_rgb_is_unmodified"] == str(row["scene"] != "C10")
                and "selection_verified_bit_exact" not in row, "Frame redaction flag")
        for band in ["rgb", *MODES[1:]]:
            path = row[f"published_{band}"]
            require(sums[path] == row[f"{band}_sha256"], f"Frame entry {path}")
            image_paths.add(path)
    require(len(image_paths) == 900 and image_paths == {k for k in sums if k.startswith("data/")},
            "Image manifest coverage")
    if "metadata/frame_transforms.csv" in data:
        transforms = read_csv(data["metadata/frame_transforms.csv"])
        coverage = read_csv(data["metadata/frame_to_mosaic_coverage.csv"])
        require(len(transforms) == 840 and len(coverage) == 140, "Transform and coverage record counts")
        require({r["source_frame"] for r in transforms} == {v for v in image_paths if "source_frames/" in v}
                and {r["mosaic"] for r in transforms} == set(original_configs)
                and {r["source_frame"] for r in coverage} == {r["published_rgb"] for r in frames},
                "Transformation and image paths disagree")
    frame_boxes = check_frame_layout(data, dst / name(SOURCES))
    require(validate_arrays(data, dst / name(MOSAICS)) == data["metadata/dynamic_range_usability.csv"],
            "Dynamic range mismatch")
    recomputed = data.copy()
    masks_and_protocol(recomputed)
    for path, payload in recomputed.items():
        if path.startswith(GEOMETRY) and path.endswith(".png"):
            require(np.array_equal(to_mask(data[path]), to_mask(payload)), f"Footprint {path}")
        else:
            require(data[path] == payload, f"Recomputed support differs for {path}")
    for file in TOOLS:
        path = f"benchmarks/scripts/{file}"
        require(data[path] == (ROOT / file).read_bytes(), f"Source changed {path}")
    more = {}
    extras_for_package(extras, more)
    for path, payload in more.items():
        require(data[path] == payload, f"Extra mismatch {path}")
    print(json.dumps({
        "version": VERSION, "verified_files": count, "unpacked_bytes_excluding_sums": size,
        "upload_bytes": sum(p.stat().st_size for p in dst.iterdir()),
        "mosaics": len(mosaics), "source_frames": 6 * len(frames), "source_box_interiors_checked": frame_boxes,
        "support_zip_files": len(data), "windows": len(read_csv(data["support/windows.csv"])),
        "joint_pixels": sum(int(row["joint_pixels"]) for row in read_csv(data["metadata/site_summary.csv"])),
        "extra_files": len(more), "archive_sha256": {p.name: hash_file(p) for p in sorted(dst.glob("*.zip"))}
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Directory containing the v1.0.0 files")
    parser.add_argument("--output", type=Path, required=True, help="New or previously built v1.0.1 directory")
    parser.add_argument("--extras", type=Path, help="Additional release files under metadata/, support/ or benchmarks/")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if not args.verify_only:
        build(source, output, args.extras)
    verify(source, output, args.extras)
