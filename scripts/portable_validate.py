"""Validate a downloaded M-SWIR-RGB release and reproduce the 15-pair audit.

Run with --root pointing to the directory containing data/, metadata/, support/,
benchmarks/ and usability_masks/. All outputs go into the separate --out directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path

# Small DFTs do not benefit from large BLAS thread pools.
if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(name, "1")

import numpy as np
from PIL import Image
import yaml

SITES = tuple(f"C{i}" for i in range(1, 11))
BANDS = tuple(f"B{i}" for i in range(1, 6))
MODALITIES = ("RGB", *BANDS)
PAIRS = tuple(itertools.combinations(MODALITIES, 2))
THRESHOLDS = (0.20, 0.25, 0.30)
PATCH = 256
MAX_SHIFT = 16
UPSAMPLE = 10
MIN_MASK_FRAC = 0.95


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_mask(path, shape=None):
    with Image.open(path) as im:
        require(im.format == "PNG" and im.mode == "L", f"Expected uint8 PNG at {path}")
        a = np.asarray(im)
    require(shape is None or shape == a.shape, f"Incorrect mask shape at {path}")
    require(not np.any((a != 0) & (a != 255)), f"Non-binary pixels at {path}")
    return a == 255


def gradient(a):
    from scipy import ndimage
    gx = ndimage.sobel(a, axis=1, mode="reflect")
    gy = ndimage.sobel(a, axis=0, mode="reflect")
    return np.hypot(gx, gy).astype(np.float32)


def shifted_ncc(a, b, dy, dx):
    from scipy import ndimage
    shifted = ndimage.shift(b, (dy, dx), order=1, mode="nearest")
    inner = np.s_[MAX_SHIFT:-MAX_SHIFT, MAX_SHIFT:-MAX_SHIFT]
    ac = a[inner] - a[inner].mean()
    bc = shifted[inner] - shifted[inner].mean()
    denom = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    return float(np.sum(ac * bc) / denom) if denom >= 1e-8 else 0.0


def shift_check(site, x, y, band, raw, reference, reference_hann, hann, baseline):
    """Perturb one SWIR tile by (+4,-3), using reflected edges with no wrapping."""
    from scipy import ndimage
    from skimage.registration import phase_cross_correlation
    shifted = ndimage.shift(raw, shift=(-3, 4), order=0, mode="reflect", prefilter=False)
    g = gradient(shifted.astype(np.float32))
    delta, _, _ = phase_cross_correlation(reference_hann, (g - g.mean()) * hann,
                                         upsample_factor=UPSAMPLE, normalization="phase")
    dy, dx = map(float, delta)
    corr = shifted_ncc(reference, g, dy, dx) if np.hypot(dy, dx) <= MAX_SHIFT else None
    before = baseline["judgeable_25"]
    after = int(corr is not None and corr >= 0.25)
    # Both estimated corrections lie on a tenth-pixel grid. Keep exact integer
    # grid units for the inclusive <=1 test, including 0.6 by 0.8 pixel errors.
    ex = round((dx - baseline["dx_px"] + 4) * UPSAMPLE)
    ey = round((dy - baseline["dy_px"] - 3) * UPSAMPLE)
    both = bool(before and after)
    return dict(site=site, x=x, y=y, pair=f"RGB-{band}", before_dx_px=baseline["dx_px"],
                before_dy_px=baseline["dy_px"], before_r_grad=baseline["r_grad"],
                after_dx_px=round(dx, 3), after_dy_px=round(dy, 3), after_r_grad=corr,
                before_judgeable=before, after_judgeable=after, dual_pass=int(both),
                error_px=float(np.hypot(ex, ey) / UPSAMPLE) if both else None,
                within_1px=int(ex**2 + ey**2 <= UPSAMPLE**2) if both else None)


def summarize_shifts(rows):
    results = []
    for site in ("ALL", *SITES):
        group = [r for r in rows if site == "ALL" or r["site"] == site]
        dual = [r for r in group if r["dual_pass"]]
        n, k = len(group), len(dual)
        d = [r["error_px"] for r in dual]
        hits = sum(r["within_1px"] for r in dual)
        results.append(dict(site=site, n_total=n, n_before=sum(r["before_judgeable"] for r in group),
                            n_after=sum(r["after_judgeable"] for r in group), n_dual=k,
                            dual_pct=round(100*k/n, 4), n_within_1px=hits,
                            within_1px_pct=round(100*hits/k, 4) if k else None,
                            median_px=round(float(np.median(d)), 5) if k else None,
                            p95_px=round(float(np.percentile(d, 95)), 5) if k else None))
    return results


def audit_site(site, images, joint, shifts):
    """Estimate shifts on disjoint full tiles. Use the same grid and precision as the paper."""
    from skimage.registration import phase_cross_correlation
    h, w = joint.shape
    tiles = [(x, y) for y in range(0, h - PATCH + 1, PATCH)
             for x in range(0, w - PATCH + 1, PATCH)
             if joint[y:y + PATCH, x:x + PATCH].mean() >= MIN_MASK_FRAC]
    require(tiles, f"No eligible tiles at {site}")
    rgb = images["RGB"].astype(np.float32)
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    del rgb
    grads = {"RGB": gradient(gray)}
    del gray
    for key in BANDS:
        grads[key] = gradient(images[key].astype(np.float32))
    tex = np.asarray([0.5 * (grads["RGB"][y:y + PATCH, x:x + PATCH].std() +
                             grads["B1"][y:y + PATCH, x:x + PATCH].std())
                      for x, y in tiles], dtype=np.float32)
    middle = np.median(tex)
    taper = np.hanning(PATCH).astype(np.float32)
    hann = np.outer(taper, taper)
    rows = []
    for (x, y), energy in zip(tiles, tex):
        block = {k: g[y:y + PATCH, x:x + PATCH] for k, g in grads.items()}
        weighted = {k: (g - g.mean()) * hann for k, g in block.items()}
        for a, b in PAIRS:
            shift, _, _ = phase_cross_correlation(
                weighted[a], weighted[b], upsample_factor=UPSAMPLE, normalization="phase")
            dy, dx = map(float, shift)
            distance = float(np.hypot(dy, dx))
            within = distance <= MAX_SHIFT
            corr = shifted_ncc(block[a], block[b], dy, dx) if within else None
            rows.append(dict(site=site, x=x, y=y, pair=f"{a}-{b}",
                             group="RGB-SWIR" if a == "RGB" else "SWIR-SWIR",
                             texture="high" if energy >= middle else "low",
                             dy_px=round(dy, 3), dx_px=round(dx, 3),
                             shift_px=round(distance, 3), within_16_px=int(within),
                             r_grad=corr,
                             **{f"judgeable_{int(t*100):02d}": int(within and corr >= t)
                                for t in THRESHOLDS}))
            if a == "RGB":
                shifts.append(shift_check(site, x, y, b, images[b][y:y + PATCH, x:x + PATCH],
                                          block[a], weighted[a], hann, rows[-1]))
    return rows


def summarize_geometry(rows):
    """Report every denominator alongside conditional quantiles. ALL pools tile-pair checks."""
    by_group = {}
    for r in rows:
        for site in ("ALL", r["site"]):
            for label in ("ALL", r["group"], r["pair"]):
                by_group.setdefault((site, label), []).append(r)
    result = []
    for (site, label), group in by_group.items():
        n = len(group)
        outside = sum(1 - r["within_16_px"] for r in group)
        for t in THRESHOLDS:
            d = np.array([r["shift_px"] for r in group if r[f"judgeable_{int(t*100):02d}"]])
            k = len(d)
            result.append(dict(
                site=site, group_or_pair=label, min_r_grad=f"{t:.2f}",
                n_total=n, n_shift_gt16=outside, n_below_threshold=n-outside-k, n_judgeable=k,
                judgeable_pct=round(100*k/n, 3),
                median_px=round(float(np.median(d)), 3) if k else None,
                rmse_px=round(float(np.sqrt((d**2).mean())), 3) if k else None,
                p95_px=round(float(np.percentile(d, 95)), 3) if k else None,
                within_2px_pct=round(100*float(np.mean(d <= 2)), 3) if k else None))
    return result



def read_protocol(root):
    protocol = load_json(root / "support/current_protocol.json")
    settings = protocol["training_window"]
    expected = dict(size=256, stride=128, append_last_start=True,
                    geometry_privacy_all_pixels_valid=True, dynamic_range_minimum_fraction=0.5)
    require(all(settings[k] == v for k, v in expected.items()), "Unsupported window rules")
    roles = {"train": 6, "validation": 2, "test": 2}
    folds = []
    for item in protocol["folds"]:
        which = int(item["fold"])
        sites = {}
        for role, n in roles.items():
            require(len(item[role]) == n, f"Invalid {role} size in fold {which}")
            sites.update(dict.fromkeys(item[role], role))
        require(set(sites) == set(SITES), f"Missing or overlapping sites in fold {which}")
        folds.extend(dict(fold=which, site=site, role=sites[site]) for site in SITES)
    require(len(folds) == 50 and {f["fold"] for f in folds} == set(range(1, 6)),
            "Expected exactly five distinct folds")
    for site in SITES:
        require(sorted(f["role"] for f in folds if f["site"] == site) ==
                ["test", "train", "train", "train", "validation"], f"Unbalanced folds at {site}")
    return protocol, folds


def select_windows(site, geometry, joint, settings):
    size, stride = settings["size"], settings["stride"]
    minimum = settings["dynamic_range_minimum_fraction"] * size * size

    def starts(n):
        # Include the final legal origin even when the stride does not land on it.
        return sorted({*range(0, n - size + 1, stride), n - size})

    rows = []
    for y in starts(joint.shape[0]):
        for x in starts(joint.shape[1]):
            box = np.s_[y:y + size, x:x + size]
            n = int(np.count_nonzero(joint[box]))
            if n >= minimum and geometry[box].all():
                rows.append(dict(window_id=f"{site}_w{len(rows):06d}", site=site,
                                 x=x, y=y, width=size, height=size, joint_pixels=n))
    return rows


def compare_protocol(root, windows, folds):
    """Compare all fields by ID, accepting different row order but no duplicates."""
    checked = []

    def compare(rows, ref, columns, path):
        def tuples(items):
            return sorted(tuple(str(r[k]) for k in columns) for r in items)
        require(tuples(rows) == tuples(ref), f"Protocol mismatch in {path}")
        if path not in checked:
            checked.append(path)

    wk = ("window_id", "site", "x", "y", "width", "height")
    fk = ("fold", "site", "role")
    for table, keys, rows in (("windows", wk, windows), ("folds", fk, folds)):
        path = f"support/{table}.csv"
        if (root / path).exists():
            compare(rows, load_csv(root / path), keys, path)
    path = "benchmarks/source_data/results_20261109/protocols.json"
    if (root / path).exists():
        ref = load_json(root / path)
        ref_windows = [dict(zip(wk, (w["id"], w["site"], *w["box"]))) for w in ref["windows"]]
        ref_folds = [dict(fold=i, site=f"C{n}", role=role)
                     for i, groups in enumerate(ref["folds"], 1)
                     for role, sites in zip(("train", "validation", "test"), groups) for n in sites]
        compare(windows, ref_windows, wk, path)
        compare(folds, ref_folds, fk, path)
    require(path in checked or len(checked) == 2, "Missing complete reference folds and windows")
    return checked


def site_masks(root, site, shape, protocol, geom_manifest):
    """Rebuild privacy from half-open mosaic rectangles on the final common crop."""
    cfg = root / "benchmarks/configs" / f"{site.lower()}.yaml"
    boxes = yaml.safe_load(cfg.read_text(encoding="utf-8-sig")).get("privacy", {}).get("boxes_xyxy", [])
    redacted = np.zeros(shape, dtype=bool)
    for item in boxes:
        left, top, right, bottom = item["box"]
        require(0 <= left < right <= shape[1] and 0 <= top < bottom <= shape[0],
                f"Privacy box outside image at {site}")
        redacted[top:bottom, left:right] = True
    masks = root / "usability_masks" / site
    require(np.array_equal(redacted, load_mask(masks / "redaction.png", shape)),
            f"Redaction layer differs from mosaic boxes at {site}")
    geometry = ~redacted
    path = root / "support/v3_geometric_privacy_support" / f"{site}.png"
    stored = load_mask(path)
    ref = geom_manifest[site]
    require(sha256(path) == ref["sha256"] and stored.sum() == int(ref["pixels"]),
            f"Geometry mask digest or count mismatch at {site}")
    # Only the first draft package contains old C2 and C5 rasters. Never resize them.
    old_shapes = {"C2": (3037, 5095), "C5": (1598, 7189)}
    legacy = (protocol.get("revision") == "draft-v2-20261002" and
              stored.shape == old_shapes.get(site) and stored.shape != shape)
    if legacy:
        print(f"WARNING: {site} legacy support dimensions {stored.shape}. "
              "Using the released common crop minus verified redactions.", flush=True)
    else:
        require(np.array_equal(geometry, stored), f"Geometry/privacy support mismatch at {site}")
    return geometry, len(boxes), legacy


def inspect_site(root, site, manifest, protocol, provenance, quality, geom_manifest, checks, shifts):
    p, q = provenance[site], quality[site]
    shape = int(p["canvas_height"]), int(p["canvas_width"])
    require(shape == (int(q["height"]), int(q["width"])) and
            p["crop_all_pixels_common_valid"].lower() == "true",
            f"Unexpected final common crop at {site}")
    geometry, boxes, legacy = site_masks(root, site, shape, protocol, geom_manifest)
    joint = geometry.copy()
    masks = root / "usability_masks" / site
    images = {}
    for m in MODALITIES:
        row = manifest[site, m]
        suffix = "" if m == "RGB" else "_band" + m[1:]
        path = root / "data/mosaics" / site / f"scene{site[1:]}{suffix}.tif"
        require(row["filename"] == path.relative_to(root).as_posix() and
                sha256(path) == row["sha256"], f"TIFF path or digest mismatch at {site} {m}")
        require((int(row["height"]), int(row["width"])) == shape and int(row["bits"]) == 8,
                f"Unexpected image metadata at {site} {m}")
        with Image.open(path) as im:
            mode = "RGB" if m == "RGB" else "L"
            require(im.format == "TIFF" and im.mode == mode == row["mode"] and
                    im.size == shape[::-1], f"Unexpected TIFF dimensions or mode at {site} {m}")
            a = images[m] = np.asarray(im)
        valid = (a > 0) & (a < 250)
        if m == "RGB":
            valid = valid.all(axis=2)
        require(np.array_equal(valid, load_mask(masks / f"{m}.png", shape)),
                f"DN mask mismatch at {site} {m}")
        joint &= valid
    require(np.array_equal(joint, load_mask(masks / "joint.png", shape)),
            f"Joint DN/privacy mask mismatch at {site}")
    windows = select_windows(site, geometry, joint, protocol["training_window"])
    pixel_count = int(joint.sum())
    preview = float(q["rgb_b1_holdout_p95_preview_px"])
    row = dict(site=site, width=shape[1], height=shape[0], canvas_pixels=joint.size,
               privacy_boxes=boxes, redaction_pixels=int((~geometry).sum()),
               geometry_pixels=int(geometry.sum()), legacy_geometry_rebuilt=int(legacy),
               joint_pixels=pixel_count, joint_pct=round(100*pixel_count/joint.size, 5),
               windows=len(windows), anchor_output_scale=float(p["output_scale"]),
               logged_rgb_b1_p95_preview_px=preview, scaled_rgb_b1_p95_output_px=preview*max(shape)/1200,
               logged_max_intra_swir_p95_output_px=float(q["maximum_intra_swir_output_p95_px"]),
               logged_common_fraction_before_crop=float(p["common_coverage_fraction_uncropped"]))
    if checks is not None:
        records = audit_site(site, images, joint, shifts)
        checks.extend(records)
        row["audit_tiles"] = len(records) // len(PAIRS)
    sample = None
    if site == "C1":
        first = windows[0]
        x, y = first["x"], first["y"]
        roi = np.s_[y:y + PATCH, x:x + PATCH]
        sample = dict(window_id=first["window_id"], xy=np.array([x, y]),
                      rgb=images["RGB"][roi].copy(),
                      swir=np.stack([images[k][roi] for k in BANDS], axis=-1),
                      joint=joint[roi].copy())
    return row, windows, sample


def validate(root, out, skip_geometry=False):
    require(root.is_dir(), f"Cannot find input directory {root}")
    require(not out.is_relative_to(root), "Choose an output directory outside the extracted release")
    metadata = root / "metadata"
    protocol, folds = read_protocol(root)
    manifest_rows = load_csv(metadata / "dataset_manifest.csv")
    manifest = {(r["scene"], r["modality"]): r for r in manifest_rows}
    require(len(manifest_rows) == 60 and set(manifest) == set(itertools.product(SITES, MODALITIES)),
            "Expected exactly one TIFF record per site and modality")
    provenance = {r["scene"]: r for r in load_csv(metadata / "acquisition_provenance.csv")}
    quality = {r["scene"]: r for r in load_csv(metadata / "scene_quality_summary.csv")}
    support = load_json(root / "support/v3_geometric_privacy_support/manifest.json")
    geom_manifest = {r["site"]: r for r in support["sites"]}
    sites, windows = [], []
    shifts = []
    checks = None if skip_geometry else []
    for site in SITES:
        row, site_windows, sample = inspect_site(
            root, site, manifest, protocol, provenance, quality, geom_manifest, checks, shifts)
        if site == "C1":
            example = sample
        sites.append(row)
        windows.extend(site_windows)
        print(f"{site}: {row['joint_pixels']:,} common pixels, {len(site_windows)} windows", flush=True)
    compared = compare_protocol(root, windows, folds)
    total = sum(r["joint_pixels"] for r in sites)
    require(total == 88_861_466 and len(windows) == 5893, "Unexpected support or window totals")
    output = dict(tiffs=len(manifest), joint_pixels=total, windows=len(windows), folds=5,
                  redaction_pixels=sum(r["redaction_pixels"] for r in sites),
                  rebuilt_legacy_masks=[s["site"] for s in sites if s["legacy_geometry_rebuilt"]],
                  checked_protocol_files=compared, example=windows[0], phase_correlation=None)
    for key in ("joint_pct", "logged_rgb_b1_p95_preview_px", "scaled_rgb_b1_p95_output_px",
                "logged_max_intra_swir_p95_output_px", "logged_common_fraction_before_crop"):
        values = [row[key] for row in sites]
        output[key + "_range"] = [min(values), max(values)]
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "portable_site_summary.csv", sites)
    write_csv(out / "portable_windows.csv", windows)
    write_csv(out / "portable_folds.csv", folds)
    np.savez_compressed(out / "portable_c1_window.npz", **example)
    if checks is not None:
        require(len(checks) == 6480, "Unexpected number of tile-pair checks")
        summary = summarize_geometry(checks)
        write_csv(out / "portable_geometry_checks.csv", checks)
        write_csv(out / "portable_geometry_summary.csv", summary)
        output["phase_correlation"] = dict(
            tiles=len(checks)//len(PAIRS), pairs=len(PAIRS), checks=len(checks), tile_size=PATCH,
            stride=PATCH, min_joint_fraction=MIN_MASK_FRAC, max_shift_px=MAX_SHIFT,
            upsample_factor=UPSAMPLE, thresholds=THRESHOLDS,
            pooled=[r for r in summary if r["site"] == "ALL" and
                    r["group_or_pair"] in ("ALL", "RGB-SWIR", "SWIR-SWIR")])
        require(len(shifts) == 2160, "Unexpected number of RGB-SWIR perturbation checks")
        shift_summary = summarize_shifts(shifts)
        write_csv(out / "portable_shift_checks.csv", shifts)
        write_csv(out / "portable_shift_summary.csv", shift_summary)
        output["known_shift"] = dict(swir_dx_px=4, swir_dy_px=-3, padding="scipy reflect",
                                     min_r_grad=0.25, pooled=shift_summary[0])
    (out / "portable_summary.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Validated {total:,} joint pixels and {len(windows):,} windows. Outputs: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Extracted release root")
    parser.add_argument("--out", type=Path, required=True, help="Separate results directory")
    parser.add_argument("--skip-geometry", action="store_true",
                        help="Omit the 15-pair phase audit. Mask and window checks still run.")
    args = parser.parse_args()
    validate(args.root.resolve(), args.out.resolve(), args.skip_geometry)
