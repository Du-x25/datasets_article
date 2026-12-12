"""Check the current Data Descriptor against the bundled validation records."""

from collections import defaultdict
import csv
from itertools import combinations
from pathlib import Path
import re

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'figures' / 'source_data' / 'descriptor'
SITES = [f'C{i}' for i in range(1, 11)]
PAIRS = {'-'.join(pair) for pair in combinations(('RGB', 'B1', 'B2', 'B3', 'B4', 'B5'), 2)}
THRESHOLDS = (0.20, 0.25, 0.30)


def table(name):
    with (DATA / f'portable_{name}.csv').open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def measurements(text):
    """Keep decimal numbers intact while accepting TeX thousands separators."""
    text = re.sub(r'(?<=\d)(?:\{,\}|,|\\,)(?=\d{3}(?!\d))', '', text)
    return set(re.findall(r'(?<!\d)(?:\d+(?:\.\d+)?)(?!\d)', text))


def require_numbers(text, expected, label):
    missing = {str(x) for x in expected} - measurements(text)
    assert not missing, f'{label}: missing or inconsistent values {sorted(missing)}'


def verify_figures(tex, lang, references, dependencies):
    images = {ROOT / 'figures' / 'descriptor' / lang / (name + '.pdf')
              for name in ('sites', 'mapping', 'support', 'geometry', 'folds')}
    assert images <= dependencies, f'{lang}: missing descriptor figures {images - dependencies}'
    figures = re.findall(r'\\begin\{figure\*?\}(.*?)\\end\{figure\*?\}', tex, re.S)
    assert len(figures) == len(images), f'{lang}: expected five figures'
    for figure in figures:
        labels = set(re.findall(r'\\label\{([^}]+)\}', figure))
        assert len(labels) == 1 and labels <= references, f'{lang}: missing or unreferenced figure label {labels}'
        assert r'\caption' in figure and r'\includegraphics' in figure, f'{lang}: incomplete figure {labels}'


def audit_geometry():
    """Re-aggregate all sites and thresholds from saved tile-pair checks."""
    groups = defaultdict(list)
    by_key = {}
    for row in table('geometry_checks'):
        site, pair = row['site'], row['pair']
        key = (site, row['x'], row['y'], pair)
        assert key not in by_key and site in SITES and pair in PAIRS, key
        by_key[key] = row
        family = 'RGB-SWIR' if pair.startswith('RGB-') else 'SWIR-SWIR'
        assert family == row['group'], key
        for area in ('ALL', site):
            for label in ('ALL', family, pair):
                groups[area, label].append(row)
    assert len(by_key) == 6480 and len({k[:3] for k in by_key}) == 432
    summary = {}
    for row in table('geometry_summary'):
        key = row['site'], row['group_or_pair'], float(row['min_r_grad'])
        assert key not in summary and key[2] in THRESHOLDS, key
        summary[key] = row
    assert len(summary) == 11 * 18 * len(THRESHOLDS)
    for (site, name), rows in groups.items():
        distances = np.array([float(r['shift_px']) for r in rows])
        within = np.array([int(r['within_16_px']) for r in rows], dtype=bool)
        correlations = np.array([float(r['r_grad'] or '-inf') for r in rows])
        assert np.array_equal(within, distances <= 16), (site, name, 'shift gate')
        for threshold in THRESHOLDS:
            key = site, name, threshold
            stored = summary[key]
            keep = within & (correlations >= threshold)
            status = f'judgeable_{int(threshold * 100)}'
            assert np.array_equal(keep, [int(r[status]) for r in rows]), (key, status)
            d = distances[keep]
            n, m = len(rows), len(d)
            excluded = int((~within).sum())
            assert [int(stored[k]) for k in ('n_total', 'n_shift_gt16', 'n_below_threshold', 'n_judgeable')] == [
                n, excluded, n-excluded-m, m], key
            assert abs(float(stored['judgeable_pct']) - 100*m/n) <= .000501, key
            values = [np.median(d), np.sqrt(np.mean(d**2)), np.percentile(d, 95),
                      100*np.mean(d <= 2)] if m else [None] * 4
            for field, value in zip(('median_px', 'rmse_px', 'p95_px', 'within_2px_pct'), values):
                if value is None:
                    assert not stored[field], (key, field)
                else:
                    assert abs(float(stored[field]) - value) <= .000501, (key, field)
    return by_key, summary


def audit_known_shift(by_key):
    """Check the injected (+4,-3) displacement in tenths of a pixel."""
    checks = table('shift_checks')
    cross = {key for key in by_key if key[-1].startswith('RGB-')}
    totals = defaultdict(lambda: np.zeros(5, dtype=int))
    errors = defaultdict(list)
    for row in checks:
        key = row['site'], row['x'], row['y'], row['pair']
        assert key in cross, key
        cross.remove(key)
        base = by_key[key]
        for field in ('dx_px', 'dy_px', 'r_grad'):
            assert row['before_' + field] == base[field], (key, field)
        before = int(base['judgeable_25'])
        distance = np.hypot(float(row['after_dx_px']), float(row['after_dy_px']))
        after = int(distance <= 16 and float(row['after_r_grad'] or '-inf') >= .25)
        both = before * after
        assert [int(row[k]) for k in ('before_judgeable', 'after_judgeable', 'dual_pass')] == [before, after, both], key
        hit = 0
        if both:
            dx = round(10*(float(row['after_dx_px']) - float(row['before_dx_px']) + 4))
            dy = round(10*(float(row['after_dy_px']) - float(row['before_dy_px']) - 3))
            hit = int(dx**2 + dy**2 <= 100)
            assert abs(np.hypot(dx, dy)/10 - float(row['error_px'])) < 1e-8, key
            assert hit == int(row['within_1px']), key
        for site in ('ALL', row['site']):
            totals[site] += [1, before, after, both, hit]
            if both:
                errors[site].append(float(row['error_px']))
    assert not cross, 'Missing perturbation checks'
    data = table('shift_summary')
    assert len(data) == 11 and {r['site'] for r in data} == {'ALL', *SITES}
    for row in data:
        fields = ('n_total', 'n_before', 'n_after', 'n_dual', 'n_within_1px')
        counts = totals[row['site']]
        assert [int(row[k]) for k in fields] == counts.tolist(), row
        assert abs(float(row['dual_pct']) - 100*counts[3]/counts[0]) <= .000051, row
        assert abs(float(row['within_1px_pct']) - 100*counts[4]/counts[3]) <= .000051, row
        for field, percentile in (('median_px', 50), ('p95_px', 95)):
            assert abs(np.percentile(errors[row['site']], percentile) - float(row[field])) <= .0000051, row
    assert totals['ALL'].tolist() == [2160, 1076, 1056, 1036, 1006]
    return totals['ALL'].tolist()


def audit_replay(tex, lang):
    """Check the 60 rendering comparisons and the reported exception at C10."""
    with (DATA / 'mosaic_replay.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    keys = [(site, m) for site in SITES for m in ('RGB','B1','B2','B3','B4','B5')]
    assert [(r['site'], r['modality']) for r in rows] == keys
    for r in rows:
        count = int(r['different_values'])
        maximum, mean = int(r['max_abs_DN']), float(r['mean_abs_DN'])
        if r['site'] == 'C10':
            assert count > 0 and 0 < mean <= maximum <= 255
        else:
            assert (count, maximum, mean) == (0, 0, 0)
    means = [float(r['mean_abs_DN']) for r in rows if r['site'] == 'C10']
    stats = [f'{value:.2f}' for value in (means[0], min(means[1:]), max(means[1:]))]
    require_numbers(tex, [len(rows), len(rows)-len(means), *stats], f'{lang}: rendering check')
    return dict(mosaics=len(rows), identical=len(rows)-len(means), c10_mean_abs_dn=stats)


def check_descriptor(tex, supplement, lang, supp_deps):
    sites = table('site_summary')
    assert len(sites) == 10 and {r['site'] for r in sites} == set(SITES)
    totals = [sum(int(r[k]) for r in sites) for k in ('joint_pixels', 'windows', 'audit_tiles')]
    assert totals == [88861466, 5893, 432], totals
    by_key, summary = audit_geometry()
    n, before, after, dual, hits = audit_known_shift(by_key)
    replay = audit_replay(tex, lang)
    small = sum(float(r['shift_px']) <= 2 and int(r['judgeable_25'])
                for r in by_key.values() if r['group'] == 'RGB-SWIR')
    require_numbers(supplement, [small, f'{100*small/n:.1f}'], f'{lang}: two-pixel checks')
    rgb = summary['ALL', 'RGB-SWIR', .25]
    med, p95 = (f'{float(rgb[k]):.2f}' for k in ('median_px', 'p95_px'))
    rate = f'{float(rgb["judgeable_pct"]):.1f}'
    assert (rate, med, p95) == ('49.8', '2.37', '7.97')
    require_numbers(tex, [*totals[:2], n, before, rate, med, p95], f'{lang}: main text')
    bundle = measurements(tex + '\n' + supplement)
    assert set(THRESHOLDS) <= {float(v) for v in bundle}, f'{lang}: missing audit thresholds'
    assert {str(dual), str(hits)} <= bundle, f'{lang}: missing known-shift denominators'

    path = ROOT / 'generated' / f'geom_15pair_{lang}.tex'
    assert path in supp_deps, f'{lang}: supplementary material is missing {path.name}'
    pending = PAIRS | {'RGB-SWIR', 'SWIR-SWIR'}
    for line in path.read_text(encoding='utf-8').splitlines():
        plain = re.sub(r'\\textbf\{([^}]+)\}', r'\1', line).replace('--', '-')
        match = re.match(r'\s*((?:RGB|SWIR|B[1-5])-(?:SWIR|B[1-5]))', plain)
        if not match:
            continue
        label = match[1]
        assert label in pending, f'Duplicate or unknown pair {label}'
        pending.remove(label)
        row = summary['ALL', label, .25]
        fields = ('judgeable_pct', 'median_px', 'rmse_px', 'p95_px', 'within_2px_pct')
        cells = plain.rstrip().removesuffix('\\\\').split('&')[2:]
        assert len(cells) == len(fields), (label, cells)
        for cell, field, precision in zip(cells, fields, [1, 2, 2, 2, 1]):
            assert abs(float(cell) - float(row[field])) <= .5 * 10**(-precision) + .000501, (label, field)
    assert not pending, f'{lang}: missing geometry rows {pending}'
    return dict(mosaic_replay=replay, tile_pairs=len(by_key), rgb_swir_judgeable=before, rgb_swir_total=n,
                known_shift_dual=dual, known_shift_within_1px=hits, thresholds=list(THRESHOLDS))
