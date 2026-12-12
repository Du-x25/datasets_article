"""Portable evidence and compiled-PDF checks for Chinese, English, and Supplementary Information manuscripts."""
from pathlib import Path
import csv
import json
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pypdf import PdfReader
from build_results_20261109 import analyze, ROOT, SRC, MODELS, METRICS, NAMES
from check_latex_log import find_issues
from qa_descriptor import check_descriptor, require_numbers, verify_figures


def check_4to1_overlap(source, lang):
    """Measure window coverage on the mosaic before random training crops."""
    width, stride = 1024, 128
    train_cells = set()
    test_windows = []
    train_count = 0
    path = ROOT / 'figures/source_data/bench_20261124/data_quality_windows.csv'
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['set'] != 'mswir_4to1':
                continue
            match = re.fullmatch(r'(C\d+)_\d+_y(\d+)_x(\d+)\.png', row['image'])
            assert match and match[1] == row['scene'], row['image']
            scene, y, x = match[1], int(match[2]), int(match[3])
            assert x % stride == y % stride == 0, row['image']
            cells = {(scene, cy, cx) for cy in range(y, y + width, stride)
                     for cx in range(x, x + width, stride)}
            if row['split'] == 'train':
                train_cells.update(cells)
                train_count += 1
            else:
                assert row['split'] == 'test', row['split']
                test_windows.append(cells)
    test_count = len(test_windows)
    fully_covered = sum(cells <= train_cells for cells in test_windows)
    counts = (train_count, test_count, fully_covered)
    assert counts == (2842, 710, 701), f'4:1 window overlap changed: {counts}'

    adjacent_pct = 100 * (width - stride) / width
    require_numbers(source, counts, f'{lang}: 4:1 sampling counts')
    percent = re.escape(str(adjacent_pct)) + r'[\s$}{]*\\%'
    assert re.search(r'(?<!\d)' + percent, source), f'{lang}: 4:1 adjacent overlap'
    return {'train': train_count, 'test': test_count, 'fully_covered': fully_covered}


def check_pdf_artifact(pdf: Path, dependencies: set[Path], min_pages: int = 1) -> tuple[int, int]:
    assert pdf.is_file() and pdf.stat().st_mtime >= max(p.stat().st_mtime for p in dependencies), f'stale or missing PDF: {pdf}'
    log = (pdf.parent / f'{pdf.stem}.log').read_text(encoding='utf-8', errors='replace')
    issues = find_issues(log)
    assert not issues, f'{pdf.name} log issues: {issues}'
    reader = PdfReader(pdf)
    texts = [page.extract_text() for page in reader.pages]
    assert all('??' not in t and '\ufffd' not in t for t in texts), f'{pdf.name} has unresolved ?? or replacement glyph'
    assert all(t.strip() for t in texts), f'{pdf.name} has blank page'
    assert len(reader.pages) >= min_pages, f'{pdf.name} page count too low: {len(reader.pages)}'

    poppler = shutil.which('pdftotext')
    assert poppler, 'pdftotext is required for page-boundary verification'
    xml = subprocess.run([poppler, '-bbox', str(pdf), '-'], capture_output=True, check=True).stdout
    tree = ET.fromstring(xml)
    words = 0
    for page in tree.findall('.//{*}page'):
        width, height = float(page.attrib['width']), float(page.attrib['height'])
        for word in page.findall('.//{*}word'):
            a = word.attrib
            assert -1 <= float(a['xMin']) <= float(a['xMax']) <= width + 1
            assert -1 <= float(a['yMin']) <= float(a['yMax']) <= height + 1
            words += 1
    return len(reader.pages), words


def check_scientific_data_limits(source: str, macros: dict[str, str], lang='en') -> dict:
    title_match = re.search(r'\\title\{\\textbf\{(.*?)\}\}', source, re.S)
    assert title_match, f'{lang}: missing title'
    title_text = re.sub(r'\s+', ' ', title_match.group(1).replace(r'\\', ' ')).strip()
    # The Chinese manuscript has a full-width colon between the dataset name
    # and its subtitle. Keep the submission title check for the English paper.
    forbidden = r'[:：()（）]' if lang == 'en' else r'[:()（）]'
    assert not re.search(forbidden, title_text), f'{lang}: forbidden title punctuation: {title_text}'
    assert len(title_text) <= 110, f'{lang}: title exceeds 110-char Scientific Data guideline ({len(title_text)} chars): {title_text}'

    abs_raw = source.split(r'\begin{abstract}', 1)[1].split(r'\end{abstract}', 1)[0]
    assert abs_raw.strip() and r'\cite' not in abs_raw, f'{lang}: empty abstract or citations in abstract'
    if lang == 'zh':
        return {'title_chars': len(title_text)}
    abs_expanded = abs_raw
    for k, v in sorted(macros.items(), key=lambda kv: -len(kv[0])):
        abs_expanded = abs_expanded.replace('\\' + k + '{}', v).replace('\\' + k, v)
    abs_clean = re.sub(r'\\,|\\times|\\pm|\\dE', ' ', abs_expanded)
    abs_clean = re.sub(r'\\textbf\{([^}]*)\}', r'\1', abs_clean)
    abs_clean = re.sub(r'[\$\{\}\\]', '', abs_clean)
    word_count = len(re.findall(r'\S+', abs_clean))
    assert word_count <= 170, f'en: abstract exceeds 170-word Scientific Data recommendation ({word_count} words)'
    return {'title_chars': len(title_text), 'abstract_words': word_count}


def check_archived_evidence(lang):
    """Recompute historical results without requiring them in the Data Descriptor."""
    import build_bench_20261124 as bench
    d = analyze()
    assert json.loads(json.dumps(d['stats'])) == json.loads((SRC / 'summary.json').read_text(encoding='utf-8'))
    # Rebuild table contents in memory. Unused legacy plot timestamps are irrelevant.
    records = json.loads(bench.SRC.read_text(encoding='utf-8'))
    tables = bench.tables(records) if lang == 'zh' else bench.tables_en(records)
    for name, expected in tables.items():
        assert (bench.GEN / name).read_text(encoding='utf-8') == expected, f'stale historical table: {name}'
    saved = (ROOT / f'generated/results_20261109_macros_{lang}.tex').read_text(encoding='utf-8')
    macros = dict(re.findall(r'\\newcommand\{\\([^}]+)\}\{([^}]+)\}', saved))
    for m, prefix in [('drunet', 'Drunet'), ('pix2pix', 'Pix'), ('tfd', 'Tfd')]:
        for group in ['single', 'triple']:
            assert macros[prefix + group.title()] == f"{d['selected_mean'].loc[(m, group), 'psnr']:.3f}"
        assert macros[prefix + 'Gain'] == f"{d['gains'][m].mean():.3f}"

    sel_names = [('single', '验证选单波段' if lang == 'zh' else 'Val.-selected single band'),
                 ('triple', '验证选三波段' if lang == 'zh' else 'Val.-selected 3-band')]
    benchmark = (ROOT / f'generated/selected_benchmark_20261109_{lang}.tex').read_text(encoding='utf-8')
    rows = [r for r in benchmark.splitlines() if r.startswith(tuple(NAMES.values()))]
    assert len(rows) == 6
    for line, (model, group) in zip(rows, [(m, g) for m in MODELS for g in ['single', 'triple']]):
        cells = [x.strip() for x in line.removesuffix('\\\\').split('&')]
        assert cells[1] == dict(sel_names)[group]
        assert cells[2:] == [f"{d['selected_mean'].loc[(model, group), metric]:.3f}" for metric in METRICS]

    fixed = (ROOT / f'generated/all_inputs_20261109_{lang}.tex').read_text(encoding='utf-8')
    rows = [r for r in fixed.splitlines() if r.startswith(tuple(NAMES.values()))]
    assert len(rows) == 45
    inv = {v: k for k, v in NAMES.items()}
    for line in rows:
        cells = [x.strip() for x in line.removesuffix('\\\\').split('&')]
        assert cells[2:] == [f"{d['recomputed'].loc[(inv[cells[0]], cells[1]), metric]:.3f}" for metric in METRICS]

    import pandas as pd
    metrics = ['psnr', 'deltaE00']
    runs = pd.read_csv(SRC.parent / 'trackc_drunet_finetune.csv')
    assert len(runs) == 30 and runs.groupby('method').site.nunique().eq(10).all()
    averages = pd.concat([d['cal_mean'], runs.groupby('method')[metrics].mean()])
    order = ['cross_rgb', 'drunet_zeroshot', 'target_rgb', 'target_rgb_quad',
             'drunet_scratch10', 'drunet_ft10']
    track_c = (ROOT / f'generated/trackc_drunet_{lang}.tex').read_text(encoding='utf-8')
    saved_pairs = re.findall(r'&\s*([\d.]+)\s*&\s*([\d.]+)\s*\\\\', track_c)
    assert saved_pairs == [tuple(f'{averages.loc[m, k]:.3f}' for k in metrics) for m in order], 'archived Track C'

    manifest = json.loads((SRC / 'figure_selection_manifest.json').read_text())
    for site in manifest['fixed_main_sites']:
        plate = pd.read_csv(SRC / f'plates/planned_F2_validation_selected_drunet_{site}_source.csv')
        roi = next(r for r in manifest['rois'] if r['site'] == site)
        for key in ['x', 'y', 'width', 'height', 'display_min', 'display_max']:
            assert (plate[key] == roi[key]).all()
        for group in ['single', 'triple']:
            r = d['selected'][(d['selected'].site == site) & (d['selected'].model == 'drunet') & (d['selected'].group == group)].iloc[0]
            assert r.task_id in set(plate.task_id.dropna())

    return len(d['inventory'])


def read_doc(doc_path):
    dependencies = set()

    def read_tex(path):
        dependencies.add(path)
        text = path.read_text(encoding='utf-8')
        text = re.sub(r'(?<!\\)%[^\n]*', '', text)
        for name in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}', text):
            image = ROOT / name if (ROOT / name).is_file() else ROOT / 'figures' / name
            assert image.is_file() and image.stat().st_size, f'missing or empty image {name}'
            dependencies.add(image)
        return re.sub(r'\\input\{([^}]+)\}',
                      lambda m: read_tex(ROOT / (m[1] if Path(m[1]).suffix else m[1] + '.tex')), text)

    expanded = read_tex(doc_path)
    if r'\bibliography{' in expanded:
        dependencies.add(ROOT / 'refs.bib')
    return expanded, dependencies


def check_references(tex, name):
    labels = re.findall(r'\\label\{([^}]+)\}', tex)
    refs = set(re.findall(r'\\(?:ref|eqref|autoref|pageref)\{([^}]+)\}', tex))
    assert len(labels) == len(set(labels)), f'{name}: duplicate labels'
    assert refs <= set(labels), f'{name}: undefined refs: {refs - set(labels)}'
    groups = re.findall(r'\\cite\w*\*?(?:\[[^]]*\]){0,2}\{([^}]+)\}', tex)
    cited = {key.strip() for group in groups for key in group.split(',')}
    return labels, refs, cited


def validate(lang='zh'):
    tex, dependencies = read_doc(ROOT / f'main_{lang}.tex')
    labels, refs, cited = check_references(tex, lang)
    verify_figures(tex, lang, refs, dependencies)
    keys = set(re.findall(r'@\w+\s*\{([^,]+),', (ROOT / 'refs.bib').read_text(encoding='utf-8')))
    assert cited <= keys, f'{lang}: missing bib keys: {cited - keys}'
    assert 'du2026mswirrgb_data' in cited, f'{lang}: missing data citation'
    macros = dict(re.findall(r'\\newcommand\{\\([^}]+)\}\{([^}]+)\}', tex))
    limits = check_scientific_data_limits(tex, macros, lang)
    sd_limits = limits if lang == 'en' else None
    body = tex.split(r'\end{abstract}', 1)[1]
    body = re.sub(r'\\([A-Za-z]+)(?:\{\})?', lambda m: macros.get(m[1], m[0]), body)
    overlap = check_4to1_overlap(body, lang)

    supp_file = ROOT / f'supplementary_{lang}.tex'
    supp_tex, supp_deps = read_doc(supp_file)
    s_labels, _, s_cited = check_references(supp_tex, supp_file.stem)
    assert not s_cited and r'\bibliography{' not in supp_tex, f'{supp_file.stem}: move references to the main paper'
    descriptor = check_descriptor(body, supp_tex, lang, supp_deps)
    verified_runs = check_archived_evidence(lang)

    s_pages, s_words = check_pdf_artifact(ROOT / f'build/{lang}/supplementary_{lang}.pdf', supp_deps)
    supp_info = {'pages': s_pages, 'labels': len(s_labels), 'checked_text_boxes': s_words}
    pages, words = check_pdf_artifact(ROOT / f'build/{lang}/main_{lang}.pdf', dependencies)

    result = {
        'status': 'passed',
        'language': lang,
        'pages': pages,
        'labels': len(labels),
        'citations': len(cited),
        'checked_text_boxes': words,
        'undefined_references': 0,
        'oversized_floats': 0,
        'overfull_boxes': 0,
        'completed_runs_verified': verified_runs,
        'descriptor_evidence': descriptor,
        'window_overlap_4to1': overlap,
        'scope': 'Saved-record, source, table and PDF layout checks; no new inference.',
    }
    if sd_limits:
        result['scientific_data_limits'] = sd_limits
    if supp_info:
        result['supplementary_information'] = supp_info
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == '__main__':
    validate('zh')
