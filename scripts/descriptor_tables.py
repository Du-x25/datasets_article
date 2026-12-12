"""Regenerate manuscript tables from the archived validation CSVs (Python 3)."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "figures/source_data/descriptor"

def read(f):
    with (D/f).open(encoding="utf-8-sig",newline="") as s:
        return list(csv.DictReader(s))

def number(n, d=0):
    return f"{float(n):,.{d}f}"

def table(key, header, rows, spec, total=None):
    out = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}"+spec+r"@{}}",r"\toprule",
           " & ".join(header)+r" \\",r"\midrule"]
    out += [" & ".join(row)+r" \\" for row in rows]
    if total:
        out += [r"\midrule"," & ".join(total)+r" \\"]
    out += [r"\bottomrule",r"\end{tabular*}"]
    path=ROOT/"generated"/f"dd_{key}_{lang}.tex"
    content="\n".join(out)+"\n"
    if not path.exists() or path.read_text(encoding="utf-8") != content:
        path.write_text(content,encoding="utf-8")

sites=read("portable_site_summary.csv")
audit=read("portable_geometry_summary.csv")
shift=read("portable_shift_summary.csv")
with (ROOT/"figures/source_data/acquisition_provenance.csv").open(encoding="utf-8-sig") as f:
    acq={r["scene"]:r for r in csv.DictReader(f)}
subjects={
"C1":("Glazed offices and trees","玻璃幕墙与行道树"),"C2":("Construction site","建筑工地"),
"C3":("Road and crossing","道路与人行横道"),"C4":("Lane markings","路面标线"),
"C5":("Buildings and bare soil","楼群与裸地"),"C6":("Towers and sky","高层建筑与天空"),
"C7":("Harvested field","收割后农田"),"C8":("Lawn and buildings","草坪与建筑"),
"C9":("Wooded roadside","林地与弯道"),"C10":("Car park","停车场")}
for lang in ("en","zh"):
    def t(a,b):return a if lang=="en" else b
    site,overall=t("Site","地点"),t("All","合计")
    rows=[]
    for r in sites:
        k=r["site"]
        m=acq[k]
        rows.append([k,m["acquisition_date"],t(*subjects[k]),m["source_positions"],
                     r["width"]+r"$\times$"+r["height"],number(r["joint_pixels"]),number(r["windows"])])
    total=[overall,"","",str(sum(int(x["source_positions"]) for x in acq.values())),"",
           number(sum(int(r["joint_pixels"]) for r in sites)),number(sum(int(r["windows"]) for r in sites))]
    table("sites",[site,t("Date","日期"),t("Scene content","场景内容"),t("Views","视野"),
          t("Width $\\times$ height","宽 $\\times$ 高"),t("Valid pixels","有效像素"),t("Windows","窗口")],rows,"lllr rrr",total)
    rows=[]
    for r in sites:
        k=r["site"]
        m=acq[k]
        rows.append([k,m["anchor_position"],m["accepted_pose_edges"],
            number(m["bundle_adjustment_holdout_p95_px"],2) if m["bundle_adjustment_holdout_p95_px"] else "---",
            number(r["logged_rgb_b1_p95_preview_px"],2),number(r["scaled_rgb_b1_p95_output_px"],2),
            number(r["logged_max_intra_swir_p95_output_px"],2),number(r["joint_pct"],2)])
    table("pipe",[site,t("Anchor","锚点"),t("Edges","边数"),t("BA P95","平差 P95"),
         t("Preview","预览"),t("Output","成图"),t("Max. SWIR","SWIR 最大值"),t("Valid (\\%)","有效率 (\\%)")],rows,"lrrrrrrr")
    rows=[]
    for r in sites:
        k=r["site"]
        g=next(x for x in audit if x["site"]==k and x["min_r_grad"]=="0.25" and x["group_or_pair"]=="RGB-SWIR")
        z=next(x for x in shift if x["site"]==k)
        rows.append([k,r["audit_tiles"],g["n_total"],g["n_judgeable"],number(g["median_px"],2),
                     number(g["p95_px"],2),z["n_dual"],z["n_within_1px"]])
    pooled=next(x for x in audit if x["site"]=="ALL" and x["min_r_grad"]=="0.25" and x["group_or_pair"]=="RGB-SWIR")
    dual=next(x for x in shift if x["site"]=="ALL")
    table("siteshift",[site,t("Tiles","图块"),t("Checks","检测"),t("Kept","可判定"),t("Median","中位数"),
          "P95",t("Both","两次可判"),t("Within 1 px","误差 $\\leq$1 px")],rows,"lrrrrrrr",
          [overall,number(sum(int(x["audit_tiles"]) for x in sites)),number(pooled["n_total"]),
           number(pooled["n_judgeable"]),number(pooled["median_px"],2),number(pooled["p95_px"],2),
           number(dual["n_dual"]),number(dual["n_within_1px"])])
    rows=[]
    for r in audit:
        if r["site"]=="ALL" and r["group_or_pair"] in ("RGB-SWIR","SWIR-SWIR"):
            rows.append([r["group_or_pair"].replace("-","--"),r["min_r_grad"],number(r["n_total"]),
                         number(r["n_judgeable"]),number(r["judgeable_pct"],1),number(r["median_px"],2),number(r["p95_px"],2)])
    table("threshold",[t("Pairs","模态对"),r"$r_{\min}$",t("Checks","检测次数"),t("Kept","可判定"),
          t("Kept (\\%)","可判定率 (\\%)"),t("Median (px)","中位数 (px)"),"P95 (px)"],rows,"lrrrrrr")
