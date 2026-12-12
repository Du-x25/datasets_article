"""Generate the five descriptor figures from the extracted v1.0.1 directory.

Run with Python, numpy, Pillow and matplotlib. Use --lang en for English only.
The optional --audit path points to the directory of portable_geometry_summary.csv.
PDF panels embed original data by deterministic display resampling. No learned
image reconstruction, retouching or synthetic imagery is involved.
"""
from pathlib import Path
import csv
import argparse
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap

INK = "#172F44"
BLUE = "#17699C"
GOLD = "#B65419"
TEAL = "#00786F"
MIST = "#E6EEF2"
SITES = [f"C{i}" for i in range(1,11)]
BANDS = ["RGB","B1","B2","B3","B4","B5"]


def readcsv(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def panel(f, left, top, w, h):
    return f.add_axes([left/174,1-(top+h)/f.h,w/174,h/f.h])


def page(mm):
    f = plt.figure(figsize=(174/25.4,mm/25.4))
    f.h = mm
    return f


def label(f,x,y,s,sz=8,weight="normal",ha="left",color=INK):
    f.text(x/174,1-y/f.h,s,ha=ha,va="center",fontsize=sz,fontweight=weight,color=color)


def title(f,x,y,letter,string):
    label(f,x,y,letter,10,"bold")
    label(f,x+5,y,string,8,"bold")


def show(ax,a,lim=(0,255),binary=False):
    ax.imshow(a,cmap=ListedColormap(["#122536","#EDF6F6"]) if binary else "gray",
              vmin=lim[0],vmax=lim[1],interpolation="nearest" if binary else "antialiased")
    ax.set_axis_off()


def get(root,i,key,box=None):
    if key in ("joint","redaction"):
        p=root/f"usability_masks/C{i}/{key}.png"
    elif key=="frame":
        p=root/"data/source_frames/C5/05/B1.png"
    else:
        suffix="" if key=="RGB" else "_band"+key[1:]
        p=root/f"data/mosaics/C{i}/scene{i}{suffix}.tif"
    with Image.open(p) as im:
        if box:
            im=im.crop(box)
        if key=="frame":
            im=im.convert("L")
        return np.array(im)


def limits(a):
    lo,hi=np.percentile(a,[1,99])
    return float(lo),max(float(lo+1),float(hi))


def finish(fig,stem,out,lang):
    dest=out/lang
    dest.mkdir(exist_ok=True,parents=True)
    fig.savefig(dest/(stem+".pdf"),dpi=360,metadata={"CreationDate":None})
    fig.savefig(dest/(stem+".png"),dpi=170)
    plt.close(fig)


def gallery(root,out,lang,t):
    # Common pixel dimensions, fixed centre of each field.
    f=page(157)
    for j,b in enumerate(BANDS):
        label(f,21.2+j*27.8,2.4,b,8,"bold","center")
        label(f,21.2+j*27.8,6,t("Visible","可见光") if not j else
              f"{[1025,1075,1250,1550,1650][j-1]} nm",6.8,"normal","center")
    rows=[]
    for i in range(1,11):
        with Image.open(root/f"data/mosaics/C{i}/scene{i}.tif") as im:
            x,y=(im.width-2400)//2,(im.height-1200)//2
        top=9+(i-1)*14.9
        label(f,6.8,top+6.75,"C"+str(i),7.6,"bold","right")
        for j,b in enumerate(BANDS):
            a=get(root,i,b,(x,y,x+2400,y+1200))
            bounds=(0,255) if b=="RGB" else limits(a)
            show(panel(f,7.7+j*27.8,top,27,13.5),a,bounds)
            rows.append([f"C{i}",b,x,y,2400,1200,*bounds])
    with (out/"display_crops.csv").open("w",encoding="utf-8",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(["site","modality","x","y","width","height","display_dn_low","display_dn_high"])
        w.writerows(rows)
    finish(f,"sites",out,lang)


def cross(ax,x,y):
    for c,w in (("black",2.1),("#FFDD54",1.1)):
        ax.plot(x,y,"+",mew=w,ms=10,color=c)


def trace(root,out,lang,t):
    f=page(86)
    title(f,0,3,"a",t("C5    Full B1 mosaic and footprint of view 05","C5    B1 完整拼接图与第 05 视野的覆盖范围"))
    a=get(root,5,"B1")
    ax=panel(f,0,7,174,34.84)
    show(ax,a,limits(a))
    x,y=3900.8,814.6
    rec=(root/"metadata/frame_transforms.csv")
    if rec.is_file():
        row=next(r for r in readcsv(rec) if r["scene"]=="C5" and int(r["position"])==5 and r["modality"]=="B1")
        M=np.array([[float(row[f"h{i}{j}"]) for j in range(3)] for i in range(3)])
        u=M@np.array([320,256,1])
        assert np.allclose(u[:2]/u[2],[x,y])
    for col,lw in [("#15263E",1.9),("#FFDE56",.95)]:
        ax.add_patch(Rectangle((x-1024,y-819.2),2048,1638.4,fill=False,edgecolor=col,lw=lw))
    ax.set(xlim=(-.5,a.shape[1]-.5),ylim=(a.shape[0]-.5,-.5))
    cross(ax,x,y)
    box=(3261,303,4541,1327)
    lb=[t("B1 source frame","B1 源帧"),t("B1 mosaic crop","B1 拼接图局部"),
        t("RGB mosaic crop","RGB 拼接图局部"),t("Joint mask","联合掩膜")]
    for j,key in enumerate(["frame","B1","RGB","joint"]):
        title(f,44*j,47,"bcde"[j],lb[j])
        ax=panel(f,44*j,51,42,33.6)
        b=get(root,5,key,None if not j else box)
        show(ax,b,limits(a) if j<2 else (0,255),key=="joint")
        if j<3:
            cross(ax,320 if j==0 else x-box[0],256 if j==0 else y-box[1])
    finish(f,"mapping",out,lang)


def masks(root,out,lang,t):
    f=page(91)
    title(f,0,3,"a",t("Visible image","可见光图像"))
    title(f,51,3,"b",t("Common valid pixels","共同有效像素"))
    title(f,106,3,"c",t("Valid share of each mosaic","有效面积占成图比例"))
    ax=panel(f,114,10,53,73)
    rates=[]
    for i in range(1,11):
        a=get(root,i,"joint")
        rates.append(100*(a==255).mean())
    for j,(i,box) in enumerate([(1,(0,700,3600,2800)),(9,(0,2020,2592,3532)),(10,(2400,540,4320,1660))]):
        for z,k in enumerate(["RGB","joint"]):
            slot=panel(f,z*51,7+j*28,46.3,27)
            show(slot,get(root,i,k,box),binary=z==1)
            if not z:
                slot.text(.02,.94,f"C{i}",ha="left",va="top",transform=slot.transAxes,
                          color="white",weight="bold",fontsize=7.6,
                          bbox=dict(facecolor=INK,edgecolor="none",pad=1.5))
    ax.barh(SITES,[100]*10,color=MIST,height=.56)
    ax.barh(SITES,rates,color=TEAL,height=.56)
    for j,p in enumerate(rates):
        ax.text(p-2,j,f"{p:.1f}",color="white",va="center",ha="right",fontsize=7.1,weight="bold")
    ax.set(ylim=(9.5,-.5),xlim=(0,100),xticks=[0,25,50,75,100])
    ax.tick_params(axis="x",length=2)
    ax.tick_params(axis="y",length=0)
    ax.set_xticks([0,25,50,75,100],["0","25","50","75","100%"])
    ax.spines[["left","bottom"]].set_visible(False)
    finish(f,"support",out,lang)


def geo(audit,out,lang,t):
    rows=[r for r in readcsv(audit/"portable_geometry_summary.csv")
          if r["group_or_pair"]=="RGB-SWIR" and r["site"]!="ALL" and float(r["min_r_grad"])==.25]
    f=page(80)
    title(f,0,3,"a",t("RGB–SWIR checks retained","RGB–SWIR 可判定比例"))
    title(f,87,3,"b",t("Estimated displacement","可判定检测的位移"))
    a=panel(f,10,9,48,61)
    b=panel(f,97,9,74,61)
    for j,site in enumerate(SITES):
        r=next(z for z in rows if z["site"]==site)
        p=float(r["judgeable_pct"])
        a.barh(j,100,height=.52,color=MIST)
        a.barh(j,p,height=.52,color=BLUE)
        label(f,61,9+6.1*(j+.5),r["n_judgeable"]+" / "+r["n_total"],7.4)
        m,q=float(r["median_px"]),float(r["p95_px"])
        b.plot([m,q],[j,j],color="#84949C",lw=1.0)
        b.plot(m,j,"o",color=BLUE,ms=4)
        b.plot(q,j,"D",color=GOLD,ms=3.3)
    for ax in (a,b):
        ax.set_ylim(9.5,-.5)
        ax.set_yticks(range(10),SITES)
        ax.tick_params(axis="y",length=0)
        ax.tick_params(axis="x",length=2)
        ax.spines["left"].set_visible(False)
    a.set(xlim=(0,100),xticks=[0,25,50,75,100])
    a.set_xticks(a.get_xticks(),["0","25","50","75","100%"])
    b.set(xlim=(0,15),xticks=[0,3,6,9,12,15],xlabel=t("Displacement (output pixels)","位移（成图像素）"))
    b.grid(axis="x",lw=.4,color=MIST)
    b.set_axisbelow(True)
    label(f,62,3,t("Kept / All","保留 / 总数"),7.1)
    for x,marker,col,txt in [(145,"o",BLUE,t("Median","中位数")),(163,"D",GOLD,"P95")]:
        akey=panel(f,x-3,1.5,3,3)
        akey.plot(0,0,marker,ms=3.8,color=col)
        akey.axis("off")
        label(f,x+.5,3,txt,7.1)
    finish(f,"geometry",out,lang)


def folds(root,out,lang,t):
    f=page(65)
    p=root/"benchmarks/source_data/results_20261109/protocols.json"
    folds=json.loads(p.read_text(encoding="utf-8"))["folds"]
    title(f,0,3,"a",t("Five folds defined by physical site","按物理地点分配的五折划分"))
    title(f,109,3,"b",t("Overlapping windows","同一地点的重叠取窗"))
    ax=panel(f,10,10,94,42)
    ax.set(xlim=(0,10),ylim=(5,0))
    ax.set_xticks(np.arange(10)+.5,SITES)
    ax.set_yticks(np.arange(5)+.5,[t("Fold ","折 ")+str(i+1) for i in range(5)])
    for j,r in enumerate(folds):
        for g,ls in enumerate(r):
            for i in ls:
                x=i-1
                ax.add_patch(Rectangle((x+.024,j+.025),.952,.95,fc=[MIST,"#F6D09A",TEAL][g]))
                ax.text(x+.5,j+.5,["Tr","V","Te"][g],ha="center",va="center",
                        color="white" if g==2 else INK,weight="bold",fontsize=7.5)
    ax.tick_params(axis="both",length=0,pad=3)
    ax.xaxis.tick_top()
    ax.spines[:].set_visible(False)
    label(f,57,59,t("Tr   Training             V   Validation             Te   Test",
                     "Tr   训练             V   验证             Te   测试"),7.6,"normal","center")
    a=panel(f,109,9,65,44)
    # Adjacent windows on the official training grid; confirm both are present.
    boxes=[r["box"] for r in json.loads(p.read_text(encoding="utf-8"))["windows"] if r["site"]=="C3"]
    coords={(r[0],r[1]) for r in boxes}
    x,y=min([(x,y) for x,y in coords if (x+128,y) in coords],
            key=lambda q: abs(q[0]-2816)+abs(q[1]-896))
    a0=get(root,3,"RGB",(x-16,y-16,x+400,y+272))
    show(a,a0)
    for l,c in [(16,"#FCDB59"),(144,"#64F8F4")]:
        for color,w in [(INK,2.1),(c,1.15)]:
            a.add_patch(Rectangle((l,16),256,256,fc="none",ec=color,lw=w))
    label(f,141.5,59,t("128 of 256 columns in common","256 列中有 128 列重叠"),7.6,"normal","center")
    finish(f,"folds",out,lang)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--audit",type=Path)
    p.add_argument("--out",type=Path,default=Path("figures/descriptor"))
    p.add_argument("--lang",choices=["en","zh","both"],default="both")
    p.add_argument("--only",choices=["sites","mapping","support","geometry","folds"])
    a=p.parse_args()
    for lang in (["en","zh"] if a.lang=="both" else [a.lang]):
        def t(en,zh): return en if lang=="en" else zh
        available={f.name for f in fm.fontManager.ttflist}
        preferred=["Microsoft YaHei","Noto Sans CJK SC","SimHei","WenQuanYi Zen Hei"] if lang=="zh" else ["Arial","Liberation Sans"]
        family=next((s for s in preferred if s in available),"DejaVu Sans")
        plt.rcParams.update({"font.family":family,"font.size":7.5,"pdf.fonttype":42,"svg.fonttype":"none",
                             "axes.spines.top":False,"axes.spines.right":False,"text.color":INK,"axes.labelcolor":INK,
                             "xtick.color":INK,"ytick.color":INK,"axes.edgecolor":"#748592","axes.linewidth":.6})
        a.out.mkdir(exist_ok=True,parents=True)
        for name,fn in [("sites",gallery),("mapping",trace),("support",masks),("geometry",geo),("folds",folds)]:
            if a.only and name!=a.only: continue
            fn((a.audit or a.root/"metadata/validation") if name=="geometry" else a.root, a.out,lang,t)
            print(lang,name,flush=True)
