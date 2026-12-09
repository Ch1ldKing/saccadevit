"""Render quantitative charts and actual DOTA prediction crops."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

DEST = Path(__file__).resolve().parent
DOCS = DEST.parent
TEAL, SLATE, PLUM, AMBER = "#007077", "#53647b", "#70438f", "#964b13"


def rows(file, anchor, end):
    source = (DOCS / file).read_text().split(anchor, 1)[1].split(end, 1)[0]
    return [line.strip("|").replace("**", "").split("|") for line in source.splitlines()
            if line.startswith("| ")][1:]


def tables():
    def clean(table):
        return [[cell.strip() for cell in row] for row in table]
    dota = rows("DOTA_FULL.md", "## Test AP", "## Any-vehicle")
    hit = rows("DOTA_FULL.md", "## Any-vehicle hits", "## Paired contrasts")
    canvas = [rows("CURRENT_RESULTS.md", f"## Accuracy vs time: canvas {size}", "\n## ")
              for size in ("512", "768")]
    uhd = rows("CANVAS4K_SEEDS.md", "## Observed accuracy", "## Paired effects")
    return clean(dota), clean(hit), [clean(table) for table in canvas], clean(uhd)


def stats(cell):
    return [float(x) for x in cell.split(" ± ")]


def hit_rate(cell):
    return re.search(r"\(([\d.]+)%", cell).group(1)


def heading(fig, title, subtitle):
    fig.text(.045, .965, title, va="top", fontsize=22, weight="bold", color="#142538")
    fig.text(.045, .89, subtitle, va="top", fontsize=10.5, color="#47566a")


def grid(ax, axis="both"):
    ax.grid(axis=axis, color="#e0e6eb", linewidth=.75)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, name):
    fig.savefig(DEST / f"{name}.png", dpi=175, facecolor="white")
    plt.close(fig)


def dota_chart(dota, hits, comparison=False):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.5, 5.8))
    heading(fig, "DOTA v1.5 | Small-vehicle presence",
            "Full cohort: 394 scenes (211 positive)  •  Native 4K subset: 109 scenes (19 positive)")
    extra = json.loads((DEST / "dota_supplement.json").read_text())["tuned_dota_ap"]
    runs = {row[0]: row for row in dota + extra}
    labels = [("B0-224, 30 epochs", "ViT-Tiny/16 · 224 px"),
              ("ToMe-224, 30 epochs", "ViT-Tiny/16 + ToMe · 224 px"),
              ("B0-448, 30 epochs", "ViT-Tiny/16 · 448 px"),
              ("ToMe-448, 30 epochs", "ViT-Tiny/16 + ToMe · 448 px")]
    if not comparison:
        labels += [
            ("B0-448, 30 epochs, lr 1e-4", "ViT-Tiny/16 · 448 px, selected LR"),
            ("ToMe-448, 30 epochs, lr 1e-4", "ViT-Tiny/16 + ToMe · 448 px, selected LR"),
            ("B0-448, 30 epochs, lr 3e-5", "ViT-Tiny/16 · 448 px, alternate LR"),
        ]
    labels += [("B5 γ = 0, learned, K=3", "SaccadeViT · no coverage reward"),
               ("B5 γ = 2, learned, K=3", "SaccadeViT · coverage reward")]
    picks = [(runs[key], label) for key, label in labels]
    fig.subplots_adjust(left=.235, right=.955, bottom=.23, top=.78, wspace=.32)
    y = np.arange(len(picks))[::-1]
    for field, shift, marker, label, color in [(2,.16,"o","Full cohort",TEAL),(3,-.16,"s","Native 4K subset",PLUM)]:
        mean, sd = np.array([stats(row[field]) for row,_ in picks]).T
        ax.errorbar(mean,y+shift,xerr=sd,fmt=marker,ms=5,capsize=2,color=color,label=label)
    ax.set_yticks(y,[n for _,n in picks])
    ax.set_xlabel("Image-level AP (%)")
    ax.set_title("A  Classification",loc="left",fontweight="bold")
    ax.legend(loc="upper left",frameon=False,bbox_to_anchor=(0,-.20),ncol=2,fontsize=9)
    grid(ax,"x")
    series = [(0,"SaccadeViT · no coverage reward","--",SLATE),(3,"SaccadeViT · coverage reward","-",TEAL),
              (4,"Spectral-residual saliency",":",AMBER),(5,"Uniform random fixations","-.",PLUM)]
    for i,label,style,color in series:
        values = [float(hit_rate(h)) for h in hits[i][1:]]
        bx.plot([1,2,3],values,style,marker="o" if i in (0,3) else "s",color=color,label=label,linewidth=2)
        bx.annotate(f"{values[-1]:.1f}%",(3,values[-1]),xytext=(7,0),textcoords="offset points",
                    va="center",color=color,weight="bold",fontsize=9)
    bx.set(xlim=(.9,3.44),ylim=(0,58),xticks=[1,2,3],xlabel="Number of looks",ylabel="Positive scenes hit (%)")
    bx.set_title("B  Where the model looks",loc="left",fontweight="bold")
    bx.legend(loc="upper left",frameon=False,fontsize=8.5)
    grid(bx)
    fig.text(.045,.027,"A: mean ± sample SD over 3 training seeds. B: a hit means ≥50% coverage of any eligible vehicle box.",fontsize=9,color=SLATE)
    save(fig,"comparison_dota" if comparison else "dota_quantitative")


def canvas_chart(canvas,uhd,comparison=False):
    fig,axes=plt.subplots(1,3,figsize=(16,5.5),gridspec_kw={"width_ratios":[1,1,1.45]})
    fig.subplots_adjust(left=.06,right=.975,bottom=.23,top=.77,wspace=.55)
    heading(fig,"Canvas | Accuracy, throughput and transfer to 4K",
            "A–B: 3-seed accuracy; batch-64 throughput on the GPU named in each panel.")
    for ax,group,title in zip(axes,canvas,("A  512² · RTX 5090 D","B  768² · RTX 4090")):
        kinds=lambda name: (3 if name.startswith("B5-par") else 2 if name.startswith("B5")
                            else 1 if name == "B4 merge" else 0)
        styles = [("ViT-Tiny/16","s",SLATE),("CAiT-style merging","D",PLUM),
                  ("SaccadeViT","o",TEAL),("SaccadeViT parallel","^",AMBER)]
        for kind,(label,marker,color) in enumerate(styles):
            points=[(int(row[4]),float(row[2])) for row in group if kinds(row[0])==kind]
            if points:
                x,y=zip(*points)
                ax.scatter(np.array(x)/1000,y,marker=marker,color=color,label=label,s=38,alpha=.9)
        ax.set(xlim=(0,22.5),ylim=(20,64),xlabel="Throughput (thousand images/s)")
        ax.set_title(title,loc="left",fontweight="bold",fontsize=11)
        ax.legend(frameon=False,loc="lower left",fontsize=8)
        grid(ax)
    axes[0].set_ylabel("Top-1 accuracy (%)")
    ax=axes[2]
    selected=[0,4,8,10,11]
    labels=["768² learned","4K learned, 14×14","4K learned, 28×28","4K true center → grid","4K exact true center"]
    yy=np.arange(len(labels))[::-1]
    for i,(marker,label,color) in enumerate([("o","Top-1",TEAL),("s","Target hit",PLUM)]):
        mean,sd=np.array([stats(uhd[j][2+i]) for j in selected]).T
        shift=.14 if i==0 else -.14
        ax.errorbar(mean,yy+shift,xerr=sd,fmt=marker,ms=5,capsize=2,color=color,label=label)
        for y,x in zip(yy+shift,mean):
            ax.annotate(f"{x:.1f}",(x,y),textcoords="offset points",xytext=(5,0),va="center",fontsize=8,color=color)
    ax.set_yticks(yy,labels,fontsize=8.5)
    ax.set(xlim=(0,116),ylim=(-.5,4.55),xlabel="Percent (%)")
    ax.set_title("C  Frozen SaccadeViT at 4K",loc="left",fontweight="bold",fontsize=11)
    ax.legend(loc="upper left",bbox_to_anchor=(0,-.2),ncol=2,frameon=False,fontsize=9)
    grid(ax,"x")
    fig.text(.045,.027,"C: the same 512 target identities, one 64 px crop and 100 tokens. Error bars are sample SD over 3 checkpoints. True-center conditions use labels.",fontsize=9,color=SLATE)
    save(fig,"comparison_canvas" if comparison else "canvas_quantitative")


def letterbox(path):
    with Image.open(path) as image:
        width,height=image.size
        ratio=min(3840/width,2160/height)
        w,h=round(width*ratio),round(height*ratio)
        canvas=Image.new("RGB",(3840,2160),(128,128,128))
        canvas.paste(image.convert("RGB").resize((w,h),Image.Resampling.BILINEAR),((3840-w)//2,(2160-h)//2))
        return canvas


def mark(ax,box,color,width):
    x,y,u,v=box
    ax.add_patch(Rectangle((x,y),u-x,v-y,fill=False,ec=color,lw=width))


def gallery(images,comparison=False):
    cases=json.loads((DEST/"dota_examples.json").read_text())
    fig=plt.figure(figsize=(16,12.2))
    heading(fig,"DOTA | Real test images and model outputs",
            "Three selected localization successes and one failure. Yellow = annotated vehicle. Scores are image-level P(small vehicle).")
    layout=fig.add_gridspec(4,5,left=.045,right=.98,bottom=.06,top=.79,hspace=.55,wspace=.28,
                           width_ratios=[1.22,.84,1.16,1.16,1.16])
    columns = ["Source + ground truth", "Whole-image baselines", "SaccadeViT\n(no coverage reward)",
               "Spectral-residual saliency\n(shared SaccadeViT weights)", "SaccadeViT\n(coverage reward)"]
    for r,case in enumerate(cases):
        jpeg=images/"val"/f"{case['id']}.jpg"
        assert hashlib.sha256(jpeg.read_bytes()).hexdigest()==case["jpeg_sha256"]
        canvas=letterbox(jpeg)
        truth=np.array(case["truth"])*[3840,2160,3840,2160]
        md=case["models"]
        ax=fig.add_subplot(layout[r,0])
        ax.imshow(canvas)
        for box in truth:
            mark(ax,box,"#f4d53b",.65)
        words="Native 4K" if case["four_k"] else "Below native 4K"
        ax.set_title(f"Scene {case['id']}  ·  seed {case['seed']}\n{case['width']} × {case['height']}  ·  {words}",loc="left",fontsize=9)
        ax.set_axis_off()
        ax=fig.add_subplot(layout[r,1])
        ax.imshow(canvas.resize((448,448),Image.Resampling.BILINEAR))
        ax.set_title(f"ViT-Tiny/16: {100*md['b0_448']:.1f}%\nViT-Tiny/16 + ToMe: {100*md['tome_448']:.1f}%",fontsize=9)
        ax.set_axis_off()
        for c,key in enumerate(("learned_0","saliency_2","learned_2"),2):
            model=md[key]
            specs=layout[r,c].subgridspec(2,3,height_ratios=[1.65,1],hspace=.33,wspace=.08)
            ax=fig.add_subplot(specs[0,:])
            ax.imshow(canvas)
            ax.set_axis_off()
            boxes=np.array(model["boxes"])*[3840,2160,3840,2160]
            for k,(x,y,u,v) in enumerate(boxes,1):
                mark(ax,(x,y,u,v),"#36f1df",1.1)
                ax.annotate(str(k),(x,y),xytext=(0,-5),va="top",textcoords="offset points",color="white",fontsize=8,
                            weight="bold",bbox=dict(fc="#005c5e",ec="none",pad=1))
            ax.set_title(f"{100*model['scores'][-1]:.1f}%  ·  {'HIT' if max(model['coverage']) >= .5 else 'MISS'}",fontsize=9)
            for k,box in enumerate(boxes):
                ax=fig.add_subplot(specs[1,k])
                x,y,u,v=np.rint(box).astype(int)
                ax.imshow(canvas.crop((x,y,u,v)),interpolation="nearest")
                for a,b,d,e in truth:
                    if a<u and d>x and b<v and e>y:
                        mark(ax,(a-x,b-y,d-x,e-y),"#f4d53b",1)
                ax.set(xlim=(-.5,u-x-.5),ylim=(v-y-.5,-.5))
                ax.set_title(f"{k+1} · {100*model['coverage'][k]:.0f}%",fontsize=7.5,pad=2)
                ax.set_axis_off()
    for c,title in enumerate(columns):
        pos=layout[0,c].get_position(fig)
        fig.text((pos.x0+pos.x1)/2,.835,title,ha="center",va="bottom",weight="bold",fontsize=10,color="#142538")
    fig.text(.045,.025,"Baseline display: 448² preview. The local images are geometric windows before tokenization. Crop percentages show the best vehicle box coverage.",fontsize=9,color=SLATE)
    save(fig,"comparison_examples" if comparison else "dota_qualitative")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images",type=Path)
    parser.add_argument("--comparison-only",action="store_true")
    args=parser.parse_args()
    dota,hits,canvas,uhd=tables()
    dota_chart(dota,hits,args.comparison_only)
    canvas_chart(canvas,uhd,args.comparison_only)
    if args.images:
        gallery(args.images,args.comparison_only)


if __name__=="__main__":
    main()
