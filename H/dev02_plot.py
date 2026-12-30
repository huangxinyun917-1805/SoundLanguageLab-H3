"""Show individual predictions, with the columns grouped by actual order."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

run = Path(__file__).resolve().parent/"runs/dev-02"
with (run/"pairs.csv").open(encoding="utf8",newline="") as f:
    rows = list(csv.DictReader(f))
labels = {"can_opening":"Can", "drinking_sipping":"Drink", "pouring_water":"Pour",
          "dog":"Dog", "bird":"Bird"}
fig,ax = plt.subplots(figsize=(10.4,4.8),layout="constrained")
ax.set(xlim=(-2.25,5.45),ylim=(6.55,-2.25))
ax.axis("off")
ax.text(-2.17,-1.75,"Which sound came first?    /    Qwen2.5-Omni-3B",weight="bold",fontsize=16)
ax.text(-2.17,-1.22,"Each cell names the predicted first event. Teal = correct. Within each block, only the answer options swap.",fontsize=10)
for x,label in [(1,"Played X then Y"),(3.14,"Played Y then X")]:
    ax.text(x,-.55,label,ha="center",weight="bold")
    for dx,option in [(-.5,"X first"),(.5,"Y first")]:
        ax.text(x+dx,-.12,option,ha="center",color="#4c6374",fontsize=9)
ax.text(-2.17,-.12,"Pair      X / Y",weight="bold")
ax.text(4.75,-.12,"Correct",ha="center",weight="bold")
for i,r in enumerate(rows):
    y=i+.48+(.2 if i>=4 else 0)
    a,b=r["event_a"],r["event_b"]
    ax.text(-2.17,y,r["pair"],weight="bold",va="center")
    ax.text(-1.67,y,f"{labels[a]} / {labels[b]}",va="center")
    for j,p in enumerate(r["votes"].split()):
        x = j+.5+(.14 if j>=2 else 0)
        ok = p==(a if j<2 else b)
        ax.add_patch(FancyBboxPatch((x-.465,y-.394),.93,.788,boxstyle="round,pad=.01,rounding_size=.06",
                                   ec="none",fc="#096964" if ok else "#fae4d5"))
        ax.text(x,y,labels[p],va="center",ha="center",color="white" if ok else "#863c16")
    ax.text(4.75,y,f'{int(r["ab_hits"])+int(r["ba_hits"])}/4',ha="center",va="center")
ax.axhline(4.06,xmin=.01,xmax=.98,color="#acbcbc",lw=.7)
ax.text(-2.17,6.46,"F1 includes an unstable single clip. N1 is the neutral control. C and P pairs share drink recordings.",fontsize=9)
fig.savefig(run/"order.png",dpi=118)
