"""Render the nine per-clip predictions using only the frozen results."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

root = Path(__file__).resolve().parent/"runs/dev-01"
with (root/"scores.csv").open(encoding="utf8", newline="") as f:
    rows = list(csv.DictReader(f))
labels = {"can_opening":"Open can", "drinking_sipping":"Drink", "pouring_water":"Pour"}
fig, ax = plt.subplots(figsize=(9.4,5.8),layout="constrained")
ax.set(xlim=(-1.7,4.3),ylim=(9.8,-2.2))
ax.axis("off")
ax.text(-1.65,-1.65,"Qwen2.5-Omni-3B   /   Single-event screening",fontsize=16,weight="bold")
ax.text(-1.65,-1.04,"9 recordings   ·   Teal = correct   ·   Each choice column places the correct answer in a different position",fontsize=9)
for j,h in enumerate(["Target / ID","Free keyword","Target at A","Target at B","Target at C"]):
    ax.text([-1.65,.5,1.5,2.5,3.5][j],-.28,h,ha="center" if j else "left",weight="bold",fontsize=10)
for i,r in enumerate(rows):
    y = i+.32+(i//3)*.18
    ax.text(-1.65,y,labels[r["category"]],va="center")
    ax.text(-.17,y,r["source_id"],ha="right",va="center",color="#596471",fontsize=9)
    for j,k in enumerate(["keyword_hit","target_A","target_B","target_C"]):
        ok = r[k]==("True" if not j else r["category"])
        value = labels[r[k]] if j else ("Hit" if ok else "Miss")
        ax.add_patch(FancyBboxPatch((j+.03,y-.39),.94,.78,boxstyle="round,pad=0.01,rounding_size=.05",
                                   fc="#096964" if ok else "#f6e6d9",ec="none"))
        ax.text(j+.5,y,value,ha="center",va="center",color="white" if ok else "#763713",fontsize=10)
fig.savefig(root/"screen.png",dpi=120)
