"""Draws the charts of the paper from the numbers of the saved runs (results/ and the run reports)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "stix"})
BLUE, GREY, DARK = "#2f6db5", "#b9c2cf", "#333333"

# Figure 2: agreement of the eight answers (share of questions) and accuracy of the majority answer
labels = ["a = 1", "[.75, 1)", "[.5, .75)", "< .5"]
share = [48.0, 20.5, 17.5, 14.0]
maj = [77.3, 42.7, 34.3, 21.2]
fig, ax = plt.subplots(figsize=(3.4, 2.5))
ax.bar(labels, share, color="#8fa8d0", edgecolor=DARK, linewidth=0.6, label="share of questions")
for i, s in enumerate(share):
    ax.text(i, s + 1.5, f"{s:.1f}%", ha="center", fontsize=7.5)
ax.plot(labels, maj, "o--", color="#b03030", lw=1.2, ms=3.5, label="majority accuracy")
ax.set_ylim(0, 100); ax.set_ylabel("%"); ax.set_xlabel("agreement of the 8 answers")
ax.legend(frameon=False, fontsize=7.5, loc="upper right")
fig.tight_layout(); fig.savefig("fig_agree.png", dpi=300); plt.close(fig)

# Figure 3: accuracy by evidence source, and accuracy against the Adjudicator rate
src = ["TXT", "LAY", "CHA", "TAB", "FIG", "UNA"]
vanilla = [38.1, 47.3, 30.3, 36.7, 47.5, 45.0]
doclens = [51.2, 48.0, 41.5, 44.8, 53.7, 75.7]
ours = [51.2, 48.0, 41.5, 49.8, 55.7, 73.0]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.6), gridspec_kw={"width_ratios": [1.25, 1]})
x = np.arange(len(src)); w = 0.26
a.bar(x - w, vanilla, w, color=GREY, edgecolor=DARK, linewidth=0.5, label="Vanilla")
a.bar(x, doclens, w, color="#6b6b6b", edgecolor=DARK, linewidth=0.5, label="DocLens")
a.bar(x + w, ours, w, color=BLUE, edgecolor=DARK, linewidth=0.5, label="Ours")
a.set_xticks(x); a.set_xticklabels(src); a.set_ylim(0, 90); a.set_ylabel("accuracy (%)")
a.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper left")
a.set_title("(a) accuracy by evidence source", fontsize=8.5)
rate = [0, 5.5, 14, 24.5, 31.5, 42, 52, 100]; acc = [54.8, 55.3, 55.3, 55.3, 55.8, 56.3, 56.3, 56.3]
b.plot(rate, acc, "o-", color="#555555", lw=1.2, ms=3.5, label="gate, text-only Adjudicator")
b.plot([52], [57.3], "^", color=BLUE, ms=7, label="gate, visual Adjudicator (ours)")
b.annotate("majority vote", (0, 54.8), (4, 54.25), fontsize=7.5)
b.annotate("DocLens", (100, 56.3), (74, 56.6), fontsize=7.5)
b.set_xlim(-4, 104); b.set_ylim(54, 58.2); b.set_xlabel("Adjudicator calls (% of questions)"); b.set_ylabel("accuracy (%)")
b.legend(frameon=False, fontsize=7, loc="lower right", bbox_to_anchor=(1.0, 0.08))
b.set_title("(b) accuracy against Adjudicator rate", fontsize=8.5)
fig.tight_layout(); fig.savefig("fig_results.png", dpi=300); plt.close(fig)

# Figure 4: accuracy by agreement level for three decision rules, and the outcome of DocLens
fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.6), gridspec_kw={"width_ratios": [1.25, 1]})
maj = [77.3, 42.7, 34.3, 21.2]; adj = [77.3, 45.2, 37.0, 24.7]; best = [77.3, 71.3, 62.7, 60.4]
x = np.arange(4); w = 0.26
a.bar(x - w, maj, w, color=GREY, edgecolor=DARK, linewidth=0.5, label="majority answer")
a.bar(x, adj, w, color="#6b6b6b", edgecolor=DARK, linewidth=0.5, label="text-only Adjudicator")
a.bar(x + w, best, w, color="white", edgecolor=DARK, linewidth=0.8, hatch="////", label="best of 8 (upper bound)")
a.set_xticks(x); a.set_xticklabels(labels); a.set_ylim(0, 128); a.set_yticks([0, 25, 50, 75, 100]); a.set_ylabel("accuracy (%)"); a.set_xlabel("agreement of the 8 answers")
a.legend(frameon=False, fontsize=7, loc="upper right", ncol=1)
a.set_title("(a) accuracy by agreement level", fontsize=8.5)
parts = [("correct", 57.0, "#8fa8d0"), ("correct candidate missed", 15.5, "#e0b34a"),
         ("no correct candidate", 17.0, "#a7a7a7"), ("all agree but wrong", 10.5, "#555555")]
left = 0
for name, v, c in parts:
    b.barh([0], [v], left=left, color=c, edgecolor=DARK, linewidth=0.6, label=f"{name} ({v}%)", height=0.5)
    left += v
b.set_xlim(0, 100); b.set_yticks([]); b.set_xlabel("share of the 200 questions (%)")
b.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2, columnspacing=0.8, handlelength=1.2)
b.set_title("(b) outcome of the DocLens answer", fontsize=8.5)
fig.tight_layout(); fig.savefig("fig_agreement_outcome.png", dpi=300, bbox_inches="tight"); plt.close(fig)
print("done")
