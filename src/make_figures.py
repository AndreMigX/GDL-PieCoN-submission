"""Generate the figures of the project write-up from the result files."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)

F1_DIR = os.path.join(ROOT, "results", "phase1")
F2_JSON = os.path.join(ROOT, "results", "phase2", "analysis.json")
F3_JSON = os.path.join(ROOT, "results", "phase3", "analysis.json")
GPR2_DIR = os.path.join(ROOT, "results", "phase3")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
})

COL = {
    "piecon": "#C0392B",
    "gcn": "#1F618D",
    "gcn_nsl": "#5DADE2",
    "gprgnn": "#7D3C98",
    "mlp": "#7F8C8D",
    "paper": "#4D5656",
}


def save(fig, name):
    p_pdf = os.path.join(OUT, f"{name}.pdf")
    p_png = os.path.join(OUT, f"{name}.png")
    fig.savefig(p_pdf, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(p_png, dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("saved", name)


# 1) Replication across 9 benchmarks (horizontal dot + 95% CI, single column)
def fig_replication():
    # Table 2 values (paper mean, paper ci95, ours mean, ours ci95)
    rows = [
        ("Texas", 89.34, 3.11, 87.38, 3.44),
        ("Chameleon", 75.75, 0.96, 76.02, 1.14),
        ("Cora", 89.16, 0.64, 88.93, 0.76),
        ("Citeseer", 80.98, 0.57, 81.02, 0.71),
        ("Squirrel", 65.67, 0.82, 65.58, 1.47),
        ("Actor", 39.79, 0.56, 40.27, 0.45),
        ("Amazon-Photo", 95.65, 0.34, 95.28, 0.29),
        ("Pubmed", 91.39, 0.41, 91.14, 0.56),
        ("Amazon-Ratings", 52.37, 0.50, 52.26, 0.81),
    ]
    rows = rows[::-1]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(3.4, 2.55))
    ax.errorbar([r[1] for r in rows], y + 0.14, xerr=[r[2] for r in rows],
                fmt="s", ms=4.0, color=COL["paper"], ecolor="#99A3A4", elinewidth=1.1,
                capsize=2.0, label="Paper (Table 2)")
    ax.errorbar([r[3] for r in rows], y - 0.14, xerr=[r[4] for r in rows],
                fmt="o", ms=4.0, color=COL["piecon"], ecolor="#E6B0AA", elinewidth=1.1,
                capsize=2.0, label="Replication (10 seeds)")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("Test accuracy (%)")
    ax.set_xlim(35, 100)
    ax.xaxis.grid(True, linestyle=":", color="#D5D8DC", alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, 1.14), ncol=2)
    save(fig, "fig_rep_acc")


# 2) Original vs duplicate-filtered (Platonov 10 splits, single column)
def fig_orig_vs_filt():
    models = ["piecon", "gcn", "gprgnn", "mlp"]
    labels = {"piecon": "PieCoN", "gcn": "GCN", "gprgnn": "GPR-GNN", "mlp": "MLP"}
    # Also read gprgnn2 retuned test accuracy on original
    gpr2 = {}
    for ds in ("chameleon", "squirrel"):
        p = os.path.join(GPR2_DIR, f"gprgnn2__{ds}.final.jsonl")
        vals = [100 * json.loads(l)["test"] for l in open(p) if l.strip()]
        gpr2[ds] = (np.mean(vals), np.std(vals, ddof=1))

    fig, axs = plt.subplots(1, 2, figsize=(3.55, 2.35), sharey=True, constrained_layout=True)
    for ax, ds in zip(axs, ("chameleon", "squirrel")):
        vals, errs = {m: [] for m in models}, {m: [] for m in models}
        for v in ("orig", "filt"):
            for m in models:
                p = os.path.join(F1_DIR, f"{m}__{ds}__{v}__platonov.final.jsonl")
                t = [100 * json.loads(l)["test"] for l in open(p) if l.strip()]
                vals[m].append(np.mean(t))
                errs[m].append(np.std(t, ddof=1))
        x = np.arange(2)
        w = 0.19
        for i, m in enumerate(models):
            offs = (i - 1.5) * w
            ax.bar(x + offs, vals[m], w, yerr=errs[m], capsize=1.5, error_kw={"lw": 0.7},
                   color=COL[m], label=labels[m])
        # Mark GPR-GNN retuned (native Chien 2021 search space) on orig
        g2m, g2s = gpr2[ds]
        ax.errorbar([0 + (2 - 1.5) * w], [g2m], yerr=[g2s], fmt="D", ms=3.5,
                    color="#4A235A", ecolor="#4A235A", elinewidth=0.8, capsize=1.8,
                    zorder=5, label="GPR-GNN (retuned)" if ds == "chameleon" else None)
        ax.set_xticks(x)
        ax.set_xticklabels(["Original", "Filtered"])
        ax.set_title(ds.capitalize())
        ax.yaxis.grid(True, linestyle=":", color="#D5D8DC", alpha=0.8)
        ax.set_axisbelow(True)
    axs[0].set_ylabel("Test accuracy (%)")
    axs[0].set_ylim(0, 86)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, frameon=False, columnspacing=0.9, handletextpad=0.4)
    save(fig, "fig_orig_filt")


# 3) Per-node role + band ablation (two-column wide figure*)
def fig_pernode_ablation():
    a2 = json.load(open(F2_JSON))
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.55), constrained_layout=True)

    # Panel A & B: per-node accuracy on Chameleon and Squirrel
    models = ["piecon", "gcn", "gprgnn", "mlp"]
    mlab = {"piecon": "PieCoN", "gcn": "GCN", "gprgnn": "GPR-GNN", "mlp": "MLP"}
    subs = ["leak", "dup_noleak", "nondup"]
    slabs = ["Twin\nin train", "Dup.,\nno twin", "Non-\ndup."]
    w = 0.19
    x = np.arange(len(subs))
    for ax, ds in zip(axs[:2], ("chameleon", "squirrel")):
        pn = a2[ds]["per_node"]
        for i, m in enumerate(models):
            v = [100 * pn[s][m]["mean"] for s in subs]
            ax.bar(x + (i - 1.5) * w, v, w, color=COL[m], label=mlab[m] if ds == "chameleon" else None)
        ax.set_xticks(x)
        ax.set_xticklabels(slabs)
        ax.set_ylim(0, 108)
        ax.yaxis.grid(True, linestyle=":", color="#D5D8DC", alpha=0.8)
        ax.set_axisbelow(True)
        ax.set_title(f"{ds.capitalize()} by node role")
    axs[0].set_ylabel("Test accuracy (%)")

    # Panel C: Band ablation (drop zero vs matched vs all)
    ax = axs[2]
    drops = ["none", "zero", "matched", "all"]
    dlabs = ["Full", "Drop\n$\\lambda=0$", "Drop\nmatched", "Drop all\nbands"]
    x3 = np.arange(len(drops))
    w3 = 0.34
    ch_v = [100 * a2["chameleon"]["ablation"][d]["acc_mean"] for d in drops]
    sq_v = [100 * a2["squirrel"]["ablation"][d]["acc_mean"] for d in drops]
    ax.bar(x3 - w3 / 2, ch_v, w3, color="#C0392B", label="Chameleon")
    ax.bar(x3 + w3 / 2, sq_v, w3, color="#E67E22", label="Squirrel")
    ax.axhline(100 * a2["chameleon"]["ablation"]["gcn_fase1"]["acc_mean"], ls="--", lw=0.9,
               color="#C0392B", alpha=0.75, label="GCN (Cham.)")
    ax.axhline(100 * a2["squirrel"]["ablation"]["gcn_fase1"]["acc_mean"], ls=":", lw=1.0,
               color="#D35400", alpha=0.85, label="GCN (Squi.)")
    ax.set_xticks(x3)
    ax.set_xticklabels(dlabs)
    ax.set_ylim(0, 108)
    ax.yaxis.grid(True, linestyle=":", color="#D5D8DC", alpha=0.8)
    ax.set_axisbelow(True)
    ax.set_title("PieCoN band ablation")
    ax.legend(frameon=False, fontsize=6.4, loc="upper right", ncol=2, columnspacing=0.7, handletextpad=0.35)

    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, frameon=False, columnspacing=1.2)
    save(fig, "fig_pernode_ablation")


# 4) Causal twin-removal retraining + GCN without self-loops (two-column wide figure*)
def fig_causal_nosl():
    a3 = json.load(open(F3_JSON))
    fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.45), sharey=True, constrained_layout=True)
    series = ["piecon", "gcn", "gcn_nsl", "gprgnn", "mlp"]
    slabs = {"piecon": "PieCoN", "gcn": "GCN", "gcn_nsl": "GCN (no self-loop)",
             "gprgnn": "GPR-GNN", "mlp": "MLP"}
    conds = ["base", "rand", "twins"]
    clabs = ["Full train", "Random removal\n(same count)", "Twins removed\nfrom train"]
    x = np.arange(len(conds))
    w = 0.155
    seen_labels = set()
    for ax, ds in zip(axs, ("chameleon", "squirrel")):
        acc = a3[ds]["acc"]
        for cx, c in enumerate(conds):
            active = []
            for m in series:
                key = "none" if (m == "gcn_nsl" and c == "base") else c
                if key in acc[m] and acc[m][key]["all"]["mean"] is not None:
                    active.append((m, 100 * acc[m][key]["all"]["mean"], 100 * acc[m][key]["all"]["sd"]))
            n_act = len(active)
            for idx, (m, val, err) in enumerate(active):
                pos = cx + (idx - (n_act - 1) / 2.0) * w
                lbl = slabs[m] if (ds == "chameleon" and m not in seen_labels) else None
                if lbl:
                    seen_labels.add(m)
                ax.bar(pos, val, w, yerr=err, capsize=1.5, error_kw={"lw": 0.7},
                       color=COL[m], label=lbl)
        ax.set_xticks(x)
        ax.set_xticklabels(clabs)
        ax.set_ylim(0, 84)
        ax.yaxis.grid(True, linestyle=":", color="#D5D8DC", alpha=0.8)
        ax.set_axisbelow(True)
        ax.set_title(f"{ds.capitalize()}: causal retraining (10 Platonov splits)")
    axs[0].set_ylabel("Test accuracy (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=5, frameon=False, columnspacing=1.0, handletextpad=0.4)
    save(fig, "fig_causal_nosl")


if __name__ == "__main__":
    fig_replication()
    fig_orig_vs_filt()
    fig_pernode_ablation()
    fig_causal_nosl()
