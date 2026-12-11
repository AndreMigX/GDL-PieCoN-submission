"""Summarize the replication runs of the official PieCoN code.

Reads the run logs in replication/logs, extracts the per-seed accuracies and the
summary lines, writes results/replication_summary.json and prints a table that
compares our mean test accuracy and 95% confidence interval with Table 2 of the paper.
"""
import json, re, os, pathlib

ROOT = pathlib.Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
L = ROOT / "replication" / "logs"
OUT = ROOT / "results" / "replication_summary.json"
PAPER = {  # Table 2 of the paper (PieCoN): mean and 95% CI
    "texas": (89.34, 3.11), "chameleon": (75.75, 0.96), "cora": (89.16, 0.64),
    "citeseer": (80.98, 0.57), "actor": (39.79, 0.56), "photo": (95.65, 0.34),
    "squirrel": (65.67, 0.82), "pubmed": (91.39, 0.41), "amazon_ratings": (52.37, 0.50),
}
NODES = {"texas": 183, "chameleon": 2277, "cora": 2708, "citeseer": 3327, "actor": 7600,
         "photo": 7650, "squirrel": 5201, "pubmed": 19717, "amazon_ratings": 24492}


def parse(txt):
    runs = re.findall(r"Run (\d+) val acc: ([\d.]+), test acc: ([\d.]+), epoch time: ([\d.]+)", txt)
    return {
        "seed": [int(r[0]) for r in runs],
        "val": [float(r[1]) for r in runs],
        "test": [float(r[2]) for r in runs],
        "epoch_time": [float(r[3]) for r in runs],
        "mean_epoch_time": float(re.search(r"Mean epoch time: ([\d.]+)", txt).group(1)),
        "mean_test": float(re.search(r"Mean test acc: ([\d.]+)", txt).group(1)),
        "ci": float(m.group(1)) if (m := re.search(r"confidence interval for test accs: ±([\d.]+)", txt)) else None,
    }


res = {}
# Texas and Chameleon share one log file that holds two blocks of output.
tc = (L / "run_texas_chameleon.log").read_text(encoding="utf-8")
blocks = re.split(r"=== START (\w+) [\d:]+\n", tc)
for name, blk in zip(blocks[1::2], blocks[2::2]):
    res[name] = parse(blk)
for d in ["cora", "citeseer", "actor", "photo", "squirrel", "pubmed", "amazon_ratings"]:
    res[d] = parse((L / f"run_{d}.log").read_text(encoding="utf-8"))

out = {"gpu": res, "paper": PAPER, "nodes": NODES}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(out, indent=1))

print(f"{'dataset':15s} {'runs':>4s} {'ours mean':>10s} {'ours CI95':>10s} {'paper mean':>11s} {'paper CI95':>11s} {'diff':>7s}")
for d, r in res.items():
    mean = 100 * r["mean_test"]
    ci = "n/a" if r["ci"] is None else f"{r['ci']:.2f}"
    print(f"{d:15s} {len(r['test']):4d} {mean:10.2f} {ci:>10s} {PAPER[d][0]:11.2f} {PAPER[d][1]:11.2f} {mean - PAPER[d][0]:+7.2f}")
