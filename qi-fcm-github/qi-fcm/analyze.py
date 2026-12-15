"""Summary tables and Wilcoxon tests. Usage: python3 analyze.py RESULTS_DIR"""
import sys, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

RES = sys.argv[1]
d = pd.read_csv(os.path.join(RES, "results.csv"))
d["metric"] = np.where(d.type.isin(["synthetic", "mri"]), d.SA * 100, d.PRI)
ORDER = ["FCM", "DBM", "KFCM", "QI-FCM", "FCM_S1", "QI-FCM_S"]
CONDS = [("none", 0.0), ("gauss", 0.05), ("gauss", 0.1), ("s&p", 0.05)]
TYPES = ["synthetic", "mri", "nat-gray", "nat-color"]

# per (type, condition, method): mean and std over images (or over noise realizations for synthetic)
g = d.groupby(["type", "noise", "level", "method"]).metric
summary = pd.DataFrame({"mean": g.mean(), "std": g.std(), "n": g.size()}).reset_index()
summary.to_csv(os.path.join(RES, "summary.csv"), index=False)

# paired Wilcoxon signed-rank tests; unit = one image (scores averaged over its noise conditions),
# so the samples are independent (n = 15 MRI slices, 50 natural images). Synthetic: one image, not tested.
PAIRS = [("QI-FCM", "FCM"), ("QI-FCM", "KFCM"), ("QI-FCM_S", "FCM_S1"), ("QI-FCM", "DBM")]
tests = []
for t in ["mri", "nat-gray", "nat-color"]:
    x = d[d.type == t].pivot_table(index="image", columns="method", values="metric", aggfunc="mean")
    for a, b in PAIRS:
        diff = (x[a] - x[b]).dropna()
        nz = diff[diff != 0]
        p = wilcoxon(nz).pvalue if len(nz) >= 6 else np.nan
        tests.append(dict(type=t, A=a, B=b, n=len(diff), mean_diff=diff.mean(), median_diff=diff.median(),
                          A_better=int((diff > 0).sum()), B_better=int((diff < 0).sum()), p=p))
tests = pd.DataFrame(tests)
tests.to_csv(os.path.join(RES, "wilcoxon.csv"), index=False)

if __name__ == "__main__":
    pd.set_option("display.width", 200)
    for t in TYPES:
        s = summary[summary.type == t]
        tab = s.assign(cell=s["mean"].round(3).astype(str) + " ± " + s["std"].round(3).astype(str))
        tab = tab.pivot_table(index=["noise", "level"], columns="method", values="cell", aggfunc="first")
        print(f"\n== {t} (n per cell = {int(s.n.max())})\n", tab.reindex(columns=ORDER).to_string())
    print("\n== Wilcoxon signed-rank tests (A - B)\n", tests.round(4).to_string(index=False))
