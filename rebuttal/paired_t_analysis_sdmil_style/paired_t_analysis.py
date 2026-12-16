"""Paired t analysis of the archived PSM-MIL split-level scores.
Requires scipy. Scores and differences are in percentage points.
"""
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from scipy.stats import t as student_t, ttest_rel

ROOT = Path(__file__).resolve().parent

def holm(pvalues):
    result = [0.0] * len(pvalues)
    running = 0.0
    for rank, index in enumerate(sorted(range(len(pvalues)), key=pvalues.__getitem__)):
        running = max(running, (len(pvalues) - rank) * pvalues[index])
        result[index] = min(1.0, running)
    return result

def analyze(filename, family, key_fields, left, right):
    groups = defaultdict(list)
    with (ROOT / filename).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            groups[tuple(row[k] for k in key_fields)].append(row)
    results = []
    for key, rows in groups.items():
        rows.sort(key=lambda r: int(r["split_id"]))
        if [int(r["split_id"]) for r in rows] != list(range(5)):
            raise ValueError(f"Unexpected split IDs: {key}")
        a = [float(r[left]) for r in rows]
        b = [float(r[right]) for r in rows]
        differences = [x-y for x,y in zip(a,b)]
        n = len(differences)
        avg = mean(differences)
        sd = stdev(differences)
        if sd == 0 or not all(math.isfinite(x) for x in a+b):
            raise ValueError(f"Non-finite or constant paired differences: {key}")
        statistic, p = ttest_rel(a, b, alternative="two-sided")
        margin = student_t.ppf(0.975, n-1) * sd / math.sqrt(n)
        results.append({
            "family": family, **dict(zip(key_fields, key)), "n_pairs": n,
            "df": n-1, "mean_difference_pp": avg, "sd_difference_pp": sd,
            "t": float(statistic), "p_two_sided": float(p),
            "p_holm_two_sided": None,
            "ci95_t_low_pp": avg-margin, "ci95_t_high_pp": avg+margin,
            "p_one_sided_greater_exploratory": float(student_t.sf(statistic,n-1)),
        })
    adjusted = holm([r["p_two_sided"] for r in results])
    for r,p in zip(results, adjusted):
        r["p_holm_two_sided"] = p
    out = ROOT / (family + "_paired_t.csv")
    with out.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print(f"{family}: {len(results)} comparisons, raw p<0.05: "
          f"{sum(r['p_two_sided']<0.05 for r in results)}, Holm p<0.05: "
          f"{sum(r['p_holm_two_sided']<0.05 for r in results)}")

if __name__ == "__main__":
    analyze("table1_fold_differences.csv", "table1",
            ["dataset","backbone","metric","fixed_baseline"],"psm_mil_pct","baseline_pct")
    analyze("table2_fold_differences.csv", "table2",
            ["dataset","metric","left_condition","right_condition"],"left_pct","right_pct")
