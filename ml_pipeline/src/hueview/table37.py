"""
Table 37 (exploratory): Baseline vs the final vote and each of the six
configurations, full test set. McNemar mid-p (accuracy) and paired stratified
bootstrap BCa (Macro P / R / F1), Bonferroni alpha = 0.05 / 7.
Delta = configuration - Baseline.

Run from HueView-tool/:
    python ml_pipeline/src/hueview/table37.py
"""
import numpy as np
import pandas as pd

from ml_pipeline.src.hueview import significance as sig

CONFIGS = ["final", "full_face", "jawline", "left_cheek", "right_cheek", "forehead", "nose_bridge"]
OUT_CSV = sig.OUT_DIR / "table37_baseline_vs_all.csv"


def main():
    rec = pd.read_csv(sig.RECORD_CSV)
    cols = ["SCC_ground_truth", "baseline_pred"] + [f"hv_{c}" for c in CONFIGS]
    assert len(rec) == 4488, f"expected 4,488 test images, got {len(rec)}"
    assert rec[cols].isin(range(1, sig.N_CLASSES + 1)).all().all(), "missing or invalid labels"

    sig.FAMILY_SIZE["T37"] = len(CONFIGS)
    rng = np.random.default_rng(42)
    y, base = rec["SCC_ground_truth"].to_numpy(), rec["baseline_pred"].to_numpy()
    rows = []
    for c in CONFIGS:
        name = sig.REGION_NAME.get(c, "Final vote")
        r, _, _ = sig.compare(y, base, rec[f"hv_{c}"].to_numpy(), "T37", 10000, rng,
                              "Baseline", name, "Full test set", None)
        rows += r
    df = pd.DataFrame(rows)
    sig.OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    for _, r in df.iterrows():
        print(f"{r['b']:<12} {sig.PRETTY[r['metric']]:<16} base {100 * r['score_a']:6.2f}  "
              f"config {100 * r['score_b']:6.2f}  delta {100 * r['observed_diff']:+6.2f}  "
              f"{sig.stat_cell(r):<34} {sig.decision_text(r):<15} {r['favours']}"
              + (f"  ({r['statistic']})" if r["metric"] == "accuracy" else ""))
    print(f"\nalpha = 0.05/7 = {0.05 / 7:.5f}; wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
