"""Test-set metrics for ONE HueView configuration, without the six-way vote.
Writes only results/region_eval_<region>_<run_tag>_*.csv (plus the region's
own test LAB cache), never evaluate.py's metrics files.

    python -m ml_pipeline.src.hueview.eval_region nose_bridge --run-tag opt2
"""
import argparse

import pandas as pd
from sklearn.metrics import confusion_matrix

from .evaluate import (LABELS, TEST_CSV, TRAIN_CSV, hv_model_path, metric_row,
                       per_class_table, predict_hueview)
from .train import LABEL_COL, REGIONS, RESULT_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("region", choices=REGIONS)
    ap.add_argument("--run-tag", default="opt2")
    a = ap.parse_args()

    test = pd.read_csv(TEST_CSV).reset_index(drop=True)
    print(f"model: {hv_model_path(a.region, a.run_tag).name}  test images: {len(test)}")
    probs, _, ok = predict_hueview(test, pd.read_csv(TRAIN_CSV), a.region, a.run_tag)
    y_true = test[LABEL_COL].str.extract(r"(\d+)", expand=False).astype(int).to_numpy()
    y_pred = probs.argmax(1) + 1

    row = metric_row(f"{a.region}_{a.run_tag}", y_true, y_pred)
    print("\n" + "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in row.items()))
    print(f"unusable LAB rows (imputed): {(~ok).sum()}")
    per_class = per_class_table(y_true, y_pred)
    print("\nper class:\n" + per_class.round(4).to_string(index=False))
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=LABELS),
                      index=[f"true_SCC-{c}" for c in LABELS],
                      columns=[f"pred_SCC-{c}" for c in LABELS])
    print("\nconfusion:\n" + cm.to_string())

    # Own names (region + run_tag) so evaluate.py's metrics files are never touched.
    stem = RESULT_DIR / f"region_eval_{a.region}_{a.run_tag}"
    pd.DataFrame([row]).to_csv(f"{stem}_metrics.csv", index=False)
    per_class.to_csv(f"{stem}_perclass.csv", index=False)
    cm.to_csv(f"{stem}_confusion.csv")
    print(f"\nsaved -> {stem.name}_metrics.csv, _perclass.csv, _confusion.csv in {RESULT_DIR}")


if __name__ == "__main__":
    main()
