#!/usr/bin/env python3
"""Bootstrap validation of the signature (k-rad) in 2,000 class-stratified bootstrap samples. In every sample, ComBat, scaling
and the tuning of the elastic net are refitted on the in-bag patients exactly as for the final model (models.tune_final: best of
five Optuna runs, 100 trials each, patient-grouped 5-fold CV x 10); the signature features are fixed.
Per sample: .632+ AUC, .632+-weighted in-bag/out-of-bag ROC curve and calibration-slope optimism (Harrell).
Rule-out and rule-in thresholds: chosen on the out-of-bag predictions pooled over the samples (each patient predicted only by
models that did not see it), highest Matthews correlation coefficient with sensitivity >= 90% (rule-out) or specificity >= 90%
(rule-in). The risk groups apply these thresholds to the final model."""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import common  # noqa: E402
import models  # noqa: E402

OUT = common.RESULTS / "bootstrap_validation"
STRATEGIES = ("Rule-out", "Rule-in")
_D = {}


def init_worker():
    import numba

    numba.set_num_threads(1)
    _D["d"] = common.load()


def job(b, attempt, in_bag, oob, trials):
    d = _D["d"]
    y = d.y
    h = common.Harmonizer()
    tr = h.fit_transform(d.radiomics.iloc[in_bag], d.batch[in_bag])[common.signature()].to_numpy(float)
    te = h.transform(d.radiomics.iloc[oob], d.batch[oob])[common.signature()].to_numpy(float)
    full = h.transform(d.radiomics, d.batch)[common.signature()].to_numpy(float)
    est, params, _, _ = models.tune_final(tr, y[in_bag], in_bag, trials=trials)
    p_in, p_oob, p_full = est.predict_proba(tr), est.predict_proba(te), est.predict_proba(full)
    r = models.auc_632plus(y[in_bag], p_in, y[oob], p_oob)
    row = {"replicate": b, "attempt": attempt, "n_oob": len(oob), "events_oob": int(y[oob].sum()), "C": params["C"], "l1_ratio": params["l1_ratio"], **r,
           "slope_in_bag": models.calibration_parameters(y[in_bag], p_in)[1], "slope_original": models.calibration_parameters(y, p_full)[1]}
    return row, models.weighted_roc(y[in_bag], p_in, y[oob], p_oob, r["weight_632plus"]), (oob, p_oob)


def interval(values):
    values = pd.Series(values).dropna()
    return [float(values.quantile(0.025)), float(values.quantile(0.975))]


def summarize(y, p, reps, roc, pooled):
    """y, p: outcome and probabilities of the final model; reps: one row per sample; roc: mean weighted ROC curve; pooled: (sample,
    left-out patients, their predictions)."""
    area = float(np.trapz(roc.tpr, roc.fpr))
    summary = {"auc_632plus": {"auc": float(reps.auc_632plus.mean()), "ci": interval(reps.auc_632plus), "mean_oob_auc": float(reps.auc_oob.mean()),
                               "mean_in_bag_auc": float(reps.auc_in_bag.mean()), "weighted_roc_area": area}}
    assert abs(area - reps.auc_632plus.mean()) < 2e-4
    intercept, slope = models.calibration_parameters(y, p)
    corrected = slope - (reps.slope_in_bag - reps.slope_original)
    summary["calibration"] = {"intercept": intercept, "slope": slope, "optimism_corrected_slope": float(corrected.mean()),
                              "optimism_corrected_slope_ci": interval(corrected)}
    pooled = sorted(pooled, key=lambda item: item[0])
    y_pool = np.concatenate([y[oob] for _, oob, _ in pooled])
    p_pool = np.concatenate([p_oob for _, _, p_oob in pooled])
    thresholds = models.rule_thresholds(y_pool, p_pool)
    summary["thresholds"] = dict(zip(STRATEGIES, thresholds.tolist()))
    summary["threshold_derivation"] = {"out_of_bag_predictions": int(len(p_pool)),
                                       **{s: models.threshold_metrics(y_pool, p_pool, t) for s, t in zip(STRATEGIES, thresholds)}}
    groups = models.risk_groups(p, *thresholds)
    summary["risk_groups"] = [{"group": label, "n": int((groups == k).sum()), "events": int(y[groups == k].sum()),
                               "p_min": float(p[groups == k].min()), "p_max": float(p[groups == k].max())}
                              for k, label in enumerate(("Low", "Intermediate", "High"))]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstraps", type=int, default=2000)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    d = common.load()
    samples = models.paired_samples(d.y, args.bootstraps, models.BOOTSTRAP_SEED)
    started, rows, curve_sum, pooled = time.time(), [], np.zeros_like(models.FPR_GRID), []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as pool:
        futures = [pool.submit(job, b, attempt, ib, ob, args.trials) for b, (attempt, ib, ob) in enumerate(samples)]
        for n, f in enumerate(as_completed(futures), 1):
            row, curve, (oob, p_oob) = f.result()
            rows.append(row)
            curve_sum += curve
            pooled.append((row["replicate"], oob, p_oob))
            if n % 250 == 0:
                print(f"{n}/{len(futures)} bootstraps ({(time.time() - started) / 60:.1f} min)", flush=True)
    reps = pd.DataFrame(rows).sort_values("replicate")
    reps.to_csv(OUT / "replicates.csv", index=False)
    roc = pd.DataFrame({"fpr": np.r_[0.0, models.FPR_GRID], "tpr": np.r_[0.0, curve_sum / len(samples)]})
    roc.to_csv(OUT / "weighted_roc.csv", index=False)
    summary = {"patients": int(len(d.y)), "events": int(d.y.sum()), "bootstraps": args.bootstraps, "optuna_trials": args.trials,
               **summarize(d.y, common.final_predictions(d), reps, roc, pooled)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
