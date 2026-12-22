#!/usr/bin/env python3
"""Strict nested cross-validation of the selection-and-modeling pipeline: stratified 10-fold, 10 repeats (100 training folds).
In every training fold: ComBat by reconstruction protocol, prefilter |rho| 0.80, z-score, Stabl exactly as on all patients (03:
randomized LASSO w 0.5, random permutations, 50 runs x 1,000 subsamples), the five most stable features of the fold (the number of
features chosen on all patients by 03), elastic net tuned as the final model (models.tune_final: best of five Optuna runs, 100
trials, grouped 5-fold x 10). The model predicts the held-out fold.
Estimates: AUC of the pooled held-out predictions per repeat (mean, SD; 95% CI of the mean from 2,000 class-stratified patient
bootstrap samples). Reselection: number of training folds selecting each feature.
Folds are cached in results/nested_cv/, keyed to the data checksums and the settings. Fold records hold row positions only."""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import multiprocessing
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import common  # noqa: E402
import fast_stabl as fs  # noqa: E402
import models  # noqa: E402
import panel_size  # noqa: E402

OUT = common.RESULTS / "nested_cv"
SPLITS, REPEATS, SEED = 10, 10, 42
_D = {}


def init_worker(threads):
    import numba

    numba.set_num_threads(threads)
    _D["d"] = common.load()


def job(fold, train, test, runs, trials):
    d, y = _D["d"], _D["d"].y
    tr, te = common.combat(d.radiomics, d.batch, train, test)
    kept = common.prefilter(tr, correlation=0.80)
    X = common.standardize(tr[kept].to_numpy(float))
    real = np.vstack([fs.stabl_run(X, y[train], s, n_bootstraps=1000, sample_fraction=0.75, weakness=0.5)[0] for s in fs.run_seeds(runs)])
    stability = dict(zip(kept, real.mean(axis=0).tolist()))
    panel = panel_size.top_panel(stability, len(common.signature()))
    est, params, _, _ = models.tune_final(tr[panel].to_numpy(float), y[train], train, trials=trials)
    return {"fold": fold, "test": test.tolist(), "stability": stability, "panel": panel,
            "prob": est.predict_proba(te[panel].to_numpy(float)).tolist(), "params": params}


def summarize(records, y):
    records = sorted(records, key=lambda r: r["fold"])
    rng = np.random.default_rng(20260928)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    resamples = [np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(2000)]
    held_out = np.full((REPEATS, len(y)), np.nan)  # one complete held-out prediction vector per repeat
    for r in records:
        held_out[r["fold"] // SPLITS, r["test"]] = r["prob"]
    per_repeat = [float(roc_auc_score(y, row)) for row in held_out]
    mean_ci = np.quantile([np.mean([roc_auc_score(y[i], row[i]) for row in held_out]) for i in resamples], [0.025, 0.975]).tolist()
    signature = common.signature()
    counts = Counter(f for r in records for f in r["panel"])
    return {"folds": len(records), "features_per_fold": len(signature), "auc_mean": float(np.mean(per_repeat)), "auc_mean_ci": mean_ci,
            "auc_sd": float(np.std(per_repeat, ddof=1)), "per_repeat": per_repeat,
            "selection": {"folds_selecting_feature": dict(counts.most_common()),
                          "folds_with_whole_signature": sum(set(signature) <= set(r["panel"]) for r in records)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=common.STABL_RUNS)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ["NUMBA_NUM_THREADS"] = str(args.threads)  # the (spawned) workers size their numba pool from this variable
    y = common.load().y
    started = time.time()
    cache, stamp = OUT / "folds_10fold.json", OUT / "folds_10fold.sha256"
    design = "".join(line for line in (common.DATA / "SHA256SUMS").read_text().splitlines(True) if line.split()[-1] in ("cohort.csv", "radiomics.csv"))
    design += (f"stabl runs {args.runs}, {len(common.signature())} most stable features, elastic net tuned as the final model "
               f"(seeds {models.FINAL_SEEDS}, 5-fold x 10), optuna trials {args.trials}\n")
    if cache.exists() and stamp.exists() and stamp.read_text() != design:
        cache.unlink()  # folds of other data or settings
    records = json.loads(cache.read_text()) if cache.exists() else []
    stamp.write_text(design)
    done = {r["fold"] for r in records}
    folds = RepeatedStratifiedKFold(n_splits=SPLITS, n_repeats=REPEATS, random_state=SEED).split(np.zeros(len(y)), y)
    todo = [(k, tr, te) for k, (tr, te) in enumerate(folds) if k not in done]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"), initializer=init_worker, initargs=(args.threads,)) as pool:
        futures = [pool.submit(job, *t, args.runs, args.trials) for t in todo]
        for n, f in enumerate(as_completed(futures), 1):
            records.append(f.result())
            if n % 10 == 0 or n == len(futures):
                cache.write_text(json.dumps(sorted(records, key=lambda r: r["fold"])) + "\n")
                print(f"{len(records)}/{SPLITS * REPEATS} folds ({(time.time() - started) / 60:.1f} min)", flush=True)
    summary = {"design": f"stratified {SPLITS}-fold x {REPEATS} repeats (seed {SEED})", "stabl_runs": args.runs, "patients": int(len(y)),
               "events": int(y.sum()), **summarize(records, y)}
    (OUT / "summary_10fold.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"held-out AUC {summary['auc_mean']:.3f} (95% CI {summary['auc_mean_ci'][0]:.3f}-{summary['auc_mean_ci'][1]:.3f}); "
          f"whole signature in {summary['selection']['folds_with_whole_signature']} of {summary['folds']} folds")


if __name__ == "__main__":
    main()
