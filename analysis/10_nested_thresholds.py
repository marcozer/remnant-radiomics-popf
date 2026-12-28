#!/usr/bin/env python3
"""Nested bootstrap validation of the rule-out and rule-in thresholds (Supplementary Table 4), on the bootstrap samples of 06.
In every sample, ComBat and the elastic net are refitted in bag with the hyperparameters that 06 tuned in that sample; the
thresholds are re-chosen by the rule of 06 (highest Matthews correlation coefficient with sensitivity >= 90% or specificity >= 90%)
on the pooled out-of-bag predictions of 500 inner class-stratified bootstrap refits of the in-bag patients; model and thresholds are
then applied unchanged to the patients left out of the sample.
Per risk group: share of the patients, CR-POPF rate and share of all CR-POPF (median and 95% interval over the samples)."""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import common  # noqa: E402
import models  # noqa: E402

OUT = common.RESULTS / "nested_thresholds"
STRATEGIES = ("Rule-out", "Rule-in")
GROUPS = ("low", "intermediate", "high")
INNER_SEED, INNER = 20260923, 500
_D = {}


def init_worker():
    import numba

    numba.set_num_threads(1)
    _D["d"] = common.load()
    _D["signature"] = common.signature()


def job(b, in_bag, oob, C, l1_ratio):
    d, signature = _D["d"], _D["signature"]
    tr, te = common.combat(d.radiomics, d.batch, in_bag, oob)
    tr, te = tr[signature].to_numpy(float), te[signature].to_numpy(float)
    yin, yoob = d.y[in_bag], d.y[oob]
    p_oob = models.fit_en(tr, yin, C, l1_ratio).predict_proba(te)
    rng = np.random.default_rng(np.random.SeedSequence([INNER_SEED, b]))
    inner_y, inner_p = [], []
    for _ in range(INNER):
        s, _ = models.stratified_bootstrap_indices(yin, rng)
        model = models.fit_en(tr[s], yin[s], C, l1_ratio)
        unseen = np.flatnonzero(~np.isin(in_bag, in_bag[s]))  # in-bag patients with no copy in the inner sample, once each
        unseen = unseen[np.unique(in_bag[unseen], return_index=True)[1]]
        inner_y.append(yin[unseen])
        inner_p.append(model.predict_proba(tr[unseen]))
    thresholds = models.rule_thresholds(np.concatenate(inner_y), np.concatenate(inner_p))
    groups = models.risk_groups(p_oob, *thresholds)
    row = {"replicate": b, "n_oob": len(oob), "events_oob": int(yoob.sum()), **{f"{s}_threshold": float(t) for s, t in zip(STRATEGIES, thresholds)}}
    for k, g in enumerate(GROUPS):
        row[f"{g}_n"], row[f"{g}_events"] = int((groups == k).sum()), int(yoob[groups == k].sum())
    return row


def summary(values):
    v = pd.Series(values, dtype=float).dropna()
    return {"median": float(v.median()), "ci": [float(v.quantile(0.025)), float(v.quantile(0.975))], "mean": float(v.mean()), "samples": int(len(v))}


def summarize(g):
    """Per risk group in the left-out patients: share of the patients, CR-POPF rate, and share of all CR-POPF (low-risk group: fistulas
    missed by the rule-out threshold; high-risk group: fistulas captured by the rule-in threshold)."""
    return {"samples": int(len(g)), "inner_samples": INNER, "left_out_patients": {"n": summary(g.n_oob), "events": summary(g.events_oob)},
            "rechosen_thresholds": {s: summary(g[f"{s}_threshold"]) for s in STRATEGIES},
            "left_out_groups": {k: {"share": summary(g[f"{k}_n"] / g.n_oob), "rate": summary(g[f"{k}_events"] / g[f"{k}_n"].where(g[f"{k}_n"] > 0)),
                                    "share_of_cr_popf": summary(g[f"{k}_events"] / g.events_oob)} for k in GROUPS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    y = common.load().y
    tuned = pd.read_csv(common.RESULTS / "bootstrap_validation/replicates.csv", float_precision="round_trip").set_index("replicate").sort_index()
    samples = models.paired_samples(y, len(tuned), models.BOOTSTRAP_SEED)
    assert [a for a, _, _ in samples] == tuned.attempt.tolist(), "bootstrap samples differ from 06"
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as pool:
        rows = list(pool.map(job, range(len(samples)), [s[1] for s in samples], [s[2] for s in samples], tuned.C.tolist(), tuned.l1_ratio.tolist(),
                             chunksize=10))
    reps = pd.DataFrame(rows)
    reps.to_csv(OUT / "replicates.csv", index=False)
    out = summarize(reps)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))
    print(f"{(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
