#!/usr/bin/env python3
"""Table 2 (specification of the signature model, k-rad), Supplementary Table 4 (rule-out/rule-in risk groups in the study cohort and
in the left-out patients of the nested bootstrap) and the numbers reported in the manuscript text (results/key_numbers.json)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import common  # noqa: E402

R = common.RESULTS
OUT = R / "tables"


def load(path):
    return json.loads((R / path).read_text())


def read(path, index):
    return pd.read_csv(R / path, float_precision="round_trip").set_index(index)


def pct(x):
    return f"{100 * x:.1f}%"


def count(k, n):
    """k (percentage of n); without percentage for fewer than 50 patients."""
    return f"{k} ({pct(k / n)})" if n >= 50 else f"{k} of {n}"


def median_interval(s):
    return f"{100 * s['median']:.1f}% ({100 * s['ci'][0]:.1f}–{100 * s['ci'][1]:.1f})"


def threshold_interval(s):
    return f"{s['median']:.3f} ({s['ci'][0]:.3f}–{s['ci'][1]:.3f})"


def specification_table(spec, cal):
    """Table 2."""
    rows = [("Intercept", f"{spec['intercept']:.6f}", "-", "-")]
    rows += [(f, f"{c:.6f}", f"{m:.6g}", f"{s:.6g}") for f, c, m, s in zip(spec["signature"], spec["coefficients"], spec["predictor_mean"], spec["predictor_sd"])]
    low, high = cal["optimism_corrected_slope_ci"]
    rows += [("Calibration intercept (study cohort)", f"{round(cal['intercept'], 3) + 0.0:.3f}", "-", "-"),  # + 0.0: no "-0.000"
             ("Calibration slope (study cohort)", f"{cal['slope']:.3f}", "-", "-"),
             ("Calibration slope (bootstrap optimism-corrected)", f"{cal['optimism_corrected_slope']:.3f} ({low:.3f}–{high:.3f})", "-", "-")]
    return pd.DataFrame(rows, columns=["Term", "Coefficient", "Predictor mean", "Predictor SD"])


def risk_group_table(boot, nested):
    """Supplementary Table 4: the three risk groups in the study cohort (final model) and in the patients left out of the bootstrap
    samples (model refitted and thresholds re-chosen in each sample): thresholds, share of the patients, CR-POPF rate, and share of all
    CR-POPF (low-risk group: fistulas missed by the rule-out threshold; high-risk group: fistulas captured by the rule-in threshold)."""
    low, high = boot["thresholds"]["Rule-out"], boot["thresholds"]["Rule-in"]
    strata, left, rechosen = boot["risk_groups"], nested["left_out_groups"], nested["rechosen_thresholds"]
    n, e = sum(s["n"] for s in strata), sum(s["events"] for s in strata)
    groups = ("low", "intermediate", "high")
    rows = [(f"Study cohort ({n} patients)", "", "", ""),
            ("Patients, n (%)", *[count(s["n"], n) for s in strata]),
            ("CR-POPF, n (% of the group)", *[count(s["events"], s["n"]) for s in strata]),
            ("Share of all CR-POPF", *[pct(s["events"] / e) for s in strata]),
            ("Left-out patients, median (95% interval)", "", "", ""),
            ("Threshold re-chosen in each sample", threshold_interval(rechosen["Rule-out"]), "", threshold_interval(rechosen["Rule-in"])),
            ("Patients", *[median_interval(left[g]["share"]) for g in groups]),
            ("CR-POPF rate in the group", *[median_interval(left[g]["rate"]) for g in groups]),
            ("Share of all CR-POPF", *[median_interval(left[g]["share_of_cr_popf"]) for g in groups])]
    return pd.DataFrame(rows, columns=["Risk group", f"Low risk, probability <{low:.4f}", "Intermediate risk", f"High risk, probability ≥{high:.4f}"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = common.load()
    spec, final, sel = common.final_model(), load("final_model/summary.json"), load("feature_selection/summary.json")
    boot, nested, thresholds = load("bootstrap_validation/summary.json"), load("nested_cv/summary_10fold.json"), load("nested_thresholds/summary.json")
    families = read("model_families/summary.csv", "model")
    clinical, corrected = read("clinical_comparison/apparent_metrics.csv", "model"), read("clinical_comparison/bootstrap_632plus.csv", "model")
    delong = read("clinical_comparison/delong_apparent.csv", "alternative")
    specification_table(spec, boot["calibration"]).to_csv(OUT / "table2.csv", index=False)
    risk_group_table(boot, thresholds).to_csv(OUT / "supplementary_table4.csv", index=False)

    harmonized = common.harmonize_all(d.radiomics, d.batch)
    variable = common.prefilter(harmonized, correlation=np.inf)  # missingness and variance steps only
    candidates = common.prefilter(harmonized, correlation=0.80)
    assert len(candidates) == sel["after_prefilter"]
    volume = d.radiomics["original_shape_VoxelVolume"] / 1000.0
    names = common.display()
    grades = d.cohort.popf_grade.value_counts()
    key = {
        "cohort": {"patients": int(len(d.y)), "cr_popf": int(d.y.sum()), "grade_b": int(grades["B"]), "grade_c": int(grades["C"])},
        "head_isthmus_volume_ml": {"median": float(volume.median()), "q1": float(volume.quantile(.25)), "q3": float(volume.quantile(.75))},
        "features": {"extracted": sel["extracted"] + sum(common.excluded_image_types().values()), "excluded_image_types": common.excluded_image_types(),
                     "after_technical_exclusion": sel["extracted"], "removed_low_variance": sel["extracted"] - len(variable),
                     "removed_correlated": len(variable) - len(candidates), "candidates": len(candidates),
                     "candidates_by_class": {c: sum(f.split("_")[1] == c for f in candidates) for c in ("firstorder", "shape", "glcm", "glrlm", "glszm", "gldm", "ngtdm")},
                     "candidates_by_image_type": {t: sum(common.family(f) == t for f in candidates) for t in ("Original", "LoG-filtered", "Wavelet-filtered")},
                     "stabl_runs": sel["stabl_runs"], "inner_cross_validated_auc_by_number_of_features": sel["inner_cv"]["inner_auc"],
                     "signature": sel["signature"]},
        "model": {"name": common.model_name(), "C": spec["C"], "l1_ratio": spec["l1_ratio"], "auc": final["apparent_auc"], "auc_ci": final["apparent_auc_ci"],
                  "optimism_corrected_auc": boot["auc_632plus"]["auc"], "optimism_corrected_auc_ci": boot["auc_632plus"]["ci"], "calibration": boot["calibration"]},
        "nested_cross_validation": {k: nested[k] for k in ("design", "features_per_fold", "auc_mean", "auc_mean_ci")}
                                   | {"folds_selecting_feature": {f: nested["selection"]["folds_selecting_feature"][f] for f in sel["signature"]},
                                      "folds_with_whole_signature": nested["selection"]["folds_with_whole_signature"],
                                      "most_folds_selecting_another_feature": max(c for f, c in nested["selection"]["folds_selecting_feature"].items()
                                                                                  if f not in sel["signature"])},
        "model_families_optimism_corrected_auc": {m: [float(r.auc_632plus), float(r.ci_low), float(r.ci_high)] for m, r in families.iterrows()},
        "clinical_comparison": {names[m]: {"auc": [float(r.auc_apparent), float(r.ci_low), float(r.ci_high)],
                                           "delong_p_vs_signature_model": float(delong.loc[m, "p_value"]) if m in delong.index else None,
                                           "optimism_corrected_auc": [float(corrected.loc[m, c]) for c in ("auc_632plus", "ci_low", "ci_high")]}
                                for m, r in clinical.iterrows()},
        "risk_groups": {"thresholds": boot["thresholds"], "study_cohort": [{k: s[k] for k in ("group", "n", "events")} for s in boot["risk_groups"]],
                        "left_out_patients": {k: thresholds[k] for k in ("samples", "rechosen_thresholds", "left_out_groups")}},
    }
    (R / "key_numbers.json").write_text(json.dumps(key, indent=2, default=float) + "\n")
    print(pd.read_csv(OUT / "table2.csv").to_string(index=False))
    print(pd.read_csv(OUT / "supplementary_table4.csv", keep_default_na=False).to_string(index=False))


if __name__ == "__main__":
    main()
