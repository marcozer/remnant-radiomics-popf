<h1 align="center">5-rad: CT radiomics of the future pancreatic remnant</h1>

<p align="center">
  <b>Oral Poster Presentation (EP02D-117) at the <a href="https://www.ihpbacongress.org/">17th IHPBA World Congress</a></b><br>
  Singapore, 28–31 October 2026
</p>

<p align="center">
  <img src="docs/visual_abstract.png" width="100%" alt="Visual abstract. 5-rad is a CT signature of five features of the future pancreatic remnant, selected with Stabl from 1,316. In 251 patients, 50 had a CR-POPF (19.9%). The AUC was 0.761 after optimism correction and 0.745 in strict nested cross-validation, against about 0.53 for two published scores. CR-POPF occurred in 1 of 83 low-risk, 32 of 134 intermediate-risk and 17 of 34 high-risk patients. External validation is required before clinical use.">
</p>

<p align="center">
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#how-it-works">How it works</a> &nbsp;·&nbsp;
  <a href="#repository">Repository</a> &nbsp;·&nbsp;
  <a href="#run-the-analyses">Run the analyses</a> &nbsp;·&nbsp;
  <a href="#data-and-license">Data and license</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

## The study in brief

Clinically relevant postoperative pancreatic fistula (CR-POPF, ISGPS grade B or C) is the leading source of morbidity after distal
pancreatectomy, and existing risk scores have performed inconsistently in external cohorts. 5-rad estimates this risk **before
surgery**, from five radiomic features of the part of the pancreas that will stay in place (head and isthmus), measured on the
preoperative CT.

The model was developed and internally validated in 251 patients operated on from 2019 through 2025 at Beaujon Hospital (AP-HP,
Clichy, France); 50 of them (19.9%) had a CR-POPF.

This repository holds the code, the radiomic features and the results of the study *Preoperative Prediction of Postoperative
Pancreatic Fistula After Distal Pancreatectomy Using a Sparse Radiomic Signature of the Pancreatic Remnant*. Every step is
described in [PIPELINE.md](PIPELINE.md).

## Results

| Model | AUC | 95% CI |
|---|:---:|:---:|
| **5-rad, strict nested cross-validation** | **0.745** | **0.677–0.806** |
| 5-rad, optimism-corrected (bootstrap .632+) | 0.761 | 0.678–0.816 |
| D-FRS, published preoperative score | 0.530 | 0.444–0.615 |
| DISPAIR-FRS 2025, published score | 0.536 | 0.447–0.620 |

The AUC of 5-rad was 0.782 in the study cohort. In the nested cross-validation, the features were selected again in every training
fold (five per fold): the same five came out in 94 of the 100 folds. Adding the predictors of either published score to 5-rad did
not significantly improve discrimination.

Two probability thresholds define three risk groups:

| Risk group | Patients | CR-POPF, study cohort | CR-POPF, left-out patients<br>median (95% interval) |
|---|:---:|:---:|:---:|
| Low | 83 | 1 of 83 (1.2%) | 3.1% (0.0–13.7) |
| Intermediate | 134 | 32 of 134 (23.9%) | 23.1% (15.0–31.4) |
| High | 34 | 17 of 34 | 47.1% (14.3–100.0) |

Left-out patients: the model was refitted and the thresholds chosen again in each of 2,000 bootstrap samples, then applied to the
patients left out of that sample.

> [!IMPORTANT]
> 5-rad has only been validated internally, in a single center. External validation is required before clinical use.

## How it works

1. **Delineate the future remnant.** The pancreas is segmented on the preoperative portal venous CT with
   [TotalSegmentator](https://github.com/wasserth/TotalSegmentator); two radiologists review the mask and delimit the head and isthmus.
2. **Extract the features.** [PyRadiomics](https://github.com/AIM-Harvard/pyradiomics) gives 1,316 features; 758 remain after
   technical exclusion. ComBat harmonizes them across reconstruction protocols, except the shape features.
3. **Select five.** A filter that ignores the outcome keeps 84 features. **[Stabl](https://github.com/gregbellan/Stabl)** ranks
   them by stability, and an inner cross-validation sets their number to five.
4. **Predict and validate.** The five features enter an elastic-net logistic regression, validated by bootstrap .632+ and strict
   nested cross-validation, and compared with the D-FRS and the DISPAIR-FRS.

## Repository

| Path | Content |
|---|---|
| [`PIPELINE.md`](PIPELINE.md) | step-by-step methods, all results, data dictionary, script-to-manuscript mapping |
| [`analysis/`](analysis) | one script per analysis (`01` to `12`), run in order by `run_all.sh` |
| [`src/`](src) | ComBat harmonization, prefilter, Stabl, elastic net, bootstrap, calibration, DeLong test, thresholds |
| [`results/`](results) | tables, figures, `key_numbers.json` and the outputs of each analysis |
| [`data/`](data) | radiomic features and scanner metadata, one row per patient with random identifiers; no clinical data |
| [`extraction/`](extraction) | PyRadiomics settings and feature-extraction scripts (need the CT images, not shared) |
| `Dockerfile`, `requirements.txt`, `requirements-lock.txt` | analysis environment (Python 3.12) |

## Run the analyses

```sh
pip install -r requirements.txt
sh run_all.sh          # several hours; WORKERS and BOOTSTRAPS can be set
```

The scripts need two clinical files that are not public (`data/cohort.csv` and `data/clinical.csv`) and stop with a message without
them. The outputs of the original run are in [`results/`](results).

## Data and license

**Not public**, because of institutional data-protection constraints: the outcome and the clinical variables of each patient, and
the CT images. Figure 5 of the article and the cross-validation folds are left out too, because they carry patient-level outcomes.

**Public:** the radiomic features and scanner metadata, under random identifiers, without names, hospital identifiers or dates. The
3D view of the visual abstract is a surface rendering of one de-identified segmentation.

**License.** Code: MIT License (`src/stabl_official.py`, which holds code copied from Stabl: Clear BSD License, notice in the file). Radiomic features,
scanner metadata and results: from AP-HP patients, shared to document the published analyses; any other use requires the agreement
of the authors and of AP-HP.

## Citation

The reference of the article will be added on publication. Until then, please cite this repository ([`CITATION.cff`](CITATION.cff)).

Feature selection uses Stabl: Hédou J, Marić I, Bellan G, et al. Discovery of sparse, reliable omic biomarkers with Stabl.
*Nat Biotechnol* 2024;42:1581–1593. [doi:10.1038/s41587-023-02033-x](https://doi.org/10.1038/s41587-023-02033-x) · code:
[gregbellan/Stabl](https://github.com/gregbellan/Stabl)
