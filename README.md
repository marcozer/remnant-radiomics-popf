# 5-rad: CT radiomics of the future pancreatic remnant and CR-POPF after distal pancreatectomy

Code, radiomic features and results of the study *Preoperative Prediction of Postoperative Pancreatic Fistula After Distal
Pancreatectomy Using a Sparse Radiomic Signature of the Pancreatic Remnant* (Beaujon Hospital, AP-HP, Clichy, France).

## Aim

To test whether radiomic features of the future pancreatic remnant (head and isthmus) on preoperative portal venous-phase CT
predict a clinically relevant postoperative pancreatic fistula (ISGPS 2016 grade B or C) after distal pancreatectomy, and to
compare the resulting model (5-rad: five features in an elastic-net logistic regression) with the published preoperative
D-FRS and DISPAIR-FRS. Single center, 251 patients, 50 CR-POPF; internal validation only (bootstrap .632+ and strict nested
cross-validation). The full description of every step is in [PIPELINE.md](PIPELINE.md).

## Main results

In 251 patients with 50 CR-POPF (19.9%), the AUC of 5-rad was 0.782 in the study cohort, 0.761 after optimism correction
(bootstrap .632+, 95% CI 0.678–0.816) and 0.745 in strict nested cross-validation (95% CI 0.677–0.806; feature selection
repeated in every training fold, five features per fold). The AUCs of the published D-FRS and DISPAIR-FRS were 0.530 and
0.536. All results are in [PIPELINE.md](PIPELINE.md#main-results).

## Repository

| Path | Content |
|---|---|
| `data/` | radiomic features and scanner metadata, one row per patient with random identifiers, and flow-chart counts; no clinical data, no images |
| `extraction/` | PyRadiomics settings and the feature-extraction scripts (need the CT images, not shared) |
| `src/` | ComBat harmonization, prefilter, Stabl, elastic net, bootstrap, calibration, DeLong test, thresholds |
| `analysis/` | one script per analysis (`01` to `12`), run in order by `run_all.sh` |
| `results/` | tables, figures, `key_numbers.json` and the outputs of each analysis reported in the manuscript |
| `Dockerfile`, `requirements.txt`, `requirements-lock.txt` | analysis environment (Python 3.12) |
| `PIPELINE.md` | step-by-step description of the methods, the data dictionary and the script-to-manuscript mapping |
| `CITATION.cff`, `LICENSE` | citation, license |

## Reproduce

```sh
pip install -r requirements.txt
./run_all.sh          # several hours; WORKERS and BOOTSTRAPS can be set
```

The scripts need the clinical data (`data/cohort.csv` and `data/clinical.csv`), which are not public, and stop with a message without
them. The outputs of the original run are in `results/`. With the clinical data, `python3 analysis/11_figures.py` and
`python3 analysis/12_tables.py` rebuild the figures and tables from these stored outputs.

## Data and license

The clinical data (outcome and clinical variables of each patient) are not public, because of institutional data-protection
constraints. The radiomic features and scanner metadata carry random identifiers; no names, hospital identifiers, dates or images
are included.

Code: MIT License (`src/stabl_official.py`: Clear BSD, notice in the file). Radiomic features, scanner metadata and results: from
AP-HP patients, shared to document the published analyses; any other use requires the agreement of the authors and of AP-HP.
Please cite the study (`CITATION.cff`).
