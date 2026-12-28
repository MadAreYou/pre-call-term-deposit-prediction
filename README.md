# Pre-Call Term Deposit Prediction

**Neural-network classification, class imbalance and subgroup performance in bank marketing**

Juraj Madzunkov · MSc Human-Centred Artificial Intelligence · TU Dublin · 2026

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/) [![scikit--learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/) [![Dataset](https://img.shields.io/badge/UCI-Bank%20Marketing-006B8F)](https://doi.org/10.24432/C5K306)

## Overview

Can a bank predict whether a customer will subscribe to a term deposit **before** making a marketing call? This project investigates how much predictive value remains when features unavailable at decision time are excluded, then evaluates the reliability of a neural network across classes and housing-loan groups.

The original study compared eight neural-network architectures, investigated training parameters and ran a 24-configuration grid search. A small dense neural network reached 89.30% accuracy on a reserved test set, but identified just 18.48% of positive cases. Its performance also differed considerably between the two housing-loan groups.

![Held-out test results: accuracy, majority baseline, recall and subgroup disparity](figures/test-performance.svg)

## Research design

| Stage | Approach |
| --- | --- |
| Dataset | 27,126 records from a student-specific, label-encoded subset of UCI Bank Marketing |
| Prediction time | Before a call in the current campaign |
| Feature selection | 11 customer and previous-campaign features available at prediction time |
| Data partitions | Stratified 67% train / 16.5% validation / 16.5% test; seed 1 |
| Preprocessing | StandardScaler fitted to training data for four numerical features; supplied categorical codes retained |
| Architecture exploration | Eight dense ReLU networks from 3 to 64 hidden units, including deeper variants |
| Parameter investigation | Eight batch sizes, three optimizers, L2 regularization and dropout |
| Grid search | Four batch sizes × two optimizers × three epoch counts = 24 configurations |
| Final evaluation | Reserved test set, per-class confusion matrix and housing-loan subgroup metrics |

### Why pre-call features matter

The model uses age, job, marital status, education, credit default, balance, housing loan, personal loan, days since previous contact, previous contacts and previous campaign outcome. The current campaign's contact channel, day, month, contact count and call duration were excluded to match the intended decision time. In particular, call duration is known only after a call has taken place.

## Model exploration

![Architecture comparison: validation loss and positive-class recall](figures/model-comparison.svg)

Model 3, with one hidden layer of 16 ReLU neurons, offered the lowest observed final validation loss among the eight architectures and was smaller than the comparable deeper and wider networks. Model 6 had the highest validation accuracy and Model 7 found the most positive cases at a greater false-positive cost.

The grid search used Adam and SGD, batch sizes 8, 16, 32 and 64, and 40, 80 and 120 epochs. Adam (batch 16, 80 epochs) achieved the lowest observed grid validation loss (0.3256). The SGD configuration (batch 8, 80 epochs) was selected because its grid run identified 14 more positive validation cases with three additional false positives, at a higher loss. Repeating the selected configuration produced less favourable validation results, so the improvement was uncertain.

**Final configuration**

`11 inputs → Dense(16, ReLU) → Dense(1, sigmoid)`

Binary cross-entropy · Glorot uniform initialisation · SGD (learning rate 0.01) · batch size 8 · 80 epochs · threshold 0.5

![Original final run: training and validation binary cross-entropy over 80 epochs](figures/learning-curves.svg)

The training and validation losses remain fairly close. The validation curve fluctuates, and the final run did not clearly outperform the earlier Adam configuration.

## Held-out test evaluation

These are the **recorded results of the original study**, evaluated on 4,476 reserved records, including 525 positive cases.

| Metric | Value |
| --- | ---: |
| Majority-class baseline accuracy | 88.27% |
| Final model accuracy | 89.30% |
| Accuracy gain | 1.03 percentage points |
| Binary cross-entropy | 0.3205 |
| Positive-class precision | 65.54% |
| Positive-class recall | 18.48% |
| Negative-class recall | 98.71% |

| Actual / predicted | Class 0 | Class 1 |
| --- | ---: | ---: |
| Class 0 | 3,900 true negatives | 51 false positives |
| Class 1 | 428 false negatives | 97 true positives |

### Housing-loan subgroup analysis

| Metric | Housing code 0 | Housing code 1 |
| --- | ---: | ---: |
| Sample size | 1,964 | 2,512 |
| Positive cases | 331 | 194 |
| Positive prevalence | 16.85% | 7.72% |
| Accuracy | 85.44% | 92.32% |
| Positive-class recall | 25.68% | 6.19% |
| Positive-class precision | 68.00% | 52.17% |

The recall gap is 19.49 percentage points. The group with the higher accuracy had the lower positive-class recall and lower positive prevalence. This is a descriptive performance disparity at the evaluated threshold; its cause has not been established. The original notebook did not establish which supplied housing code corresponded to a housing loan, so the original code labels are retained.

## Conclusions and limitations

The model offers some ability to identify likely positive cases, but at the observed threshold it misses 81.52% of them. I would not use it as the sole basis for excluding or deprioritising customers. Any operational use would require threshold selection against defined business costs and further subgroup evaluation.

- The original experiment preserved the natural class imbalance. Class weighting and resampling were not evaluated.
- The supplied categorical codes were treated numerically, which can introduce artificial ordering.
- The final model was assessed at threshold 0.5, and the original work did not include a logistic-regression baseline.
- Repeated runs with the same seed showed some variation. Small differences between one-off experiments need cautious interpretation.
- The dataset has no customer identifier for ensuring repeated contacts with the same customer remain in one partition. The observed performance is limited to the provided data and evaluation setup.
- A subgroup recall gap does not by itself establish the cause of the disparity or the real-world effects of a calling policy.

## Explore the project

- [Analysis notebook](analysis.ipynb) presents the recorded results with independently recomputed metrics.
- [Assessment results](results/assessment_results.json) contains aggregate experiment results and the final training history.
- [Public-data experiment](run_experiment.py) implements a portable version on the original public UCI dataset, with a majority baseline, logistic regression and the selected neural-network configuration.
- [Figure generation](scripts/build_figures.py) recreates the three charts from the recorded aggregate results.

## Run the public-data experiment

The original assessment used a college-assigned subset and college-provided encoding. The public reproduction uses `bank-full.csv` (45,211 records), maps the original text labels, one-hot encodes categories and fits preprocessing on the training partition. Its results will differ from the figures above. It evaluates three models at the fixed 0.5 threshold. The original assessment's architecture and grid-search results are provided as recorded aggregates.

1. Download the [UCI Bank Marketing dataset](https://doi.org/10.24432/C5K306), extract `bank.zip`, and locate `bank-full.csv`.
2. Create and activate a Python 3.11 or 3.12 virtual environment and install dependencies:

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

3. Inspect the dataset and run the models:

   ```bash
   python run_experiment.py --data /path/to/bank-full.csv --inspect-data
   python run_experiment.py --data /path/to/bank-full.csv
   ```

   The run writes separate metrics and training history to `outputs/public_experiment.json`. `--epochs 2` gives a quick smoke run. The default configuration uses 80 epochs, batch size 8, and SGD.

4. Rebuild the historical figures using only Python's standard library:

   ```bash
   python scripts/build_figures.py
   ```

The public-data runner was independently prepared for this portfolio. Dataset loading and the historical results have been checked. Full training requires the TensorFlow/scikit-learn environment described above.

## Dataset attribution and project origin

Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. [DOI: 10.24432/C5K306](https://doi.org/10.24432/C5K306). CC BY 4.0.

The original study was completed as part of the Human Centric Deep Learning module at TU Dublin. The initial notebook used teaching templates supplied by the module, and the portfolio presentation was prepared separately with AI-assisted editing and coding support. The published results are the saved original experimental observations. The private assessment materials, student-specific data and college environment are excluded.
