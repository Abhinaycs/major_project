# Credit Card Fraud Detection with a BiLSTM

A deep-learning fraud detector for card transactions: a **bidirectional LSTM** trained on the European cardholders dataset (284,807 transactions, 0.17% fraud), served through a **Streamlit** app. Upload a CSV, adjust the fraud threshold, and get flagged transactions, an evaluation report and a downloadable result file.

This is the code behind the paper *Credit Card Fraud Detection using BiLSTM models*, JETIR Vol. 12, Issue 4 (2025).

![Model architecture](model_architecture.png)

---

## Contents
- [What the app does](#what-the-app-does)
- [How it works](#how-it-works)
- [Model](#model)
- [Training correctly on imbalanced data](#training-correctly-on-imbalanced-data)
- [Getting started](#getting-started)
- [Project structure](#project-structure)

---

## What the app does

| Results tab | Evaluation tab |
|---|---|
| ![Results](docs/images/app_results.jpg) | ![Evaluation](docs/images/app_evaluation.jpg) |

1. **Upload** a CSV with the 30 standard columns (`Time`, `V1`–`V28`, `Amount`), with `Class` optional.
2. **Choose a threshold.** Lower values catch more fraud but raise more false alarms.
3. **Detect fraud.** Transactions are scored in batches with a progress bar.
4. **Read the results:** total, flagged count and fraud percentage, plus a probability distribution chart.
5. **Evaluation:** if `Class` is present, you get a confusion matrix, a classification report and a ROC curve.
6. **Download** every transaction with its fraud probability and prediction as CSV.

Try it with `sample_data/sample_500_transactions.csv` (16 fraud, 484 genuine).

> These sample rows come from the same public dataset the saved model was trained on, so the near-perfect scores in the screenshots show the app working, not real-world accuracy.

---

## How it works

```mermaid
flowchart TD
    U[User uploads CSV] --> V{30 feature columns<br/>present?}
    V -- no --> E[Show error]
    V -- yes --> S[Scale with saved StandardScaler<br/>bilstm_fraud_detection_v1.0.0/scaler.npy]
    S --> R[Reshape to samples x 1 x 30]
    R --> M[BiLSTM SavedModel<br/>batched inference]
    M --> P[Fraud probability per row]
    P --> T{probability >= threshold?}
    T -- yes --> F[Fraud]
    T -- no --> G[Genuine]
    F & G --> O[Results tab: counts, chart]
    F & G --> EV{Class column<br/>present?}
    EV -- yes --> EVAL[Evaluation tab:<br/>confusion matrix, report, ROC]
    F & G --> D[Download tab: CSV]
```

### Training pipeline (`train.py`)

```mermaid
flowchart LR
    A[creditcard.csv] --> B[Drop duplicates<br/>and nulls]
    B --> C[Stratified split<br/>80% train / 20% validation]
    C -->|train| D[Fit StandardScaler]
    C -->|validation| D2[Transform with<br/>train scaler]
    D --> E[SMOTE oversampling<br/>train only]
    E --> F[BiLSTM training<br/>up to 50 epochs,<br/>best checkpoint kept]
    D2 --> F
    F --> G[(bilstm_fraud_detection_v1.0.0/<br/>SavedModel + scaler)]
```

---

## Model

| Layer | Output | Notes |
|---|---|---|
| Input | 1 × 30 | each transaction as a length-1 sequence of 30 features |
| Bidirectional LSTM | 128 | 64 units per direction, returns sequences |
| Dropout | | 0.3 |
| Bidirectional LSTM | 64 | 32 units per direction |
| Dropout | | 0.3 |
| Dense | 16 | ReLU |
| Dense | 1 | sigmoid, probability of fraud |

Optimizer Adam, loss binary cross-entropy. Metrics tracked: accuracy, precision, recall, ROC AUC.

---

## Training correctly on imbalanced data

Fraud is only 0.17% of transactions, so the minority class is oversampled with **SMOTE**. The order of steps matters:

1. **Split first**, so the validation set contains only real, unseen transactions.
2. Fit the **scaler on the training split only**.
3. Apply **SMOTE to the training split only**.

An earlier version applied SMOTE and scaling *before* the split. That put synthetic fraud rows, built from training rows, into the validation set and made validation scores look better than real performance. `train.py` now follows the order above.

> **Note:** the bundled model in `bilstm_fraud_detection_v1.0.0/` was trained with the earlier order. Retrain with `python train.py` for a model and validation scores that follow the corrected pipeline. On a CPU this takes roughly 1–1.5 hours.

For fraud detection, judge the model by **precision, recall and PR/ROC AUC on the fraud class**, not accuracy: a model that never flags fraud is already 99.8% "accurate".

---

## Getting started

Python 3.10 or 3.11 (TensorFlow 2.13).

```bash
git clone https://github.com/Abhinaycs/major_project.git
cd major_project
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

### Retrain

Download `creditcard.csv` from [Kaggle: Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) into the project folder, then:

```bash
python train.py                 # writes bilstm_fraud_detection_v1.0.0/ and a log in logs/
python create_model_image.py    # redraws model_architecture.png
```

---

## Project structure

```
├── app.py                          # Streamlit app: upload, threshold, results, evaluation, download
├── model.py                        # FraudDetectionModel: preprocess, SMOTE, build, train, predict, save/load
├── train.py                        # Training pipeline (split -> scale -> SMOTE -> train)
├── create_model_image.py           # Draws model_architecture.png
├── bilstm_fraud_detection_v1.0.0/  # Saved TensorFlow model + scaler
├── sample_data/                    # 500 labelled transactions to try the app
├── logs/                           # Training and app logs
└── docs/images/                    # Screenshots
```

## Tech stack

Python · TensorFlow / Keras · scikit-learn · imbalanced-learn (SMOTE) · pandas · Streamlit · Matplotlib / Seaborn
