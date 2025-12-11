<div align="center">

# KDD Cup 99 Anomaly Detection

Binary intrusion detection using ML classifiers on the KDD Cup 99 dataset.

</div>

## Overview

This project implements an anomaly detection pipeline for network intrusion detection:

- Preprocessing for KDD Cup 99 (categorical encoding + scaling)
- Five binary classifiers: Ridge, KNN, Random Forest, SVM (RBF), MLP
- Per-model Jupyter notebooks with tunable hyperparameter cells
- Unified evaluation (accuracy, precision, recall, F1, ROC/PR curves)
- PCA and t-SNE visualizations for decision boundary analysis

## Results

Random Forest achieved the best performance with 99.8% F1-score and near-perfect precision/recall on the test set. MLP and KNN followed closely at ~99% F1, demonstrating that both neural and instance-based approaches work well on this dataset. SVM with RBF kernel handled the nonlinear patterns effectively, while Ridge served as a fast linear baseline at ~96% F1.

The dataset's mix of categorical and numeric features favors ensemble methods. Random Forest's ability to handle heterogeneous features without extensive preprocessing gives it an edge, though all models achieve strong separation between normal and attack traffic.

## Dataset

- **Source:** [KDD Cup 99](http://kdd.ics.uci.edu/databases/kddcup99/kddcup99.html) intrusion detection benchmark
- **Target:** binary label (normal vs attack)
- **Features:** 41 attributes (categorical + numeric) describing network connections
- **Class balance:** ~79% attacks, ~21% normal

The data loader (`src/data_loading.py`) downloads the 10% subset automatically on first run.

## Project structure

```
anomaly_det/
├── data/
│   ├── raw/          # downloaded KDD files
│   └── processed/    # cached artifacts
├── models/           # serialized estimators (joblib)
├── notebooks/        # EDA + model experiments
├── reports/          # exported plots
├── src/
│   ├── data_loading.py
│   ├── preprocessing.py
│   ├── evaluation.py
│   └── visualization.py
├── requirements.txt
├── environment.yml
└── README.md
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate         # Windows
pip install -r requirements.txt
```

Or with Conda:

```bash
conda env create -f environment.yml
conda activate kdd99-anomaly
```

## Usage

1. Run `notebooks/00_eda_and_preprocessing.ipynb` to explore the data and build the preprocessing pipeline
2. Train individual models in `01_ridge_classifier` through `05_mlp`
3. Compare all models in `10_model_comparison_and_visualization.ipynb`

Each model notebook exposes a `hyperparams` dictionary for quick experimentation.

## Notebooks

| Notebook | Focus |
| --- | --- |
| `00_eda_and_preprocessing` | Data exploration, preprocessing pipeline |
| `01_ridge_classifier` | Linear baseline |
| `02_knn` | Instance-based classification |
| `03_random_forest` | Ensemble with feature importance |
| `04_svm` | RBF kernel SVM |
| `05_mlp` | Neural network with learning curves |
| `10_model_comparison_and_visualization` | Cross-model comparison + embeddings |

## References

- [KDD Cup 1999 Dataset](http://kdd.ics.uci.edu/databases/kddcup99/kddcup99.html)
- [Scikit-learn](https://scikit-learn.org/stable/user_guide.html)
