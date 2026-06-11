# 🩺 Cancer Data Analysis — Machine Learning Pipeline

A complete machine learning analysis of the **Breast Cancer Wisconsin (Diagnostic)** dataset — the same dataset published on [Kaggle](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data) and the UCI ML Repository.

The project predicts whether a tumor is **malignant** or **benign** from 30 numeric features computed from digitized images of fine needle aspirates (FNA) of breast masses, and explores the data with supervised **and** unsupervised techniques.

> ⚠️ **Disclaimer:** Educational ML project — not a medical diagnostic tool.

---

## 📂 Project Structure

```
Cancer-Data-Analysis/
├── cancer_analysis.ipynb      # Main notebook (fully executed, outputs included)
├── data/
│   └── breast_cancer_wisconsin.csv
├── images/                    # All output charts (PNG)
├── requirements.txt
└── README.md
```

## 🧰 Techniques Used

| Category | Algorithms |
|---|---|
| **Classification** | Logistic Regression · Random Forest · SVM (RBF) |
| **Regression** | Linear Regression · Ridge Regression |
| **Clustering** | K-Means (Elbow Method + Silhouette analysis) |
| **Dim. Reduction** | PCA (2-D visualization) |

---

## 📊 Results

### Classification (test set, 25% stratified hold-out)

| Model | Accuracy | Precision | Recall | F1-Score | 5-fold CV |
|---|---|---|---|---|---|
| **Logistic Regression** 🏆 | **0.986** | 0.989 | 0.989 | **0.989** | 0.972 |
| SVM (RBF) | 0.979 | 0.989 | 0.978 | 0.983 | 0.965 |
| Random Forest | 0.958 | 0.957 | 0.978 | 0.967 | 0.962 |

![Model Comparison](images/model_comparison.png)

![ROC Curves](images/roc_curves.png)

![Confusion Matrices](images/confusion_matrices.png)

### Regression — predicting `mean area` from the other 29 features

| Model | R² | RMSE |
|---|---|---|
| Linear Regression | **0.9958** | 21.96 |
| Ridge Regression | 0.9949 | 24.12 |

![Regression Actual vs Predicted](images/regression_actual_vs_pred.png)

### Clustering — K-Means (unsupervised)

Both the Elbow Method and Silhouette analysis point to **k = 2** — and the resulting clusters match the true malignant/benign diagnosis with **90.5% agreement**, without ever seeing a label.

![Elbow & Silhouette](images/elbow_method.png)

![K-Means vs Ground Truth (PCA)](images/kmeans_pca.png)

---

## 🔍 Exploratory Data Analysis

| | |
|---|---|
| ![Class Distribution](images/class_distribution.png) | ![Feature Importance](images/feature_importance.png) |

![Feature Distributions](images/feature_distributions.png)

![Correlation Heatmap](images/correlation_heatmap.png)

**Key takeaways**

1. Size-related features (radius, perimeter, area) and concavity measures are the strongest malignancy indicators.
2. The dataset is highly separable — even a linear model performs excellently (98.6% accuracy).
3. Unsupervised structure aligns closely with clinical diagnosis, confirming strong signal in the features.

---

## 🚀 How to Run

```bash
git clone https://github.com/mervees/Cancer-Data-Analysis.git
cd Cancer-Data-Analysis
pip install -r requirements.txt
jupyter notebook cancer_analysis.ipynb
```

## 📦 Requirements

```
numpy · pandas · scikit-learn · matplotlib · seaborn · jupyter
```

## 📚 Dataset Reference

- **Breast Cancer Wisconsin (Diagnostic)** — 569 samples, 30 features
- Source: [Kaggle](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data) / [UCI ML Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)
- Also bundled with `scikit-learn` (`sklearn.datasets.load_breast_cancer`)
