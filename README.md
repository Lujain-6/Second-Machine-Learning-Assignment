# Machine Learning Classification & Clustering Analysis 📊🤖
### Comparative Benchmarking of Supervised and Unsupervised Models

This repository contains an advanced machine learning project implementing end-to-end pipelines for both **Supervised Learning (Classification)** and **Unsupervised Learning (Clustering)**. The core objective is to evaluate model efficacy, track optimization boundaries, and perform structural clustering verification across distinct tabular and high-dimensional diagnostic datasets.

---

## 👥 Project Context & Overview
* **Project:** Machine Learning Comprehensive Assignment
* **Author:** Lujain Omar Bakkar
* **Group:** 1
* **Academic Institution:** Umm Al-Qura University
* **Supervised by:** Dr. Afaf Almehmadi

---

## 📌 Datasets Profile & Challenges

The analytical workflow processes two standard benchmarking datasets:
1. **Adult Census Income Dataset (UCI Repository):** A complex, multi-feature census structure (14 features, 48,842 instances) utilized to predict whether an individual's annual income exceeds \$50,000. Handled structural missing values (`?` characters in demographic columns) and optimized categorical text features.
2. **Breast Cancer Wisconsin Diagnostic Dataset:** A high-dimensional medical diagnostic dataset (30 continuous mathematical features, 569 instances) used to classify tissue masses as Malignant or Benign and discover structural patterns through unsupervised clustering.

---

## 🚀 Applied Machine Learning Frameworks

The pipeline branches into two major architectural executions:

### 1. Supervised Learning: Predictive Classification
* **Models Implemented:** Multi-variant Naive Bayes Frameworks (including `GaussianNB`) and baseline **Logistic Regression**.
* **Optimization Workflow:** Feature rescaling, missing data imputation, and hyperparameter mapping across experimental dataset splits.

### 2. Unsupervised Learning: Pattern Discovery & Clustering
* **K-Means Clustering:** Iterative partition-based clustering evaluated via the **Elbow Method** and **Silhouette Analysis** to locate the absolute optimal number of natural clusters ($K=2$).
* **Hierarchical Clustering:** Constructing agglomerative taxonomic trees (Dendrograms) to evaluate distance-based connectivity profiles.
* **Ground Truth Validation:** Direct mathematical mapping of unsupervised structural clusters against actual diagnostic true labels (Malignant vs. Benign).

---

## 📈 Key Experimental Results & Metrics

The system demonstrated phenomenal classification precision and distinct spatial clustering boundaries during testing:

### Classification Performance Ranking:
| Rank | Model Classifier | Accuracy | F1-Score | Evaluation Note |
| :---: | :--- | :---: | :---: | :--- |
| **1** | **Logistic Regression** | **97.37%** | **0.9736** | **Top Performer Overall** - Maximum boundary stability. |
| **2** | **Gaussian Naive Bayes** | **97.37%** | **0.9736** | Exceptionally close; robust probabilistic tracking. |

### Clustering Insights:
* **Optimal Grouping:** Silhouette visualization explicitly validated $K=2$ as the natural cluster boundary for the diagnostic space.
* **Cluster Verification:** Cluster structures demonstrated strong geometric alignment when mirrored directly against true target classes, verifying that unsupervised models can successfully isolate patterns without initial access to ground-truth labels.

---

## 🛠️ Tech Stack & Dependencies
* **Core Language:** Python 3.x
* **Deployment Environment:** Google Colab / Anaconda Jupyter Platform
* **Data Processing:** `pandas`, `numpy`
* **ML Foundations & Validation:** `scikit-learn` (`sklearn.linear_model`, `sklearn.cluster`, `sklearn.metrics`)
* **Data Visualization Client:** `matplotlib`, `seaborn`
* **Data Connection Client:** `ucimlrepo`

---

## 📂 Repository Structure
```text
├── Supervised_Classification.ipynb  # Executable notebook for Logistic Regression & Naive Bayes models
├── Unsupervised_Clustering.ipynb    # Executable notebook for K-Means, Hierarchical structures & Silhouette validation
└── README.md                        # Main repository architectural guide
