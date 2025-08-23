# 🚀 Machine Learning Models

Welcome to my **Machine Learning Project Collection** 🎓💡
This repository contains 4 **end-to-end ML projects** covering regression, classification, clustering, and imbalanced learning.

✨ Each project includes:

* 🔎 Data exploration & cleaning
* 🧠 Model training (multiple algorithms)
* 📊 Visualizations & evaluation metrics
* 🔥 Advanced techniques (Polynomial Regression, XGBoost, SMOTE, Hyperparameter Tuning)

---

## 📂 Projects Overview

| #   | Project                              | Domain                     | Techniques                                    | Highlights                                |
| --- | ------------------------------------ | -------------------------- | --------------------------------------------- | ----------------------------------------- |
| 1️⃣ | **Student Score Prediction**         | Regression                 | Linear & Polynomial Regression                | Predict exam scores based on study habits |
| 2️⃣ | **Customer Segmentation**            | Clustering                 | K-Means & DBSCAN                              | Market segmentation with clustering       |
| 3️⃣ | **Forest Cover Type Classification** | Multi-class Classification | Random Forest, XGBoost, Hyperparameter Tuning | Predict forest cover type                 |
| 4️⃣ | **Loan Approval Prediction**         | Binary Classification      | Logistic Regression, Decision Tree, SMOTE     | Handle imbalanced loan approval data      |

---

# 1️⃣ Student Score Prediction 📚✏️

### 📌 Problem Statement

Can we predict a student’s **exam score** based on factors such as hours studied, attendance, sleep hours, and parental involvement?

### ⚙️ Workflow

1. **Data Preprocessing** 🛠️

   * Filled missing values with mode
   * Encoded categorical variables (LabelEncoder + OneHot)
   * Created features like `Hours_Studied`, `Motivation_Level`, etc.

2. **Exploratory Data Analysis** 🔍

   * Scatter plots for `Hours Studied vs Exam Score`
   * Correlation heatmap for feature insights

3. **Models Used** 🧠

   * **Linear Regression**
   * **Polynomial Regression (degree=2)**

### 📊 Visualizations

**Hours Studied vs Exam Score**
![scatter](https://raw.githubusercontent.com/placeholder/scatter.png)

**Correlation Heatmap**
![heatmap](https://raw.githubusercontent.com/placeholder/heatmap.png)

### 🏆 Results

| Model                 | MSE ↓   | R² ↑ |
| --------------------- | ------- | ---- |
| Linear Regression     | \~XX.XX | 0.XX |
| Polynomial Regression | \~XX.XX | 0.XX |

---

# 2️⃣ Customer Segmentation 🛍️👥

### 📌 Problem Statement

Segment mall customers into groups based on their **annual income** and **spending score** for targeted marketing.

### ⚙️ Workflow

1. **Standardization with `StandardScaler`**
2. **Clustering Algorithms**:

   * K-Means (with Elbow Method)
   * DBSCAN (density-based clustering)

### 📊 Visualizations

**Elbow Method for Optimal Clusters**
![elbow](https://raw.githubusercontent.com/placeholder/elbow.png)

**K-Means Clusters**
![kmeans](https://raw.githubusercontent.com/placeholder/kmeans.png)

**DBSCAN Clusters**
![dbscan](https://raw.githubusercontent.com/placeholder/dbscan.png)

### 🏆 Insights

* Found **5 distinct customer groups** using K-Means.
* DBSCAN identified noise & density-based clusters.
* Useful for **targeted marketing strategies**.

---

# 3️⃣ Forest Cover Type Classification 🌲🌳

### 📌 Problem Statement

Predict the **type of forest cover** (multi-class) using cartographic and environmental features.

### ⚙️ Workflow

1. Sampled 30,000 rows for efficiency

2. Feature scaling with `StandardScaler`

3. Models trained:

   * **Random Forest**
   * **XGBoost**

4. Hyperparameter Tuning with **GridSearchCV**

### 📊 Visualizations

**Confusion Matrix (Random Forest)**
![rf\_cm](https://raw.githubusercontent.com/placeholder/rf_cm.png)

**Feature Importances**
![rf\_feat](https://raw.githubusercontent.com/placeholder/rf_feat.png)

**XGBoost Feature Importances**
![xgb\_feat](https://raw.githubusercontent.com/placeholder/xgb_feat.png)

### 🏆 Results

* Random Forest Accuracy: \~XX%
* XGBoost Accuracy: \~XX%
* Feature importances reveal key variables (e.g., elevation, soil type).

---

# 4️⃣ Loan Approval Prediction 💳🏦

### 📌 Problem Statement

Predict **loan approval status** based on applicant demographics, income, credit history, and more.

### ⚙️ Workflow

1. Cleaned column names & handled missing values

2. Preprocessing Pipelines:

   * Imputation, OneHotEncoding, Scaling

3. **Imbalanced Data Handling**:

   * SMOTE + `class_weight`

4. Models:

   * Logistic Regression
   * Decision Tree
   * Hyperparameter tuning with GridSearchCV

### 📊 Visualizations

**Confusion Matrix – Logistic Regression**
![cm\_logreg](https://raw.githubusercontent.com/placeholder/cm_logreg.png)

**ROC Curve – Decision Tree**
![roc\_tree](https://raw.githubusercontent.com/placeholder/roc_tree.png)

### 🏆 Results

| Model               | Precision | Recall | F1   | ROC-AUC |
| ------------------- | --------- | ------ | ---- | ------- |
| Logistic Regression | 0.XX      | 0.XX   | 0.XX | 0.XX    |
| Decision Tree       | 0.XX      | 0.XX   | 0.XX | 0.XX    |

---

# 🚀 Getting Started

### 📥 Installation

```bash
git clone https://github.com/yourusername/ml-portfolio.git
cd ml-portfolio
pip install -r requirements.txt
```

### ▶️ Run a Project

```bash
cd Student_Score_Prediction
python student_score_prediction.py
```

---

# 🏅 Skills Demonstrated

✅ Data Cleaning & Preprocessing
✅ Feature Engineering
✅ Regression, Classification, Clustering
✅ Model Evaluation (MSE, R², F1, ROC-AUC)
✅ Handling Imbalanced Data (SMOTE)
✅ Hyperparameter Tuning (GridSearchCV)
✅ Visualization with Matplotlib & Seaborn

---

# ✨ Author

👩‍💻 **Somaya Tamer**
