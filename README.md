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
![scatter](ML/Student_Score_Prediction/img/Figure_1.png)

**Correlation Heatmap**
![heatmap](ML/Student_Score_Prediction/img/Figure_2.png)

**Actual Vs predicted Exam Scores**
![scatter](ML/Student_Score_Prediction/img/Figure_3.png)

**Predicted Vs. Actual Scores by Hours Studied**
![scatter](ML/Student_Score_Prediction/img/Figure_4.png)

**Polynomial Regression: Actual Vs predicted Exam Scores**
![scatter](ML/Student_Score_Prediction/img/Figure_5.png)

**Polynomial Regression: Predicted Vs. Actual Scores by Hours Studied**
![heatmap](ML/Student_Score_Prediction/img/Figure_6.png)

### 🏆 Results

### 📊 Model Performance

| Model                 | MSE ↓ | R² ↑ |
| --------------------- | ----- | ---- |
| Linear Regression     | 4.85  | 0.66 |
| Polynomial Regression | 4.03  | 0.71 |

✅ Polynomial Regression outperformed Linear Regression with a lower error (MSE) and a higher R² score.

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

**Income Vs. Spending Score**
![elbow](ML/Customer_Segmentation/img/Figure_1.png)

**Elbow Method for Optimal Clusters**
![elbow](ML/Customer_Segmentation/img/Figure_2.png)

**K-Means Clusters**
![kmeans](ML/Customer_Segmentation/img/Figure_3.png)

**DBSCAN Clusters**
![dbscan](ML/Customer_Segmentation/img/Figure_4.png)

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
![rf\_cm](ML/Forest_Cover_Type_Classification/img/Figure_1.png)

**Feature Importances**
![rf\_feat](ML/Forest_Cover_Type_Classification/img/Figure_2.png)

**XGBoost Confusion Matrix**
![xgb\_cm](ML/Forest_Cover_Type_Classification/img/Figure_3.png)

**XGBoost Feature Importances**
![xgb\_feat](ML/Forest_Cover_Type_Classification/img/Figure_4.png)

### 🏆 Model Performance

| Model                  | Accuracy | Macro F1 | Notes |
| ---------------------- | -------- | -------- | ----- |
| Random Forest          | 0.88     | 0.81     | Strong overall, but weaker recall for minority classes |
| XGBoost                | 0.88     | 0.83     | Slightly better balance across classes |
| Tuned Random Forest    | 0.85     | 0.76     | Overfit slightly, weaker on rare classes |

<details>
<summary>📑 Detailed Classification Report</summary>

#### Random Forest
| Class | Precision | Recall | F1-score |
| ----- | --------- | ------ | -------- |
| 1     | 0.90      | 0.86   | 0.88     |
| 2     | 0.88      | 0.93   | 0.90     |
| ...   | ...       | ...    | ...      |

#### XGBoost
| Class | Precision | Recall | F1-score |
| ----- | --------- | ------ | -------- |
| 1     | 0.88      | 0.86   | 0.87     |
| 2     | 0.88      | 0.92   | 0.90     |
| ...   | ...       | ...    | ...      |

</details>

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
![cm\_logreg](ML/Loan_Approval_Prediction/img/Figure_1.png)

**ROC Curve – Decision Tree**
![roc\_tree](ML/Loan_Approval_Prediction/img/Figure_4.png)

**Confusion Matrix – Logistic Regression (TUNED)**
![cm\_logreg](ML/Loan_Approval_Prediction/img/Figure_5.png)

**ROC Curve – Decision Tree (TUNED)**
![roc\_tree](ML/Loan_Approval_Prediction/img/Figure_8.png)
### 🏆 Results

### 📊 Loan Approval Prediction - Model Performance

### Baseline Models
| Model                  | Precision | Recall | F1-score | ROC-AUC |
| ---------------------- | --------- | ------ | -------- | ------- |
| Logistic Regression    | 0.9074    | 0.9102 | 0.9088   | 0.9746  |
| Decision Tree          | 0.9722    | 0.9752 | 0.9737   | 0.9791  |

### Tuned Models
| Model                  | Precision | Recall | F1-score | ROC-AUC |
| ---------------------- | --------- | ------ | -------- | ------- |
| Logistic Regression    | 0.9083    | 0.9195 | 0.9138   | 0.9747  |
| Decision Tree          | 0.9779    | 0.9598 | 0.9688   | 0.9841  |

✅ **Best overall:** Tuned **Decision Tree** (F1 = 0.9688, ROC-AUC = 0.9841)  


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
