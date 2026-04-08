# Credit Risk Prediction

## 📌 Project Overview
This project aims to predict whether a customer is likely to default on a loan using machine learning techniques. The goal is to build a model that helps financial institutions minimize risk when giving credit.

---

## 🎯 Problem Definition
- Target variable:
  - `0` → Good customer
  - `1` → Bad customer (high risk)

- Key business objective:
  - Minimize **False Negatives**
  - (i.e., avoid giving loans to risky customers)

---

## 📊 Dataset
- German Credit Dataset
- 1000 observations
- 20 features (categorical + numerical)
- Imbalanced target:
  - ~70% good
  - ~30% bad

---

## ⚙️ Project Pipeline

### 1. Data Exploration (EDA)
- Checked dataset structure and data types
- Analyzed class imbalance
- Visualized target distribution

---

### 2. Preprocessing
- Separated features (X) and target (y)
- Identified categorical and numerical features
- Applied:
  - One-hot encoding for categorical variables
  - Standard scaling for numerical variables

---

### 3. Feature Engineering
- Removed low-importance features:
  - `Age`
  - `ResidenceDuration`

- Result:
  - Simplified model without performance loss

---

### 4. Modeling

#### Models Used:
- Logistic Regression
- Random Forest (for comparison)

#### Final Model:
- Logistic Regression
- Class weighting applied
- Threshold tuning applied

---

### 5. Handling Class Imbalance
- Used `class_weight`
- Applied threshold tuning

---

### 6. Threshold Optimization

Default threshold: `0.5`  
Final threshold: `0.4`

Why?
- Improve **Recall**
- Reduce missed risky customers

---

## 📈 Final Model Performance

| Metric     | Value |
|-----------|------|
| Accuracy  | 0.745 |
| Precision | 0.553 |
| Recall    | 0.783 |
| F1 Score  | 0.648 |

Confusion Matrix: [[102 38]
                  [ 13 47]]


---

## 🧠 Key Insights

- Recall is prioritized due to business risk
- Lower threshold significantly reduced false negatives
- Logistic Regression outperformed Random Forest for this problem
- Some features had minimal impact and were removed

---

## 💡 Business Interpretation

- Missing risky customers is more costly than rejecting safe ones
- Model is optimized to detect high-risk customers
- Trade-off between precision and recall was managed using threshold tuning

---

## 📁 Project Structure

credit-risk-project/
│
├── data/
├── notebooks/
├── src/
│ ├── data_loader.py
│ ├── preprocessing.py
│ └── model.py
│
├── main.py
├── README.md
├── requirements.txt
└── .gitignore


---

## ▶️ How to Run

```bash
pip install -r requirements.txt
python main.py

🛠️ Technologies Used
Python
Pandas
NumPy
Scikit-learn
Matplotlib / Seaborn
🚀 Future Improvements
Hyperparameter tuning
Cross-validation
Feature importance visualization
Model deployment (API)

👨‍💻 Author
Data Science student focused on real-world ML projects
