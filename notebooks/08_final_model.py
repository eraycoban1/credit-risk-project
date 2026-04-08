import pandas as pd
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)

# ----------------------------
# 1) load data
# ----------------------------
file_path = "C:/Users/coban/Desktop/credit-risk-project/data/german.data"

df = pd.read_csv(file_path, sep=" ", header=None)

df.columns = [
    "CheckingAccountStatus","Duration","CreditHistory","Purpose","CreditAmount",
    "SavingsAccount","EmploymentDuration","InstallmentRate","PersonalStatusSex",
    "OtherDebtors","ResidenceDuration","Property","Age",
    "OtherInstallmentPlans","Housing","ExistingCredits","Job",
    "NumberOfPeople","Telephone","ForeignWorker","Target"
]

df["Target"] = df["Target"].map({1: 0, 2: 1})

# ----------------------------
# 2) feature selection
# ----------------------------
df = df.drop(columns=["Age", "ResidenceDuration"])

X = df.drop(columns=["Target"])
y = df["Target"]

categorical_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

# ----------------------------
# 3) preprocessing
# ----------------------------
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numerical_cols),
    ("cat", OneHotEncoder(drop="first"), categorical_cols)
])

# ----------------------------
# 4) split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ----------------------------
# 5) model
# ----------------------------
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight={0:1, 1:1.5},   # hafif weight
        C=0.5,
        random_state=42
    ))
])

model.fit(X_train, y_train)

# ----------------------------
# 6) probability
# ----------------------------
y_proba = model.predict_proba(X_test)[:, 1]

# ----------------------------
# 7) threshold tuning
# ----------------------------
threshold = 0.4   # 🔥 final tuning

y_pred = (y_proba >= threshold).astype(int)

# ----------------------------
# 8) metrics
# ----------------------------
print("=== FINAL MODEL ===")

print("Threshold:", threshold)
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred), 4))
print("Recall:", round(recall_score(y_test, y_pred), 4))
print("F1:", round(f1_score(y_test, y_pred), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


print("\n=== Threshold Search ===")

best = []
for t in np.arange(0.3, 0.7, 0.05):
    y_tmp = (y_proba >= t).astype(int)
    p = precision_score(y_test, y_tmp)
    r = recall_score(y_test, y_tmp)
    f = f1_score(y_test, y_tmp)
    best.append((t, p, r, f))

for t, p, r, f in best:
    print(f"t={t:.2f} | Precision={p:.3f} | Recall={r:.3f} | F1={f:.3f}")