import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

pd.set_option("display.max_columns", None)

# ----------------------------
# 1) veri yükleme
# ----------------------------
file_path = "C:/Users/coban/Desktop/credit-risk-project/data/german.data"

df = pd.read_csv(file_path, sep=" ", header=None)

# ----------------------------
# 2) kolon isimleri
# ----------------------------
df.columns = [
    "CheckingAccountStatus",
    "Duration",
    "CreditHistory",
    "Purpose",
    "CreditAmount",
    "SavingsAccount",
    "EmploymentDuration",
    "InstallmentRate",
    "PersonalStatusSex",
    "OtherDebtors",
    "ResidenceDuration",
    "Property",
    "Age",
    "OtherInstallmentPlans",
    "Housing",
    "ExistingCredits",
    "Job",
    "NumberOfPeople",
    "Telephone",
    "ForeignWorker",
    "Target"
]

# ----------------------------
# 3) target dönüşümü
# ----------------------------
df["Target"] = df["Target"].map({1: 0, 2: 1})

# ----------------------------
# 4) X ve y
# ----------------------------
X = df.drop(columns=["Target"])
y = df["Target"]

# ----------------------------
# 5) encoding
# ----------------------------
categorical_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
X_encoded = X_encoded.astype(int)

# ----------------------------
# 6) split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ----------------------------
# 7) MODEL (class_weight ekliyoruz)
# ----------------------------
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

# ----------------------------
# 8) tahmin
# ----------------------------
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

# ----------------------------
# 9) metrikler
# ----------------------------
print("=== Logistic Regression (class_weight=balanced) ===")

print("\nAccuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred), 4))
print("Recall:", round(recall_score(y_test, y_pred), 4))
print("F1 Score:", round(f1_score(y_test, y_pred), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, y_pred_proba), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))