import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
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
# 5) kolon grupları
# ----------------------------
categorical_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

print("Categorical Columns:")
print(categorical_cols)

print("\nNumerical Columns:")
print(numerical_cols)

# ----------------------------
# 6) preprocessing
# ----------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_cols),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_cols)
    ]
)

# ----------------------------
# 7) train-test split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ----------------------------
# 8) pipeline
# ----------------------------
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])

# ----------------------------
# 9) eğitim
# ----------------------------
model.fit(X_train, y_train)

# ----------------------------
# 10) tahmin
# ----------------------------
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

# ----------------------------
# 11) sonuçlar
# ----------------------------
print("\n=== Scaled Logistic Regression (class_weight=balanced) ===")

print("\nAccuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred), 4))
print("Recall:", round(recall_score(y_test, y_pred), 4))
print("F1 Score:", round(f1_score(y_test, y_pred), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, y_pred_proba), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))