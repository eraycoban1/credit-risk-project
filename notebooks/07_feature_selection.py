import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score

# veri yükleme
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

# ❗ FEATURE REMOVE
df = df.drop(columns=["Age", "ResidenceDuration"])

X = df.drop(columns=["Target"])
y = df["Target"]

categorical_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numerical_cols),
    ("cat", OneHotEncoder(drop="first"), categorical_cols)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced"))
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("=== After Feature Removal ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("F1:", f1_score(y_test, y_pred))