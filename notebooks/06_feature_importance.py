import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

pd.set_option("display.max_columns", None)

# ----------------------------
# veri yükleme
# ----------------------------
file_path = "C:/Users/coban/Desktop/credit-risk-project/data/german.data"

df = pd.read_csv(file_path, sep=" ", header=None)

# ----------------------------
# kolonlar
# ----------------------------
df.columns = [
    "CheckingAccountStatus","Duration","CreditHistory","Purpose","CreditAmount",
    "SavingsAccount","EmploymentDuration","InstallmentRate","PersonalStatusSex",
    "OtherDebtors","ResidenceDuration","Property","Age",
    "OtherInstallmentPlans","Housing","ExistingCredits","Job",
    "NumberOfPeople","Telephone","ForeignWorker","Target"
]

# ----------------------------
# target
# ----------------------------
df["Target"] = df["Target"].map({1: 0, 2: 1})

# ----------------------------
# X y
# ----------------------------
X = df.drop(columns=["Target"])
y = df["Target"]

# ----------------------------
# kolon ayrımı
# ----------------------------
categorical_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

# ----------------------------
# preprocessing
# ----------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_cols),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_cols)
    ]
)

# ----------------------------
# split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ----------------------------
# model
# ----------------------------
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])

model.fit(X_train, y_train)

# ----------------------------
# FEATURE NAMES çekme
# ----------------------------
ohe = model.named_steps["preprocessor"].named_transformers_["cat"]
cat_features = ohe.get_feature_names_out(categorical_cols)

feature_names = list(numerical_cols) + list(cat_features)

# ----------------------------
# coefficient çekme
# ----------------------------
coefficients = model.named_steps["classifier"].coef_[0]

coef_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})

# ----------------------------
# en önemli featurelar
# ----------------------------
coef_df["abs_coef"] = coef_df["Coefficient"].abs()

coef_df = coef_df.sort_values(by="abs_coef", ascending=False)

print("\nTop 15 Important Features:")
print(coef_df.head(15))

print("\nBottom 15 Features (least important):")
print(coef_df.tail(15))