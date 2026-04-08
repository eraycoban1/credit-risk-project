from src.data_loader import load_data
from src.preprocessing import prepare_data
from src.model import build_model

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# load
df = load_data("data/german.data")

# preprocess
X, y, cat_cols, num_cols = prepare_data(df)

# split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# model
model = build_model(cat_cols, num_cols)
model.fit(X_train, y_train)

# predict
y_proba = model.predict_proba(X_test)[:, 1]

threshold = 0.4
y_pred = (y_proba >= threshold).astype(int)

# metrics
print("=== FINAL MODEL ===")
print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall   : {recall_score(y_test, y_pred):.4f}")
print(f"F1 Score : {f1_score(y_test, y_pred):.4f}")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))