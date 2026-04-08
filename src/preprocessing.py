def prepare_data(df):
    from sklearn.model_selection import train_test_split

    # feature selection
    df = df.drop(columns=["Age", "ResidenceDuration"])

    X = df.drop(columns=["Target"])
    y = df["Target"]

    categorical_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
    numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    return X, y, categorical_cols, numerical_cols