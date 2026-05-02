def train_model(df):

    df = df.dropna()

    y = df["tent_present"]

    # --- DROP LEAKAGE + NON-GENERAL FEATURES ---
    X = df.drop(columns=[
        "hex_id",
        "tent_present",
        "tent_count",        # 🔴 direct leakage
        "center_lat_x",
        "center_lon_x",
        "center_lat_y",
        "center_lon_y"
    ], errors="ignore")

    # --- keep only numeric ---
    X = X.select_dtypes(include=["number"])

    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    print("Train score:", model.score(X_train, y_train))
    print("Test score:", model.score(X_test, y_test))

    return model, X