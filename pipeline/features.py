# pipeline/features.py

def add_composite_features(df):

    # Example interactions (customize based on your data)
    if "feature_0" in df.columns and "feature_1" in df.columns:
        df["f0_x_f1"] = df["feature_0"] * df["feature_1"]

    if "feature_2" in df.columns and "feature_3" in df.columns:
        df["f2_x_f3"] = df["feature_2"] * df["feature_3"]

    return df