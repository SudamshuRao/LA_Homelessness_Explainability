# pipeline/explain.py

import shap


def explain_model(model, df):

    X = df.drop(columns=["hex_id", "tent_present"])
    X = X.select_dtypes(include=["number"])

    import shap
    explainer = shap.Explainer(model)
    shap_values = explainer(X)

    return shap_values


def attach_shap_to_df(df, shap_values):

    X = df.drop(columns=["hex_id", "tent_present"])
    X = X.select_dtypes(include=["number"])

    shap_df = df.copy()

    # 👉 FIX: select class 1
    values = shap_values.values[:, :, 1]

    for i, col in enumerate(X.columns):
        shap_df[f"shap_{col}"] = values[:, i]

    return shap_df