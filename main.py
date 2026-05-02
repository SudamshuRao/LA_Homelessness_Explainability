# main.py

from pipeline.build_dataset import build_dataset
from pipeline.features import add_composite_features
from pipeline.train import train_model
from pipeline.explain import explain_model, attach_shap_to_df
from pipeline.train_snn import train_snn

import numpy as np
import torch


def main():

    print("Building dataset from hex + enriched data...")

    df = build_dataset(
        "data/raw/san_diego_hex_tents_r10.csv",
        "data/raw/sandiego_final_enriched.csv"
    )

    # --- Clean data ---
    print("Cleaning data...")
    df = df.fillna(0)

    # --- Add engineered features ---
    print("Adding composite features...")
    df = add_composite_features(df)

    # =========================
    # 🔹 RANDOM FOREST + SHAP
    # =========================

    print("\n--- Training Random Forest model ---")
    model, X = train_model(df)

    print("\n--- Running SHAP explainability ---")
    #shap_values = explain_model(model, df)

    print("Attaching SHAP values...")
    #shap_df = attach_shap_to_df(df, shap_values)

    #shap_df.to_csv("data/processed/shap_results.csv", index=False)
    #print("SHAP results saved to data/processed/shap_results.csv")

    # --- SHAP importance ---
    #values = shap_values.values[:, :, 1]
    #importance = np.abs(values).mean(axis=0)

    #print("\nTop Features (RF + SHAP):")
    #for col, val in zip(X.columns, importance):
        #print(f"{col}: {val:.4f}")

    # =========================
    # 🔥 SNN TRAINING + EXPLAINABILITY
    # =========================

    print("\n--- Training SNN model ---")
    snn_model, X_tensor = train_snn(df)

    print("\n--- Running SNN explainability ---")

    with torch.no_grad():
        logits, parts, logits_affined = snn_model.additive_logit_parts(X_tensor)

        probs = torch.sigmoid(logits_affined).squeeze().numpy()
        parts = parts.squeeze().numpy()

    # --- EXACT SAME feature filtering as training ---
    X_cols = df.drop(columns=[
        "hex_id",
        "tent_present",
        "tent_count",
        "center_lat_x",
        "center_lon_x",
        "center_lat_y",
        "center_lon_y"
    ], errors="ignore")

    X_cols = X_cols.loc[:, ~X_cols.columns.str.contains("coords")]
    X_cols = X_cols.loc[:, ~X_cols.columns.str.contains("names")]
    X_cols = X_cols.select_dtypes(include=["number"]).columns

    snn_df = df[["hex_id", "tent_present"]].copy()

    for i, col in enumerate(X_cols):
        snn_df[f"snn_{col}"] = parts[:, i]

    snn_df["snn_prediction"] = probs

    snn_df.to_csv("data/processed/snn_results.csv", index=False)

    print("SNN results saved to data/processed/snn_results.csv")


    import numpy as np

    values = parts  # already computed

    importance = np.abs(values).mean(axis=0)

    print("\nTop Features (SNN):")

    for col, val in zip(X_cols, importance):
        print(f"{col}: {val:.4f}")

if __name__ == "__main__":
    main()