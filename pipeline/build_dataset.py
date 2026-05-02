import pandas as pd


import pandas as pd


def build_dataset(tent_path, enrich_path):

    tents = pd.read_csv(tent_path)
    enrich = pd.read_csv(enrich_path, low_memory=False)

    print("TENTS COLUMNS:", tents.columns)
    print("ENRICH COLUMNS:", enrich.columns)

    # --- rename h3_id → hex_id for consistency ---
    tents = tents.rename(columns={"h3_id": "hex_id"})
    enrich = enrich.rename(columns={"h3_id": "hex_id"})

    # --- create binary target ---
    tents["tent_present"] = (tents["tent_count"] > 0).astype(int)

    # --- merge ---
    df = tents.merge(enrich, on="hex_id", how="inner")

    print("Merged shape:", df.shape)

    return df


if __name__ == "__main__":
    df = build_dataset(
        "data/raw/san_diego_hex_tents_r10.csv",
        "data/raw/sandiego_final_enriched.csv"
    )

    df.to_csv("data/processed/final_dataset.csv", index=False)