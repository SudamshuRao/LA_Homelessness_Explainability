# pipeline/train_snn.py

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from pipeline.snn_hinge import SNNHinge


def train_snn(df, epochs=10):

    y = df["tent_present"].values

    X = df.drop(columns=[
        "hex_id",
        "tent_present",
        "tent_count",
        "center_lat_x",
        "center_lon_x",
        "center_lat_y",
        "center_lon_y"
    ], errors="ignore")

    X = X.loc[:, ~X.columns.str.contains("coords")]
    X = X.loc[:, ~X.columns.str.contains("names")]

    X = X.select_dtypes(include=["number"]).values

    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

    # reshape to (N, C, 1, 1)
    X_tensor = X_tensor.unsqueeze(-1).unsqueeze(-1)

    dataset = TensorDataset(X_tensor, y_tensor)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    C = X.shape[1]
    model = SNNHinge(in_channels=C, num_hinges=6)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(epochs):
        total = 0

        for xb, yb in loader:
            optimizer.zero_grad()

            logits = model(xb)
            logits = logits.squeeze(-1).squeeze(-1)   # (B,1)
            loss = criterion(logits, yb)

            loss.backward()
            optimizer.step()

            total += loss.item()

        print(f"Epoch {epoch+1}: loss = {total/len(loader):.4f}")

    return model, X_tensor