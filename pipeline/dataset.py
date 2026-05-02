# pipeline/dataset.py

import numpy as np
import pandas as pd
import h3
from tqdm import tqdm


def raster_to_hex(src, data, resolution=8):
    """
    Convert raster → hex-level dataframe
    """

    transform = src.transform
    height = src.height
    width = src.width

    hex_dict = {}

    for y in tqdm(range(height)):
        for x in range(width):

            lon, lat = transform * (x, y)

            hex_id = h3.geo_to_h3(lat, lon, resolution)

            if hex_id not in hex_dict:
                hex_dict[hex_id] = []

            pixel_values = data[:, y, x]
            hex_dict[hex_id].append(pixel_values)

    rows = []

    for hex_id, values in hex_dict.items():
        values = np.array(values)

        mean_vals = values.mean(axis=0)

        row = {
            "hex_id": hex_id
        }

        for i, val in enumerate(mean_vals):
            row[f"feature_{i}"] = val

        rows.append(row)

    df = pd.DataFrame(rows)
    return df