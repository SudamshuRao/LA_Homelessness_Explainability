# pipeline/ingest.py

import rasterio

def load_raster(path):
    src = rasterio.open(path)
    data = src.read()  # (bands, H, W)
    return src, data