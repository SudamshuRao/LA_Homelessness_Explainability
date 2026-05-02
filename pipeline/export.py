# pipeline/export.py

import pandas as pd
import h3


def add_geometry(df):
    df["geometry"] = df["hex_id"].apply(
        lambda h: h3.h3_to_geo_boundary(h, geo_json=True)
    )
    return df


def save_geojson(df, path="output.geojson"):
    import geopandas as gpd

    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.GeoSeries.from_wkt(df["geometry"])
    )

    gdf.to_file(path, driver="GeoJSON")