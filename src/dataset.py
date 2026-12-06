"""Listing preparation, spatial regression dataset, data dictionary and
spatial autocorrelation (Global Moran's I + LISA)."""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd

from .config import CFG, Paths
from .meta import META, SHP_ALIAS, SPATIAL_FEATURES
from .parsing import load_study_area, read_table, validate_listings
from .rasters import CRS, read_stack, sample_stack, to_xy

PUBLIC_COLS = ["point_id", "source", "ilan_tarihi", "latitude", "longitude", "x", "y", "fiyat_tl",
               "area_m2", "unit_tl_m2", "imar_durumu", "imar_cat", "emsal", "gabari",
               "tapu_durumu", "tapu_cat"]


def same_plot_once(df: pd.DataFrame) -> pd.DataFrame:
    """Some advertisements offer several neighbouring plots under one İlan No. Rows of the same ad whose
    points are further apart than half a plot width (sqrt(m²)/2, at least 10 m; long narrow plots allowed)
    are separate plots; rows closer than that are the same plot recorded twice and are counted once."""
    if "ilan_no" not in df or df.empty:
        return df
    x, y = to_xy(df.longitude.values, df.latitude.values)
    pts = pd.DataFrame({"x": x, "y": y}, index=df.index)
    keep = []
    for _, g in df.groupby("ilan_no", sort=False):
        kept = []
        for i, r in g.iterrows():
            sep = max(np.sqrt(r.area_m2) / 2, 10.0)
            if all(np.hypot(pts.at[i, "x"] - pts.at[j, "x"], pts.at[i, "y"] - pts.at[j, "y"]) > sep for j in kept):
                kept.append(i)
        keep += kept
    return df.loc[sorted(keep)]


def clean_outliers(df: pd.DataFrame, log=print) -> pd.DataFrame:
    c = CFG["cleaning"]
    n0 = len(df)
    df = same_plot_once(df)
    df = df.drop_duplicates(["latitude", "longitude", "fiyat_tl", "area_m2"])
    df = df[(df.area_m2 >= c["min_area_m2"]) & (df.area_m2 <= c["max_area_m2"])]
    lu = np.log(df.unit_tl_m2)
    q1, q3 = lu.quantile([.25, .75])
    k = c["iqr_k"] * (q3 - q1)
    df = df[(lu >= q1 - k) & (lu <= q3 + k)]
    log(f"Cleaning: {n0} → {len(df)} listings (same plot recorded twice, area limits, log-IQR outliers k={c['iqr_k']})")
    return df


def prepare_listings(paths: Paths, log=print) -> pd.DataFrame:
    """Read the PRIVATE manual collection file, validate and clean it."""
    area = load_study_area(paths)
    src = paths.listings_source()
    log(f"Reading listings from {src.name}")
    raw = read_table(src)
    clean, errors, warns = validate_listings(raw, area, mode="private")
    for w in warns:
        log("WARNING:", w)
    if len(errors):
        errors.to_csv(paths.private / "validation_errors.csv", index=False)
        log(f"{len(errors)} validation errors → {paths.private / 'validation_errors.csv'} (rows excluded)")
    clean = clean_outliers(clean, log)
    clean = clean.sort_values(["ilan_tarihi", "ilan_no"]).reset_index(drop=True)
    clean["point_id"] = [f"LP{i:04d}" for i in range(1, len(clean) + 1)]
    clean["source"] = "collected"
    d0, d1 = clean.ilan_tarihi.min(), clean.ilan_tarihi.max()
    log(f"{len(clean)} listings, listing dates {d0:%Y-%m-%d} … {d1:%Y-%m-%d}")
    return clean


def add_spatial(df: pd.DataFrame, stack) -> pd.DataFrame:
    df = df.copy()
    df["x"], df["y"] = to_xy(df.longitude.values, df.latitude.values)
    feats = sample_stack(stack, df.x.values, df.y.values)
    for c in SPATIAL_FEATURES:
        df[c] = feats[c].values
    return df


def load_uploaded(paths: Paths) -> pd.DataFrame:
    if not paths.uploaded_listings.exists():
        return pd.DataFrame()
    u = pd.read_csv(paths.uploaded_listings, parse_dates=["ilan_tarihi"])
    return u


def build_dataset(paths: Paths, log=print) -> pd.DataFrame:
    stack = read_stack(paths)
    parts = []
    if paths.listings_source() is not None:
        priv = add_spatial(prepare_listings(paths, log), stack)
        priv_cols = ["point_id", "ilan_no", "url", "kimden"] + [c for c in priv.columns if c not in
                                                                ("point_id", "ilan_no", "url", "kimden")]
        priv[[c for c in priv_cols if c in priv]].to_csv(paths.private_dataset, index=False)
        priv[["point_id", "ilan_no", "url", "ilan_tarihi"] + (["kimden"] if "kimden" in priv else [])] \
            .to_csv(paths.id_map, index=False)
        log(f"Private dataset + appendix id map → {paths.private}")
        parts.append(priv)
    elif paths.regression_csv.exists():           # e.g. hosted app: no private file available
        old = pd.read_csv(paths.regression_csv, parse_dates=["ilan_tarihi"])
        parts.append(add_spatial(old[old.source == "collected"].drop(columns=SPATIAL_FEATURES, errors="ignore"), stack))
    up = load_uploaded(paths)
    if len(up):
        parts.append(add_spatial(up, stack))
        log(f"+ {len(up)} uploaded listings")
    if not parts:
        raise FileNotFoundError(f"No listings found. Put your collection in {paths.listings_xlsx} or {paths.listings_raw}")
    df = pd.concat(parts, ignore_index=True)
    miss = df[SPATIAL_FEATURES].isna().any(axis=1)
    if miss.any():
        log(f"WARNING: {miss.sum()} listings fall outside the feature grid and are dropped")
        df = df[~miss]
    pub = df[PUBLIC_COLS + SPATIAL_FEATURES].copy()
    pub["ilan_tarihi"] = pd.to_datetime(pub.ilan_tarihi, format="mixed").dt.strftime("%Y-%m-%d")
    pub.to_csv(paths.regression_csv, index=False)
    log(f"regression_dataset.csv: {len(pub)} rows × {pub.shape[1]} columns")
    write_value_points(paths, pub)
    write_data_dictionary(paths, pub)
    return pub


def to_gdf(df: pd.DataFrame) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(df.copy(), geometry=gpd.points_from_xy(df.longitude, df.latitude), crs=4326)


def write_value_points(paths: Paths, pub: pd.DataFrame, extra: pd.DataFrame | None = None):
    df = pub.copy()
    if extra is not None:
        df = df.merge(extra, on="point_id", how="left")
    df["ilan_tarihi"] = pd.to_datetime(df.ilan_tarihi, format="mixed").dt.strftime("%Y-%m-%d")
    df.to_csv(paths.value_points_csv, index=False)
    g = to_gdf(df)
    g.to_file(paths.value_points_gpkg, layer="value_points", driver="GPKG")
    g.to_file(paths.value_points_geojson, driver="GeoJSON")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g.rename(columns=SHP_ALIAS).to_file(paths.value_points_shp, encoding="utf-8")


def write_data_dictionary(paths: Paths, pub: pd.DataFrame):
    osm_date = "-"
    if paths.osm_meta.exists():
        osm_date = json.loads(paths.osm_meta.read_text())["downloaded"]
    c = CFG["collection"]
    lines = [f"# Data dictionary — {CFG['project']['title']}", "",
             f"Study area: **{CFG['study_area']['name']}, {CFG['study_area']['province']}** · "
             f"listings collected manually {c['start']} … {c['end']} from {c['source']} · "
             f"projected CRS {CRS} · OSM download {osm_date}.", "",
             "Files: `regression_dataset.csv` (one row per listing), `value_points.gpkg / .shp / .geojson / .csv`.",
             "The public files contain only the variables the model needs; İlan No, URL and seller type (kimden) "
             "are kept in the private report appendix (`private/id_map_private_appendix.csv`) and are linked through `point_id`.",
             "", "| Column | SHP name | Unit | Source | Date | Resolution | Description |",
             "|---|---|---|---|---|---|---|"]
    for col in list(pub.columns) + ["pred_oof_tl_m2", "price_ratio", "value_class"]:
        u, s, d, r, desc = META.get(col, ("-", "-", "-", "-", ""))
        lines.append(f"| `{col}` | {SHP_ALIAS.get(col, col)} | {u} | {s} | {d} | {r} | {desc} |")
    lines += ["", "**Model features (22):** imar_cat, emsal, gabari, area_m2 (log), tapu_cat + "
              + ", ".join(SPATIAL_FEATURES) + ".", "",
              "Remote-sensing values are the mean inside a circular buffer of "
              f"{CFG['features']['buffer_m']} m around each point; all spatial features are stored as bands of "
              "`layers/feature_stack.tif` so the application computes them locally for any location."]
    paths.data_dictionary.write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------------- Moran / LISA
def spatial_autocorrelation(paths: Paths, df: pd.DataFrame, k: int = 8, log=print) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from esda.moran import Moran, Moran_Local
    from libpysal.weights import KNN

    xy = df[["x", "y"]].to_numpy(float).copy()
    dup = pd.DataFrame(xy).duplicated().to_numpy()
    xy[dup] += np.random.default_rng(0).normal(0, 0.5, (dup.sum(), 2))   # split identical pins
    w = KNN.from_array(xy, k=k)
    w.transform = "r"
    y = np.log(df.unit_tl_m2.to_numpy(float))
    mi = Moran(y, w, permutations=999)
    lisa = Moran_Local(y, w, permutations=999, seed=42)
    lab = np.array(["Not significant"] * len(y), dtype=object)
    sig = lisa.p_sim < 0.05
    for q, name in {1: "High-High", 2: "Low-High", 3: "Low-Low", 4: "High-Low"}.items():
        lab[sig & (lisa.q == q)] = name
    res = {"variable": "log(unit_tl_m2)", "weights": f"KNN k={k}, row-standardised", "n": int(len(y)),
           "morans_I": float(mi.I), "expected_I": float(mi.EI), "z": float(mi.z_sim), "p_sim": float(mi.p_sim),
           "lisa_counts": pd.Series(lab).value_counts().to_dict()}
    (paths.outputs / "morans_i.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    log(f"Global Moran's I = {mi.I:.3f} (z={mi.z_sim:.2f}, p={mi.p_sim:.3f})")

    g = to_gdf(df[["point_id", "latitude", "longitude", "unit_tl_m2"]]).to_crs(CRS)
    g["lisa"] = lab
    g["lisa_p"] = lisa.p_sim
    g.to_crs(4326).to_file(paths.outputs / "lisa_points.geojson", driver="GeoJSON")
    colors = {"High-High": "#d7191c", "Low-Low": "#2c7bb6", "High-Low": "#fdae61",
              "Low-High": "#abd9e9", "Not significant": "#d0d0d0"}
    fig, ax = plt.subplots(figsize=(8, 7))
    _outline(paths, ax)
    for name, col in colors.items():
        s = g[g.lisa == name]
        if len(s):
            s.plot(ax=ax, color=col, markersize=22, edgecolor="k", linewidth=.3, label=f"{name} ({len(s)})")
    ax.legend(title="LISA cluster (p<0.05)", loc="lower left", fontsize=8)
    ax.set_title(f"LISA map of land unit price — Moran's I={mi.I:.3f}, p={mi.p_sim:.3f}")
    ax.set_axis_off(); fig.tight_layout(); fig.savefig(paths.outputs / "lisa_map.png", dpi=150); plt.close(fig)
    return res


def _outline(paths, ax):
    a = gpd.GeoSeries([load_study_area(paths)], crs=4326).to_crs(CRS)
    a.boundary.plot(ax=ax, color="k", linewidth=.8)
