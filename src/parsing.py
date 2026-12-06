"""Reading, parsing and validating listing tables (Turkish number/date formats,
zoning / title-deed harmonisation, coordinate checks with clear error messages)."""
from __future__ import annotations

import io
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

from .meta import IMAR_CATS, TAPU_CATS

_TR = str.maketrans({"ı": "i", "İ": "i", "I": "i", "ğ": "g", "Ğ": "g", "ü": "u", "Ü": "u",
                     "ş": "s", "Ş": "s", "ö": "o", "Ö": "o", "ç": "c", "Ç": "c",
                     "â": "a", "î": "i", "û": "u", "²": "2"})

MONTHS = {"ocak": 1, "subat": 2, "mart": 3, "nisan": 4, "mayis": 5, "haziran": 6, "temmuz": 7,
          "agustos": 8, "eylul": 9, "ekim": 10, "kasim": 11, "aralik": 12}

REQUIRED = ["ilan_tarihi", "latitude", "longitude", "imar_durumu", "area_m2", "fiyat_tl"]
OPTIONAL = ["emsal", "gabari", "tapu_durumu", "mahalle"]
PRIVATE_ONLY = ["ilan_no", "url", "kimden", "collected_on", "notes"]
FORBIDDEN_HINTS = ["telefon", "phone", "tel", "gsm", "satici", "seller", "owner", "ad_soyad", "isim"]

ALIASES = {
    "ilan no": "ilan_no", "ilanno": "ilan_no", "ilan_numarasi": "ilan_no", "listing_id": "ilan_no",
    "ilan tarihi": "ilan_tarihi", "tarih": "ilan_tarihi", "date": "ilan_tarihi",
    "lat": "latitude", "enlem": "latitude", "y_lat": "latitude",
    "lon": "longitude", "lng": "longitude", "long": "longitude", "boylam": "longitude",
    "imar": "imar_durumu", "imar durumu": "imar_durumu", "zoning": "imar_durumu",
    "m2": "area_m2", "metrekare": "area_m2", "alan": "area_m2", "area": "area_m2", "alan_m2": "area_m2",
    "fiyat": "fiyat_tl", "fiyat (tl)": "fiyat_tl", "fiyat_(tl)": "fiyat_tl", "price": "fiyat_tl",
    "kaks": "emsal", "kaks (emsal)": "emsal", "kaks_(emsal)": "emsal", "emsal (kaks)": "emsal",
    "tapu": "tapu_durumu", "tapu durumu": "tapu_durumu",
    "link": "url", "ilan_url": "url",
    "koordinat": "koordinat", "koordinatlar": "koordinat", "coordinates": "koordinat", "coords": "koordinat",
    "koordinat (enlem, boylam)": "koordinat",
}


def norm(s) -> str:
    """Lower-case ASCII-folded Turkish text."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    return re.sub(r"\s+", " ", str(s).translate(_TR).lower()).strip()


def parse_number(x, thousands_dot: bool = True) -> float:
    """Parse '1.250.000 TL', '1,5', '0.30', '%30', 'Belirtilmemiş' ...
    thousands_dot=False for coordinates / ratios where '32.606' is a decimal."""
    if x is None:
        return np.nan
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x) if not pd.isna(x) else np.nan
    s = norm(x)
    if s in ("", "belirtilmemis", "yok", "-", "serbest", "bilinmiyor", "nan", "none"):
        return np.nan
    s = re.sub(r"[^0-9.,\-]", "", s)
    if not s or set(s) <= set("-.,"):
        return np.nan
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        s = s.replace(",", "") if s.count(",") > 1 else s.replace(",", ".")
    elif s.count(".") > 1:
        s = s.replace(".", "")
    elif s.count(".") == 1:
        a, b = s.split(".")
        if thousands_dot and len(b) == 3 and a not in ("", "0", "-0"):
            s = a + b                      # Turkish thousands separator: 1.250
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_emsal(x) -> float:
    v = parse_number(x, thousands_dot=False)
    if np.isfinite(v) and v > 5:          # written as percent, e.g. "%30" or "30"
        v = v / 100.0
    return v


def parse_coords(x):
    """'40.765432, 30.358765' (as copied from a map) -> (lat, lon)."""
    s = "" if x is None or (isinstance(x, float) and np.isnan(x)) else str(x)
    nums = re.findall(r"-?\d+\.\d+", s)
    if len(nums) < 2:                                  # e.g. '40,765432; 30,358765'
        nums = [n.replace(",", ".") for n in re.findall(r"-?\d+,\d+", s)]
    if len(nums) < 2:
        return np.nan, np.nan
    return float(nums[0]), float(nums[1])


def parse_date(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return pd.NaT
    if isinstance(x, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(x)
    s = norm(x)
    for name, num in MONTHS.items():
        if name in s:
            s = s.replace(name, f"-{num:02d}-")
            s = re.sub(r"\s*-\s*", "-", s).strip("-")
            parts = [p for p in s.split("-") if p]
            if len(parts) == 3:              # d-m-y
                s = f"{parts[2]}-{parts[1]}-{int(parts[0]):02d}"
            break
    if re.match(r"^\d{4}-\d{1,2}-\d{1,2}", s):
        return pd.to_datetime(s[:10], errors="coerce")
    return pd.to_datetime(s, dayfirst=True, errors="coerce")


def map_imar(s) -> str:
    t = norm(s)
    if not t:
        return "Diger"
    tic = "ticari" in t or "ticaret" in t
    kon = "konut" in t or "mesken" in t or "villa" in t
    if tic and kon:
        return "Ticari_Konut"
    if tic:
        return "Ticari"
    if kon:
        return "Konut"
    if any(k in t for k in ("sanayi", "depo", "antrepo", "atolye", "imalat")):
        return "Sanayi"
    if "tarla" in t or "arazi" in t:
        return "Tarla"
    if any(k in t for k in ("bag", "bahce", "zeytin", "tarim", "sera", "mera")):
        return "Tarim"
    if any(k in t for k in ("turizm", "turistik", "otel")):
        return "Turizm"
    return "Diger"


def map_tapu(s) -> str:
    t = norm(s)
    if not t or t in ("belirtilmemis", "bilinmiyor"):
        return "Belirtilmemis"
    if "hisse" in t:
        return "Hisseli"
    if "mustakil" in t:
        return "Mustakil"
    if "kat irtifak" in t or "kat mulkiyet" in t:
        return "Kat"
    if "tahsis" in t or "zilliyet" in t:
        return "Tahsis_Zilliyet"
    return "Diger"


def _canon_col(c: str) -> str:
    k = norm(c).replace("-", "_")
    if k in ALIASES:
        return ALIASES[k]
    k2 = k.replace(" ", "_")
    return ALIASES.get(k2, k2)


def read_table(src, filename: str | None = None) -> pd.DataFrame:
    """Read CSV (comma or semicolon, UTF-8 or Windows-1254) or GeoJSON into a DataFrame
    with latitude/longitude columns. `src` may be a path or bytes/file-like."""
    name = (filename or (str(src) if isinstance(src, (str, Path)) else "")).lower()
    if isinstance(src, (bytes, bytearray)):
        raw = bytes(src)
    elif hasattr(src, "read"):
        raw = src.read()
    else:
        raw = Path(src).read_bytes()
    if name.endswith((".geojson", ".json")):
        gdf = gpd.read_file(io.BytesIO(raw))
        if gdf.crs is None:
            gdf = gdf.set_crs(4326)
        gdf = gdf.to_crs(4326)
        if not (gdf.geom_type == "Point").all():
            gdf["geometry"] = gdf.geometry.representative_point()
        df = pd.DataFrame(gdf.drop(columns="geometry"))
        df["latitude"], df["longitude"] = gdf.geometry.y.values, gdf.geometry.x.values
        return df
    if name.endswith((".xlsx", ".xlsm")):
        xl = pd.ExcelFile(io.BytesIO(raw))
        sheet = "Listings" if "Listings" in xl.sheet_names else xl.sheet_names[0]
        df = xl.parse(sheet, dtype=str)
        df = df.dropna(how="all")
        key = [c for c in df.columns if _canon_col(c) in ("ilan_no", "url", "koordinat", "latitude", "fiyat_tl")]
        return df.dropna(subset=key, how="all") if key else df
    for enc in ("utf-8-sig", "cp1254", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    return pd.read_csv(io.StringIO(text), sep=None, engine="python", dtype=str)


def validate_listings(df: pd.DataFrame, area_geom, mode: str = "upload"):
    """Validate a listing table.

    mode='private' : the manually collected file (ilan_no and url are required)
    mode='upload'  : new listings uploaded through the app (private columns are dropped)

    Returns (clean_df, errors_df, warnings_list). Rows with errors are excluded.
    """
    warnings: list[str] = []
    errors: list[dict] = []
    df = df.copy()
    df.columns = [_canon_col(c) for c in df.columns]
    df = df.loc[:, ~pd.Index(df.columns).duplicated()]

    bad_cols = [c for c in df.columns if any(h == c or c.startswith(h + "_") or c.endswith("_" + h)
                                             for h in FORBIDDEN_HINTS)]
    if bad_cols:
        df = df.drop(columns=bad_cols)
        warnings.append(f"Removed columns that may hold personal data (seller name / phone): {bad_cols}. "
                        "Seller names and phone numbers must not be recorded.")

    if "koordinat" in df.columns and not {"latitude", "longitude"} <= set(df.columns):
        ll = df["koordinat"].map(parse_coords)
        df["latitude"], df["longitude"] = ll.str[0], ll.str[1]
    required = REQUIRED + (["ilan_no", "url"] if mode == "private" else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        errors.append({"row": "-", "column": ", ".join(missing),
                       "error": f"Missing required column(s): {missing}. Use the template header: "
                                f"{', '.join(required + OPTIONAL)}"})
        return pd.DataFrame(), pd.DataFrame(errors), warnings

    if mode == "upload":
        drop = [c for c in PRIVATE_ONLY if c in df.columns]
        if drop:
            df = df.drop(columns=drop)
            warnings.append(f"Private columns {drop} were ignored (not stored in the public system).")
    for c in OPTIONAL:
        if c not in df.columns:
            df[c] = np.nan

    out = pd.DataFrame(index=df.index)
    out["ilan_tarihi"] = df["ilan_tarihi"].map(parse_date)
    out["latitude"] = df["latitude"].map(lambda v: parse_number(v, False))
    out["longitude"] = df["longitude"].map(lambda v: parse_number(v, False))
    out["fiyat_tl"] = df["fiyat_tl"].map(parse_number)
    out["area_m2"] = df["area_m2"].map(parse_number)
    out["imar_durumu"] = df["imar_durumu"].astype(str).str.strip()
    out["imar_cat"] = df["imar_durumu"].map(map_imar)
    out["emsal"] = df["emsal"].map(parse_emsal)
    out["gabari"] = df["gabari"].map(lambda v: parse_number(v, False))
    out["tapu_durumu"] = df["tapu_durumu"].fillna("Belirtilmemiş").astype(str).str.strip()
    out["tapu_cat"] = df["tapu_durumu"].map(map_tapu)
    out["mahalle"] = df["mahalle"]
    for c in PRIVATE_ONLY:
        if c in df.columns:
            out[c] = df[c]

    def err(i, col, msg):
        errors.append({"row": int(i) + 2, "column": col, "error": msg})   # +2: header + 1-based

    for i, r in out.iterrows():
        if pd.isna(r.ilan_tarihi):
            err(i, "ilan_tarihi", f"Cannot read date '{df.at[i, 'ilan_tarihi']}' (use YYYY-MM-DD or 15.10.2026)")
        lat, lon = r.latitude, r.longitude
        if not (np.isfinite(lat) and np.isfinite(lon)):
            err(i, "latitude/longitude", "Missing or non-numeric coordinate")
        elif not (-90 <= lat <= 90 and -180 <= lon <= 180):
            err(i, "latitude/longitude", f"Coordinate out of range ({lat}, {lon})")
        elif area_geom is not None and not area_geom.covers(Point(lon, lat)):
            if area_geom.covers(Point(lat, lon)):
                err(i, "latitude/longitude", f"Latitude and longitude look swapped ({lat}, {lon})")
            else:
                err(i, "latitude/longitude", f"Point ({lat:.5f}, {lon:.5f}) is outside the study area")
        if not (np.isfinite(r.fiyat_tl) and r.fiyat_tl > 0):
            err(i, "fiyat_tl", f"Price must be a positive number, got '{df.at[i, 'fiyat_tl']}'")
        if not (np.isfinite(r.area_m2) and r.area_m2 > 0):
            err(i, "area_m2", f"Area must be a positive number, got '{df.at[i, 'area_m2']}'")
        if np.isfinite(r.emsal) and not (0 < r.emsal <= 5):
            err(i, "emsal", f"Emsal {r.emsal} outside 0–5")
        if mode == "private":
            if not str(df.at[i, "url"]).startswith("http"):
                err(i, "url", "Each listing must keep its URL as reference")
            if not str(df.at[i, "ilan_no"]).strip() or str(df.at[i, "ilan_no"]) == "nan":
                err(i, "ilan_no", "İlan No is missing")

    unknown = sorted(set(out.loc[out.imar_cat == "Diger", "imar_durumu"]) - {"", "nan"})
    if unknown:
        warnings.append(f"Zoning values mapped to 'Diger' (other): {unknown[:10]}")

    bad_rows = {e["row"] - 2 for e in errors if e["row"] != "-"}
    clean = out.drop(index=[i for i in out.index if i in bad_rows])
    clean["unit_tl_m2"] = clean["fiyat_tl"] / clean["area_m2"]
    clean = clean.reset_index(drop=True)
    return clean, pd.DataFrame(errors, columns=["row", "column", "error"]), warnings


def load_study_area(paths):
    """Study-area polygon (WGS84 shapely geometry)."""
    from shapely.geometry import box
    from .config import CFG
    if paths.study_area.exists():
        g = gpd.read_file(paths.study_area)
        g = g.set_crs(4326) if g.crs is None else g.to_crs(4326)
        return g.union_all()
    return box(*CFG["study_area"]["bbox"])
