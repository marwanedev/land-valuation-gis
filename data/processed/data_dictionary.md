# Data dictionary — A GIS and ML-Based Land Parcel Valuation System for Decision Support

Study area: **Serdivan, Sakarya** · listings collected manually 2026-12-01 … 2026-12-04 from sahibinden.com / emlakjet.com / hepsiemlak.com (manual, publicly visible listings) · projected CRS EPSG:32636 · OSM download 2026-12-01.

Files: `regression_dataset.csv` (one row per listing), `value_points.gpkg / .shp / .geojson / .csv`.
The public files contain only the variables the model needs; İlan No, URL and seller type (kimden) are kept in the private report appendix (`private/id_map_private_appendix.csv`) and are linked through `point_id`.

| Column | SHP name | Unit | Source | Date | Resolution | Description |
|---|---|---|---|---|---|---|
| `point_id` | point_id | - | Generated | - | - | Anonymous listing id (public). Maps to İlan No only in the private appendix |
| `source` | source | - | Generated | - | - | 'collected' (manual collection) or 'upload' (added through the app) |
| `ilan_tarihi` | ilan_trh | date | Listing site | collection period | - | Listing date (İlan Tarihi) |
| `latitude` | latitude | deg | Listing map pin, manual | collection period | ~10 m | Parcel centroid latitude WGS84 |
| `longitude` | longitude | deg | Listing map pin, manual | collection period | ~10 m | Parcel centroid longitude WGS84 |
| `x` | x | m | Projected | - | - | Easting, EPSG:32636 |
| `y` | y | m | Projected | - | - | Northing, EPSG:32636 |
| `fiyat_tl` | fiyat_tl | TL | Listing site | collection period | - | Asking price (Fiyat) |
| `area_m2` | area_m2 | m² | Listing site | collection period | - | Parcel area (m²) |
| `unit_tl_m2` | unit_tl_m2 | TL/m² | Computed | - | - | LABEL: unit price = fiyat_tl / area_m2 |
| `imar_durumu` | imar_dur | text | Listing site | collection period | - | Zoning status as written in the ad |
| `imar_cat` | imar_cat | class | Derived | - | - | Harmonised zoning class: Konut, Ticari, Ticari_Konut, Sanayi, Tarla, Tarim, Turizm, Diger |
| `emsal` | emsal | ratio | Listing site | collection period | - | Kaks / Emsal (floor area ratio); missing filled by zoning median |
| `gabari` | gabari | m | Listing site | collection period | - | Gabari (max building height) |
| `tapu_durumu` | tapu_dur | text | Listing site | collection period | - | Title deed status as written in the ad |
| `tapu_cat` | tapu_cat | class | Derived | - | - | Harmonised deed class: Mustakil, Hisseli, Kat, Tahsis_Zilliyet, Belirtilmemis, Diger |
| `ndvi` | ndvi | index | Copernicus Sentinel-2 (GEE COPERNICUS/S2_SR_HARMONIZED) | 2026-06-01..2026-09-30 | 10 m → 30 m | NDVI (B8-B4)/(B8+B4), Sentinel-2 L2A SR median composite 2026-06-01..2026-09-30, 10 m, mean within 100 m |
| `ndbi` | ndbi | index | Copernicus Sentinel-2 (GEE) | 2026-06-01..2026-09-30 | 20 m → 30 m | NDBI (B11-B8)/(B11+B8), Sentinel-2 L2A SR median composite 2026-06-01..2026-09-30, 10 m, mean within 100 m |
| `mndwi` | mndwi | index | Copernicus Sentinel-2 (GEE) | 2026-06-01..2026-09-30 | 20 m → 30 m | MNDWI (B3-B11)/(B3+B11), Sentinel-2 L2A SR median composite 2026-06-01..2026-09-30, 10 m, mean within 100 m |
| `ntl` | ntl | nW/cm²/sr | NOAA VIIRS DNB monthly (GEE NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG) | 2025 | 463 m | Mean night-time light radiance, mean within 100 m |
| `elevation` | elevation | m | NASA SRTM v3 (GEE USGS/SRTMGL1_003) | 2000 | 30 m | Elevation above sea level |
| `slope` | slope | deg | Derived from SRTM | 2000 | 30 m | Terrain slope |
| `builtup_share` | bltup_shr | 0-1 | ESA WorldCover v200 (GEE ESA/WorldCover/v200) | 2021 | 10 m → 30 m | Share of built-up land cover within 100 m |
| `tree_share` | tree_share | 0-1 | ESA WorldCover v200 | 2021 | 10 m → 30 m | Share of tree cover within 100 m |
| `crop_share` | crop_share | 0-1 | ESA WorldCover v200 | 2021 | 10 m → 30 m | Share of cropland within 100 m |
| `builtup_change` | bltup_chg | m² per 100 m cell | JRC GHSL GHS-BUILT-S R2023A (GEE JRC/GHSL/P2023A/GHS_BUILT_S) | 2000→2020 | 100 m | Change in built-up surface (urban growth) |
| `dist_centre` | d_centre | m | City centre point in config.yaml | - | 30 m grid | Euclidean distance to city centre |
| `dist_main_roads` | d_mainrd | m | OpenStreetMap (osmnx) | see osm_metadata.json | 30 m grid | Euclidean distance to nearest main road. OpenStreetMap via Overpass (osmnx), download date in osm_metadata.json |
| `dist_transit` | d_transit | m | OpenStreetMap (osmnx) | see osm_metadata.json | 30 m grid | Euclidean distance to nearest public transport stop / station. OpenStreetMap via Overpass (osmnx), download date in osm_metadata.json |
| `dist_schools` | d_school | m | OpenStreetMap (osmnx) | see osm_metadata.json | 30 m grid | Euclidean distance to nearest school / university. OpenStreetMap via Overpass (osmnx), download date in osm_metadata.json |
| `dist_hospitals` | d_hospit | m | OpenStreetMap (osmnx) | see osm_metadata.json | 30 m grid | Euclidean distance to nearest hospital / clinic. OpenStreetMap via Overpass (osmnx), download date in osm_metadata.json |
| `dist_parks` | d_park | m | OpenStreetMap (osmnx) | see osm_metadata.json | 30 m grid | Euclidean distance to nearest park / garden. OpenStreetMap via Overpass (osmnx), download date in osm_metadata.json |
| `dist_water` | d_water | m | OpenStreetMap (osmnx) | see osm_metadata.json | 30 m grid | Euclidean distance to nearest coast / river / lake. OpenStreetMap via Overpass (osmnx), download date in osm_metadata.json |
| `pred_oof_tl_m2` | pred_oof | TL/m² | Model | - | - | Out-of-fold (spatial CV) predicted unit price of the active model |
| `price_ratio` | price_rat | ratio | Model | - | - | asking unit price / predicted unit price |
| `value_class` | val_class | class | Model | - | - | Underpriced / Fair / Overpriced (±fair_band) |

**Model features (22):** imar_cat, emsal, gabari, area_m2 (log), tapu_cat + ndvi, ndbi, mndwi, ntl, elevation, slope, builtup_share, tree_share, crop_share, builtup_change, dist_centre, dist_main_roads, dist_transit, dist_schools, dist_hospitals, dist_parks, dist_water.

Remote-sensing values are the mean inside a circular buffer of 100 m around each point; all spatial features are stored as bands of `layers/feature_stack.tif` so the application computes them locally for any location.