"""Configuration and standard file paths."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

with open(ROOT / "config.yaml", encoding="utf-8") as _f:
    CFG = yaml.safe_load(_f)


class Paths:
    """All file locations, relative to a data root (default: data/)."""

    def __init__(self, root: str | Path | None = None):
        if root is None:
            root = os.environ.get("LVS_DATA_ROOT", CFG["paths"]["data_root"])
        r = Path(root)
        if not r.is_absolute():
            r = ROOT / r
        self.root = r
        self.private = r / "private"          # NEVER committed (URLs, ilan no, kimden)
        self.layers = r / "layers"
        self.osm = r / "layers" / "osm"
        self.processed = r / "processed"
        self.models = r / "models"
        self.outputs = r / "outputs"
        self.uploads = r / "uploads"
        self.upload_layers = r / "uploads" / "layers"

        # inputs
        self.listings_raw = self.private / "listings_raw.csv"
        self.listings_xlsx = self.private / "listings_raw.xlsx"   # the collection workbook
        self.study_area = self.layers / "study_area.geojson"
        self.gee_features = self.layers / "gee_features.tif"
        self.mahalle = self.layers / "mahalle.geojson"
        self.osm_meta = self.osm / "osm_metadata.json"
        # built
        self.feature_stack = self.layers / "feature_stack.tif"
        self.private_dataset = self.private / "regression_dataset_private.csv"
        self.id_map = self.private / "id_map_private_appendix.csv"
        self.regression_csv = self.processed / "regression_dataset.csv"
        self.value_points_csv = self.processed / "value_points.csv"
        self.value_points_gpkg = self.processed / "value_points.gpkg"
        self.value_points_shp = self.processed / "value_points.shp"
        self.value_points_geojson = self.processed / "value_points.geojson"
        self.data_dictionary = self.processed / "data_dictionary.md"
        self.uploaded_listings = self.uploads / "listings_uploaded.csv"
        self.registry = self.models / "registry.json"

    def ensure(self) -> "Paths":
        for d in (self.private, self.layers, self.osm, self.processed, self.models,
                  self.outputs, self.uploads, self.upload_layers):
            d.mkdir(parents=True, exist_ok=True)
        return self

    def listings_source(self) -> Path | None:
        """The private collection file: the Excel workbook if present, else the CSV."""
        for p in (self.listings_xlsx, self.listings_raw):
            if p.exists():
                return p
        return None

    def osm_layer(self, name: str) -> Path:
        return self.osm / f"{name}.gpkg"

    def upload_layer(self, name: str) -> Path:
        return self.upload_layers / f"{name}.gpkg"


def project_header_text() -> str:
    p = CFG["project"]
    names = ", ".join(m["name"] for m in p["members"])
    return f"{p['title']} | Members: {names} | Supervisor: {p['supervisor']}"
