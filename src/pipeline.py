"""Command-line pipeline.

    python -m src.pipeline all        # stack → dataset → autocorr → train → map
    python -m src.pipeline stack | dataset | autocorr | train | map
    python -m src.pipeline train --quick   # no tuning (first grid entry only)

"""
from __future__ import annotations

import argparse

import pandas as pd

from .config import Paths
from .dataset import build_dataset, spatial_autocorrelation, write_value_points
from .mapping import listing_classes, make_value_maps
from .model import load_bundle, train
from .rasters import build_feature_stack, read_stack


def main(argv=None):
    import sys
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding="utf-8")
        except Exception:
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["stack", "dataset", "autocorr", "train", "map", "all"])
    ap.add_argument("--quick", action="store_true", help="skip hyper-parameter tuning")
    a = ap.parse_args(argv)
    P = Paths().ensure()
    print(f"Data root: {P.root}")
    steps = ["stack", "dataset", "autocorr", "train", "map"] if a.step == "all" else [a.step]
    for s in steps:
        print(f"\n=== {s} ===")
        if s == "stack":
            st = build_feature_stack(P)
            print(f"feature_stack.tif: {st.arr.shape[0]} bands, {st.shape[0]}×{st.shape[1]} cells")
        elif s == "dataset":
            build_dataset(P)
        elif s == "autocorr":
            spatial_autocorrelation(P, pd.read_csv(P.regression_csv))
        elif s == "train":
            train(P, pd.read_csv(P.regression_csv, parse_dates=["ilan_tarihi"]), tune=not a.quick,
                  note="pipeline")
        elif s == "map":
            b = load_bundle(P)
            make_value_maps(P, read_stack(P), b)
            df = pd.read_csv(P.regression_csv, parse_dates=["ilan_tarihi"])
            cls = listing_classes(df, b)
            write_value_points(P, df, extra=cls)
            print(cls.value_class.value_counts().to_string())


if __name__ == "__main__":
    main()
