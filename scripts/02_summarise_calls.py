"""Summarise real demultiplexing calls: class composition per method and pairwise agreement.

Input: a CSV with one row per cell barcode and one column per method's call.
Adapt/export your HADGE outputs into this shape (one column per method).

Run:  python scripts/02_summarise_calls.py calls.csv --barcode-col barcode \
          --method-cols htodemux vireo demuxsnp
"""
import argparse
from itertools import combinations

import pandas as pd

from demux_rescue.evaluate import standardise_class


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("csv")
    p.add_argument("--barcode-col", default="barcode")
    p.add_argument("--method-cols", nargs="+", required=True)
    a = p.parse_args()

    df = pd.read_csv(a.csv, index_col=a.barcode_col)
    classes = df[a.method_cols].fillna("unassigned").apply(lambda s: s.map(standardise_class))

    print(f"Cells: {len(df)}\n")
    comp = classes.apply(lambda s: s.value_counts(normalize=True) * 100)
    comp = comp.reindex(["singlet", "doublet", "negative"]).fillna(0).round(1)
    print("Class composition (% of cells) per method:")
    print(comp.T.to_string(), "\n")

    agree = pd.DataFrame(index=a.method_cols, columns=a.method_cols, dtype=float)
    for m in a.method_cols:
        agree.loc[m, m] = 1.0
    for m1, m2 in combinations(a.method_cols, 2):
        agree.loc[m1, m2] = agree.loc[m2, m1] = (classes[m1] == classes[m2]).mean()
    print("Pairwise agreement at class level (singlet/doublet/negative):")
    print(agree.round(3).to_string())


if __name__ == "__main__":
    main()
