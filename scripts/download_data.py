"""Download the UCI Online Retail II data (about 44 MB) and save it as data/raw/online_retail_II.csv.gz.

Source: https://archive.ics.uci.edu/dataset/502/online+retail+ii  (licence: CC BY 4.0)
"""
import io
import pathlib
import urllib.request
import zipfile

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
OUT = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw" / "online_retail_II.csv.gz"


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading", URL)
    with urllib.request.urlopen(URL, timeout=600) as r:
        archive = zipfile.ZipFile(io.BytesIO(r.read()))
    name = next(n for n in archive.namelist() if n.endswith(".xlsx"))
    print("Reading", name, "(both sheets; this takes a minute or two)")
    sheets = pd.read_excel(archive.open(name), sheet_name=None, dtype={"Invoice": str, "StockCode": str})
    df = pd.concat(sheets.values(), ignore_index=True)
    df.to_csv(OUT, index=False, compression="gzip")
    print(f"Saved {len(df):,} rows to {OUT}")


if __name__ == "__main__":
    main()
