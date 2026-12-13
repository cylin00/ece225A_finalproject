from __future__ import annotations

import argparse
import json
import os
import re
import ssl
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MERGED_PATH = DATA_DIR / "merged_annual.csv"
MANUAL_PATH = DATA_DIR / "manual_annual.csv"

SHILLER_HOME = "https://shillerdata.com/"
FIG31_FALLBACK = "http://www.econ.yale.edu/~shiller/data/Fig3-1.xls"
JST_URL = "https://www.macrohistory.net/app/download/9834512569/JSTdatasetR6.xlsx"
OIL_URL = "https://ourworldindata.org/grapher/crude-oil-prices.csv?v=1"
DBNOMICS = "https://api.db.nomics.world/v22/series/"
IMF_RELEASE = "IMF/WEO:2025-04"
IMF_LAST_ACTUAL = 2024
DBNOMICS_SERIES = {
    "imf_gdppc": f"{IMF_RELEASE}/USA.NGDPRPC.national_currency",
    "imf_unemp": f"{IMF_RELEASE}/USA.LUR.pcent_total_labor_force",
    "imf_balance": f"{IMF_RELEASE}/USA.GGXCNL_NGDP.pcent_gdp",
    "tbill": "FED/H15/RIFSGFSM03_N.A",
}
USER_AGENT = "Mozilla/5.0 (compatible; research-data-script)"

VARIABLES = ["RHP", "FISPOL", "RGDPPC", "UNEMPL", "LTR", "STR", "INFL",
             "POP", "RCONSTR", "RSP", "ROILP"]


# --------------------------------------------------------------------------
# download helpers
# --------------------------------------------------------------------------
def _ssl_context() -> ssl.SSLContext:
    # python.org builds on macOS ship without CA certificates; fall back to the
    # system bundle that curl uses.
    for cafile in (os.environ.get("SSL_CERT_FILE"), "/etc/ssl/cert.pem"):
        if cafile and os.path.exists(cafile):
            return ssl.create_default_context(cafile=cafile)
    return ssl.create_default_context()


def _fetch(url: str, timeout: float = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
        return resp.read()


def _cached(name: str, url_fn, refresh: bool) -> Path:
    """Download to data/raw/<name> unless already cached."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / name
    if path.exists() and not refresh:
        return path
    url = url_fn() if callable(url_fn) else url_fn
    print(f"  downloading {name} <- {url}")
    path.write_bytes(_fetch(url))
    return path


def _shiller_links() -> dict[str, str]:
    """Scrape shillerdata.com for the current (versioned) download URLs."""
    html = _fetch(SHILLER_HOME).decode("utf-8", errors="replace")
    links = {}
    for href in re.findall(r'href="([^"]+\.xlsx?[^"]*)"', html):
        url = "https:" + href if href.startswith("//") else href
        low = url.lower()
        if "fig3-1" in low:
            links.setdefault("fig3-1", url)
        elif "ie_data" in low:
            links.setdefault("ie_data", url)
    return links


def download_shiller(refresh: bool = False) -> tuple[Path, Path]:
    links: dict[str, str] = {}

    def link(key, fallback=None):
        def resolve():
            if not links:
                try:
                    links.update(_shiller_links())
                except Exception as exc:  # site layout/network problem
                    print(f"  could not scrape {SHILLER_HOME}: {exc}")
            if key in links:
                return links[key]
            if fallback:
                return fallback
            raise RuntimeError(f"no download link for {key} on {SHILLER_HOME}")
        return resolve

    fig = _cached("Fig3-1.xls", link("fig3-1", FIG31_FALLBACK), refresh)
    ie = _cached("ie_data.xls", link("ie_data"), refresh)
    return fig, ie


def download_dbnomics(name: str, series: str, refresh: bool = False) -> pd.Series:
    path = _cached(f"dbnomics_{name}.json", DBNOMICS + series + "?observations=1", refresh)
    doc = json.loads(path.read_text())["series"]["docs"][0]
    s = pd.Series(pd.to_numeric(doc["value"], errors="coerce"),
                  index=[int(str(p)[:4]) for p in doc["period"]])
    return s.dropna()


# --------------------------------------------------------------------------
# parsers
# --------------------------------------------------------------------------
def _annual(year_col: pd.Series, value_col: pd.Series, how: str = "mean") -> pd.Series:
    df = pd.DataFrame({"year": pd.to_numeric(year_col, errors="coerce"),
                       "v": pd.to_numeric(value_col, errors="coerce")}).dropna()
    df["year"] = np.floor(df["year"] + 1e-6).astype(int)
    g = df.groupby("year")["v"]
    return g.first() if how == "first" else g.mean()


def parse_fig31(path: Path, rhp_agg: str = "mean") -> pd.DataFrame:
    """Columns (0-based) of the 'Data' sheet, data from row 7:
    0 date (annual to 1952, monthly fractions from 1953), 1 real home price,
    2 year, 3 real building cost, 4 population, 5 long rate,
    17 year, 18 CPI annual."""
    raw = pd.read_excel(path, sheet_name=0, header=None).iloc[7:]
    return pd.DataFrame({
        "RHP": _annual(raw[0], raw[1], rhp_agg),
        "RCONSTR": _annual(raw[2], raw[3]),
        "POP": _annual(raw[2], raw[4]),
        "LTR": _annual(raw[2], raw[5]),
        "CPI": _annual(raw[17], raw[18]),
    })


def parse_ie_data(path: Path) -> pd.DataFrame:
    """'Data' sheet, data from row 8: col 5 = date fraction, col 7 = real price."""
    raw = pd.read_excel(path, sheet_name="Data", header=None).iloc[8:]
    return pd.DataFrame({"RSP": _annual(raw[5], raw[7])})


def parse_jst(path: Path) -> pd.DataFrame:
    jst = pd.read_excel(path)
    us = jst[jst["iso"] == "USA"].set_index("year").sort_index()
    us.index = us.index.astype(int)
    return pd.DataFrame({
        "RGDPPC": us["rgdpmad"],
        "UNEMPL": us["unemp"],
        "STR": us["stir"],
        "FISPOL": (us["revenue"] - us["expenditure"]) / us["gdp"] * 100,
        "JST_CPI": us["cpi"],
    })


def parse_oil(path: Path) -> pd.Series:
    oil = pd.read_csv(path)
    return oil.set_index("Year").iloc[:, -1].rename("OIL_NOMINAL")


# --------------------------------------------------------------------------
# splicing
# --------------------------------------------------------------------------
def chain_by_growth(base: pd.Series, ext: pd.Series) -> pd.Series:
    """Extend `base` past its last year with the growth rates of `ext`."""
    base = base.dropna()
    out = base.copy()
    for year in sorted(t for t in ext.index if t > base.index.max()):
        if year - 1 in ext.index and year - 1 in out.index:
            out.loc[year] = out.loc[year - 1] * ext.loc[year] / ext.loc[year - 1]
    return out


def append_levels(base: pd.Series, ext: pd.Series, shift_years=None) -> pd.Series:
    """Extend `base` with the levels of `ext`, optionally shifted by the mean
    gap (base - ext) over `shift_years`."""
    base = base.dropna()
    shift = 0.0
    if shift_years is not None:
        common = [t for t in shift_years if t in base.index and t in ext.index]
        shift = float((base.loc[common] - ext.loc[common]).mean())
    later = ext[ext.index > base.index.max()] + shift
    return pd.concat([base, later])


# --------------------------------------------------------------------------
# merge
# --------------------------------------------------------------------------
def build_dataset(refresh: bool = False, rhp_agg: str = "mean",
                  start: int = 1890) -> pd.DataFrame:
    print("Shiller data")
    fig, ie = download_shiller(refresh)
    df = parse_fig31(fig, rhp_agg).join(parse_ie_data(ie), how="outer")

    print("JST Macrohistory database")
    jst = parse_jst(_cached("JSTdatasetR6.xlsx", JST_URL, refresh))

    print("OWID crude oil prices")
    oil = parse_oil(_cached("owid_crude_oil_prices.csv", OIL_URL, refresh))

    print("DBnomics (IMF WEO, Fed H.15)")
    ext = {k: download_dbnomics(k, s, refresh) for k, s in DBNOMICS_SERIES.items()}
    imf = {k: v.loc[:IMF_LAST_ACTUAL] for k, v in ext.items() if k.startswith("imf_")}

    df["RGDPPC"] = chain_by_growth(jst["RGDPPC"], imf["imf_gdppc"])
    # IMF (BLS) where available: JST R6 has a typo for 2019 (2.0 instead of 3.7)
    df["UNEMPL"] = imf["imf_unemp"].combine_first(jst["UNEMPL"])
    df["STR"] = append_levels(jst["STR"], ext["tbill"])
    df["FISPOL"] = append_levels(jst["FISPOL"], imf["imf_balance"],
                                 shift_years=range(2001, 2021))

    df["INFL"] = df["CPI"].pct_change(fill_method=None) * 100
    jst_infl = jst["JST_CPI"].pct_change(fill_method=None) * 100
    df["INFL"] = df["INFL"].fillna(jst_infl.reindex(df.index))
    df["ROILP"] = oil.reindex(df.index) / df["CPI"]

    if MANUAL_PATH.exists():
        manual = pd.read_csv(MANUAL_PATH).set_index("year")
        print(f"applying overrides from {MANUAL_PATH.name}: {list(manual.columns)}")
        for col in manual.columns:
            if col not in df:
                df[col] = np.nan
            df[col] = manual[col].combine_first(df[col])

    df.index.name = "year"
    df = df.loc[df.index >= start]
    cols = VARIABLES + [c for c in df.columns if c not in VARIABLES]
    return df[cols]


def coverage(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        s = df[c].dropna()
        rows.append({"variable": c,
                     "first": int(s.index.min()) if len(s) else None,
                     "last": int(s.index.max()) if len(s) else None,
                     "n_years": len(s)})
    return pd.DataFrame(rows).set_index("variable").astype(
        {"first": "Int64", "last": "Int64"})


def load_panel(path: Path = MERGED_PATH) -> pd.DataFrame:
    """All 11 variables; builds the dataset if it is missing."""
    if not path.exists():
        DATA_DIR.mkdir(exist_ok=True)
        build_dataset().to_csv(path)
    df = pd.read_csv(path, index_col="year")
    df.index = df.index.astype(int)
    return df[VARIABLES]


def load_rhp(path: Path = MERGED_PATH, rhp_agg: str = "mean") -> pd.Series:
    """Annual real house price index."""
    if path.exists() and rhp_agg == "mean":
        df = pd.read_csv(path, index_col="year")
    else:
        fig, _ = download_shiller()
        df = parse_fig31(fig, rhp_agg)
    return df["RHP"].dropna()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="re-download raw files")
    ap.add_argument("--rhp-agg", choices=["mean", "first"], default="mean",
                    help="annualise monthly RHP (1953-) by mean or January value")
    args = ap.parse_args(argv)

    df = build_dataset(args.refresh, args.rhp_agg)
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(MERGED_PATH)
    print(f"\nwrote {MERGED_PATH} ({len(df)} years)\n")
    print(coverage(df).to_string())
    complete = df[VARIABLES].dropna()
    print(f"\nAll 11 variables available: {complete.index.min()}-{complete.index.max()}")
    print(f"Note: the last RHP year ({df['RHP'].dropna().index.max()}) may be a "
          "partial-year average.")


if __name__ == "__main__":
    sys.exit(main())
