from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import data_pipeline
import final_project as fp

ROOT = Path(__file__).resolve().parent
TARGET = "RHP"

PAPER_TABLE1 = pd.DataFrame(
    {"in_MAPE": [4.732, 6.588, 1.985, 2.337], "in_DS": [56.701, 52.577, 84.615, 78.495],
     "out_MAPE": [5.352, 5.387, 2.151, 5.990], "out_DS": [70.833, 70.833, 87.500, 87.500]},
    index=["RW", "RW_drift", "EEMD-AR-SVR", "EEMD-EN-SVR"])


# ==========================================================================
# step 1: EEMD of every series
# ==========================================================================
def decompose_panel(panel: pd.DataFrame, widths: dict, trials: int, seed: int) -> dict:
    return {v: fp.eemd(panel[v].to_numpy(), widths[v], trials, seed) for v in panel}


def split_panel(panel: pd.DataFrame, decomp: dict, istar: int):
    smooth, fluct = {}, {}
    for v in panel:
        imfs, res = decomp[v]
        smooth[v], fluct[v] = fp.split_components(panel[v].to_numpy(), imfs, res, istar)
    return (pd.DataFrame(smooth, index=panel.index),
            pd.DataFrame(fluct, index=panel.index))


# ==========================================================================
# step 2: lagged inputs + Elastic Net selection
# ==========================================================================
def lagged(comp: pd.DataFrame, L: int) -> pd.DataFrame:
    """Row T holds comp[v] at T-1 .. T-L for every variable v."""
    X = pd.concat([comp.shift(k).add_suffix(f"_L{k}") for k in range(1, L + 1)], axis=1)
    return X.iloc[L:]


def en_select(X: pd.DataFrame, y: pd.Series, cv) -> tuple[list[str], dict]:
    en = make_pipeline(StandardScaler(),
                       ElasticNetCV(l1_ratio=0.5, cv=cv, alphas=100, max_iter=100_000))
    en.fit(X, y)
    coef = pd.Series(en[-1].coef_, index=X.columns)
    keep = list(coef[coef != 0].index) or [f"{TARGET}_L1"]
    return keep, {"alpha": float(en[-1].alpha_), "coef": coef[keep].round(4).to_dict()}


# ==========================================================================
# step 3: SVR on the selected inputs
# ==========================================================================
def fit_part(comp: pd.DataFrame, L: int, train_end: int, cv, grid) -> dict:
    X = lagged(comp, L)
    y = comp[TARGET].loc[X.index]
    tr = X.index <= train_end
    features, en_info = en_select(X[tr], y[tr], cv)
    gs = GridSearchCV(fp.make_svr(), grid, cv=cv, scoring="neg_mean_squared_error")
    gs.fit(X.loc[tr, features].to_numpy(), y[tr].to_numpy())
    oof = fp.oof_predict(gs.best_estimator_, X.loc[tr, features].to_numpy(),
                         y[tr].to_numpy(), cv)
    return {"L": L, "features": features, "en": en_info, "model": gs.best_estimator_,
            "params": gs.best_params_, "oof": pd.Series(oof, index=X.index[tr])}


def predict_part(part: dict, comp: pd.DataFrame) -> pd.Series:
    """One-step forecasts for every year whose L lags exist in `comp`, plus
    the year after the last one (using lags that end at the last year)."""
    nxt = comp.index[-1] + 1
    ext = pd.concat([comp, pd.DataFrame(np.nan, index=[nxt], columns=comp.columns)])
    X = lagged(ext, part["L"])[part["features"]]
    return pd.Series(part["model"].predict(X.to_numpy()), index=X.index)


# ==========================================================================
# model selection: i*, L_smooth, L_fluct by minimum out-of-fold MAPE
# ==========================================================================
def select(panel, decomp, train_end, args, cv, grid) -> dict:
    lags = args.lags
    eval_years = [t for t in panel.index if t <= train_end and t >= panel.index[0] + max(lags)]
    actual = panel[TARGET].loc[eval_years]
    n_imf = len(decomp[TARGET][0])
    istars = [args.istar] if args.istar else list(range(2, n_imf + 2))
    best = None
    for istar in istars:
        smooth, fluct = split_panel(panel, decomp, istar)
        fits = {"smooth": [fit_part(smooth, L, train_end, cv, grid) for L in lags],
                "fluct": [fit_part(fluct, L, train_end, cv, grid) for L in lags]}
        for fs in fits["smooth"]:
            for ff in fits["fluct"]:
                pred = (fs["oof"] + ff["oof"]).reindex(eval_years)
                ok = pred.notna()
                score = float(100 * np.mean(np.abs(pred[ok] - actual[ok]) / actual[ok]))
                if best is None or score < best["cv_mape"]:
                    best = {"cv_mape": score, "istar": istar, "smooth": fs, "fluct": ff}
        print(f"  i*={istar}: best CV MAPE so far {best['cv_mape']:.3f}%")
    return best


# ==========================================================================
# forecasts
# ==========================================================================
def forecast_full(panel, decomp, best) -> pd.Series:
    smooth, fluct = split_panel(panel, decomp, best["istar"])
    fc = predict_part(best["smooth"], smooth) + predict_part(best["fluct"], fluct)
    return fc.dropna().loc[:panel.index[-1]]


def ar_svr(y, train_end, args, cv, grid) -> pd.Series:
    """EEMD-AR-SVR benchmark, one step ahead."""
    ar_args = argparse.Namespace(trials=args.trials, seed=args.seed, max_lag=8, istar=None)
    w, _ = fp.select_noise_width(y.to_numpy(), args.noise_grid, args.trials, args.seed)
    best, (imfs, res) = fp.select_model(y, train_end, w, ar_args, cv, grid)
    return fp.forecast_full(y, best, imfs, res, 1)[1]


# ==========================================================================
# plots
# ==========================================================================
def plot_forecasts(y, lines, years, title, path):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(years, y.loc[years], color=fp.INK, lw=2, marker="o", ms=3, label="Actual")
    for color, (name, fc) in zip(fp.SERIES, lines.items()):
        yr = [t for t in years if t in fc.index]
        ax.plot(yr, fc.loc[yr], color=color, lw=1.6, label=name)
    fp._style(ax, title)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_selection(best, path):
    variables = data_pipeline.VARIABLES
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, part, label in zip(axes, ("smooth", "fluct"), ("Smoothed part", "Fluctuating part")):
        feats = best[part]["features"]
        counts = [sum(f.rsplit("_L", 1)[0] == v for f in feats) for v in variables]
        ax.barh(variables, counts, color=fp.SERIES[0], height=0.6)
        for i, c in enumerate(counts):
            if c:
                ax.text(c + 0.05, i, str(c), va="center", fontsize=8, color=fp.INK)
        fp._style(ax, f"{label}: {len(feats)} inputs (lags 1-{best[part]['L']})", ylabel="")
        ax.set_xlabel("selected lags", fontsize=9, color=fp.MUTED)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color="#e6e5e0", linewidth=0.8)
        ax.invert_yaxis()
    fig.suptitle("Inputs kept by the Elastic Net", x=0.02, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ==========================================================================
# main
# ==========================================================================
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=int, default=1890)
    ap.add_argument("--train-end", type=int, default=1988)
    ap.add_argument("--end", type=int, default=2012)
    ap.add_argument("--cv", choices=["kfold", "timeseries"], default="kfold")
    ap.add_argument("--lags", type=int, nargs="+", default=[1, 2, 4, 6],
                    help="candidate lag depths L for the Elastic Net inputs")
    ap.add_argument("--istar", type=int, help="fix the IMF split index i*")
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--noise-grid", type=float, nargs="+",
                    default=[0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4])
    ap.add_argument("--kernels", nargs="+", default=["linear", "rbf", "poly", "sigmoid"])
    ap.add_argument("--no-ar", action="store_true", help="skip the EEMD-AR-SVR benchmark")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    t0 = time.time()

    panel = data_pipeline.load_panel().loc[args.start:args.end]
    if panel.isna().any().any():
        missing = panel.columns[panel.isna().any()].tolist()
        raise SystemExit(f"missing values in {missing} for {args.start}-{args.end}; "
                         "run data_pipeline.py or shorten --end")
    y = panel[TARGET]
    train_years = [t for t in panel.index if t <= args.train_end]
    test_years = [t for t in panel.index if t > args.train_end]
    print(f"Panel {panel.index[0]}-{panel.index[-1]}: train {train_years[0]}-{train_years[-1]} "
          f"({len(train_years)}), test {test_years[0]}-{test_years[-1]} ({len(test_years)})")

    out_dir = ROOT / "results" / f"en_full_{args.start}-{args.train_end}-{args.end}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cv, grid = fp.make_cv(args.cv), fp.param_grid(args.kernels)

    # step 1: EEMD noise level per series, then EEMD of the full sample
    widths = {v: fp.select_noise_width(panel[v].to_numpy(), args.noise_grid,
                                       args.trials, args.seed)[0] for v in panel}
    print("EEMD noise widths:", widths)
    decomp = decompose_panel(panel, widths, args.trials, args.seed)

    # steps 2-3 + selection
    print("Selecting i*, lag depths, Elastic Net inputs and SVR hyper-parameters ...")
    best = select(panel, decomp, args.train_end, args, cv, grid)
    en = forecast_full(panel, decomp, best)

    models = {
        "RW": fp.random_walk(y, 1)[1],
        "RW_drift": fp.random_walk(y, 1, float(np.diff(y.loc[:args.train_end]).mean()))[1],
    }
    if not args.no_ar:
        print("EEMD-AR-SVR benchmark ...")
        models["EEMD-AR-SVR"] = ar_svr(y, args.train_end, args, cv, grid)
    models["EEMD-EN-SVR"] = en

    table = {}
    for name, fc in models.items():
        i, o = fp.evaluate(y, fc, train_years), fp.evaluate(y, fc, test_years)
        table[name] = {"in_MAPE": i["MAPE"], "in_DS": i["DS"],
                       "out_MAPE": o["MAPE"], "out_DS": o["DS"], "n_out": o["n"]}
    table = pd.DataFrame(table).T
    table.to_csv(out_dir / "table_one_step.csv")

    fc_df = pd.DataFrame({"actual": y, **models})
    fc_df.index.name = "year"
    fc_df.to_csv(out_dir / "forecasts.csv")

    kern = lambda p: p["regressor__svr__kernel"]
    summary = {"args": vars(args), "noise_widths": widths, "istar": best["istar"],
               "n_imf": len(decomp[TARGET][0]), "cv_mape": best["cv_mape"]}
    for part in ("smooth", "fluct"):
        b = best[part]
        summary[part] = {"L": b["L"], "n_inputs": len(b["features"]),
                         "inputs": b["features"], "en_alpha": b["en"]["alpha"],
                         "en_coef": b["en"]["coef"], "svr_params": b["params"]}
    (out_dir / "selection.json").write_text(json.dumps(summary, indent=2, default=str))

    plot_forecasts(y, {k: v for k, v in models.items() if k != "RW_drift"}, test_years,
                   f"One-year-ahead forecasts, {test_years[0]}-{test_years[-1]}",
                   out_dir / "fig_forecasts.png")
    plot_selection(best, out_dir / "fig_en_selection.png")

    pd.set_option("display.float_format", "{:.3f}".format)
    for part in ("smooth", "fluct"):
        s = summary[part]
        print(f"\n{part}: L={s['L']}, {s['n_inputs']} inputs kept, SVR kernel "
              f"{kern(s['svr_params'])}: {', '.join(s['inputs'][:12])}"
              f"{' ...' if s['n_inputs'] > 12 else ''}")
    print(f"i* = {best['istar']} (of {summary['n_imf']} IMFs)")
    print("\nOne step ahead")
    print(table.to_string())
    if (args.start, args.train_end, args.end) == (1890, 1988, 2012):
        print("\nPaper Table 1 (for comparison)")
        print(PAPER_TABLE1.to_string())
    print(f"\nSaved to {out_dir}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
