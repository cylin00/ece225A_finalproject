"""Replication of the Random Walk and EEMD-AR-SVR model
"""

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
from PyEMD import EMD
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, KFold, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

import data_pipeline

ROOT = Path(__file__).resolve().parent

PAPER_TABLE1 = pd.DataFrame(
    {"in_MAPE": [4.732, 6.588, 1.985], "in_DS": [56.701, 52.577, 84.615],
     "out_MAPE": [5.352, 5.387, 2.151], "out_DS": [70.833, 70.833, 87.500]},
    index=["RW", "RW_drift", "EEMD-AR-SVR"])
PAPER_TABLE2_OUT = pd.DataFrame(
    {"RW_MAPE": [5.351, 10.462, 14.903, 18.672, 20.735, 20.760, 19.874, 18.133, 16.364, 14.713],
     "RW_DS": [70.833, 58.333, 54.167, 41.667, 37.500, 33.333, 25.000, 29.167, 33.333, 37.500],
     "SVR_MAPE": [2.016, 4.164, 9.895, 15.344, 16.528, 20.566, 21.630, 21.085, 20.300, 18.049],
     "SVR_DS": [87.500, 83.333, 62.500, 45.833, 41.667, 37.500, 29.167, 37.500, 41.667, 29.167]},
    index=pd.Index(range(1, 11), name="h"))

# chart colors (reference categorical palette, light mode)
INK, MUTED = "#0b0b0b", "#8a8984"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


# ==========================================================================
# metrics
# ==========================================================================
def mape(actual: pd.Series, fc: pd.Series, years) -> float:
    a, f = actual.loc[years], fc.loc[years]
    return float(100 * np.mean(np.abs((f - a) / a)))


def ds(actual: pd.Series, fc: pd.Series, years) -> float:
    """Paper eq. 13: d_i = 1 if (y_i - y_{i-1}) * (yhat_i - yhat_{i-1}) > 0."""
    years = [t for t in years if t - 1 in fc.index and t - 1 in actual.index]
    hits = [(actual[t] - actual[t - 1]) * (fc[t] - fc[t - 1]) > 0 for t in years]
    return float(100 * np.mean(hits))


def evaluate(actual, fc, years) -> dict:
    years = [t for t in years if t in fc.index and not np.isnan(fc[t])]
    return {"MAPE": mape(actual, fc, years), "DS": ds(actual, fc, years), "n": len(years)}


# ==========================================================================
# EEMD
# ==========================================================================
def eemd(y: np.ndarray, noise_width: float, trials: int, seed: int,
         n_imf: int | None = None):
   
    y = np.asarray(y, dtype=float)
    n_imf = n_imf or int(np.log2(len(y))) - 1
    rng = np.random.default_rng(seed)
    scale = noise_width * (y.max() - y.min())
    imf_sum = np.zeros((n_imf, len(y)))
    res_sum = np.zeros(len(y))
    for _ in range(trials):
        emd = EMD()
        emd.emd(y + rng.normal(0, scale, len(y)), max_imf=n_imf)
        imfs, res = emd.get_imfs_and_residue()
        k = min(len(imfs), n_imf)
        imf_sum[:k] += imfs[:k]
        res_sum += res + imfs[k:].sum(axis=0)
    imfs, residue = imf_sum / trials, res_sum / trials
    imfs[0] += y - imfs.sum(axis=0) - residue
    return imfs, residue


def select_noise_width(y, grid, trials, seed) -> tuple[float, dict]:
    
    yc = y - y.mean()
    scores = {}
    for w in grid:
        imfs, _ = eemd(y, w, trials, seed)
        imfs = [imf - imf.mean() for imf in imfs if imf.std() > 0]
        corr = [abs(np.corrcoef(imf, yc)[0, 1]) for imf in imfs]
        main = imfs[int(np.argmax(corr))]
        scores[w] = float(np.linalg.norm(yc - main) / np.linalg.norm(yc))
    return max(scores, key=scores.get), scores


def split_components(y, imfs, residue, istar: int):
    """Paper eq. 4: smoothed = sum_{i >= i*} IMF_i + residue (i* is 1-based)."""
    istar = min(istar, len(imfs) + 1)
    smooth = imfs[istar - 1:].sum(axis=0) + residue
    return smooth, np.asarray(y, dtype=float) - smooth


# ==========================================================================
# SVR on lags
# ==========================================================================
def lag_matrix(c: np.ndarray, p: int):
    """Rows X_t = [c_t, c_{t-1}, ..., c_{t-p+1}] -> target c_{t+1}.
    Returns X, target, and the position of each target in c."""
    pos = np.arange(p, len(c))
    X = np.column_stack([c[pos - 1 - k] for k in range(p)])
    return X, c[pos], pos


def make_svr():
    return TransformedTargetRegressor(
        regressor=Pipeline([("scale", StandardScaler()),
                            ("svr", SVR(max_iter=200_000))]),
        transformer=StandardScaler())


def param_grid(kernels):
    C, eps = [0.1, 1, 10, 100], [0.01, 0.05, 0.1]
    k = "regressor__svr__"
    grids = {
        "linear": {k + "kernel": ["linear"], k + "C": C, k + "epsilon": eps},
        "rbf": {k + "kernel": ["rbf"], k + "C": C, k + "epsilon": eps,
                k + "gamma": [0.01, 0.1, 1]},
        "poly": {k + "kernel": ["poly"], k + "C": C, k + "epsilon": eps,
                 k + "degree": [2, 3], k + "coef0": [1], k + "gamma": ["scale"]},
        "sigmoid": {k + "kernel": ["sigmoid"], k + "C": C, k + "epsilon": eps,
                    k + "gamma": [0.01, 0.1], k + "coef0": [0]},
    }
    return [grids[name] for name in kernels]


def make_cv(kind: str, n_splits: int = 4):
    return KFold(n_splits) if kind == "kfold" else TimeSeriesSplit(n_splits)


def oof_predict(model, X, y, cv) -> np.ndarray:
    """Out-of-fold predictions (NaN where a row is never in a test fold)."""
    out = np.full(len(y), np.nan)
    for tr, te in cv.split(X):
        out[te] = clone(model).fit(X[tr], y[tr]).predict(X[te])
    return out


def tune_component(c, years, p, train_end, cv, grid):
    X, target, pos = lag_matrix(c, p)
    tr = years[pos] <= train_end
    gs = GridSearchCV(make_svr(), grid, cv=cv, scoring="neg_mean_squared_error")
    gs.fit(X[tr], target[tr])
    oof = oof_predict(gs.best_estimator_, X[tr], target[tr], cv)
    return {"model": gs.best_estimator_, "params": gs.best_params_, "p": p,
            "oof": pd.Series(oof, index=years[pos][tr])}


def iterate_forecast(histories, models, h: int) -> float:
    """h-step iterated forecast of the sum of components."""
    total = 0.0
    for hist, m in zip(histories, models):
        hist = list(hist)
        for _ in range(h):
            x = np.asarray(hist[-m["p"]:][::-1]).reshape(1, -1)
            hist.append(float(m["model"].predict(x)[0]))
        total += hist[-1]
    return total


# ==========================================================================
# model selection (paper: lags by minimum in-sample MAPE)
# ==========================================================================
def select_model(y: pd.Series, train_end, noise_width, args, cv, grid):
    """EEMD of the full series, then i*, lags and SVRs chosen on the training years."""
    years = y.index.to_numpy()
    imfs, residue = eemd(y.to_numpy(), noise_width, args.trials, args.seed)
    n_imf = len(imfs)
    istars = [args.istar] if args.istar else list(range(2, n_imf + 2))
    eval_years = [t for t in years if t <= train_end and t >= years[0] + args.max_lag]
    actual = y.loc[eval_years]

    best = None
    for istar in istars:
        smooth, fluct = split_components(y.to_numpy(), imfs, residue, istar)
        fits = {name: [tune_component(c, years, p, train_end, cv, grid)
                       for p in range(1, args.max_lag + 1)]
                for name, c in (("smooth", smooth), ("fluct", fluct))}
        for fs in fits["smooth"]:
            for ff in fits["fluct"]:
                pred = (fs["oof"] + ff["oof"]).reindex(eval_years)
                ok = pred.notna()
                score = float(100 * np.mean(np.abs(pred[ok] - actual[ok]) / actual[ok]))
                if best is None or score < best["cv_mape"]:
                    best = {"cv_mape": score, "istar": istar,
                            "smooth": fs, "fluct": ff}
        print(f"  i*={istar}: best CV MAPE so far {best['cv_mape']:.3f}%")
    best["n_imf"] = n_imf
    return best, (imfs, residue)


# ==========================================================================
# forecasting
# ==========================================================================
def forecast_full(y: pd.Series, best, imfs, residue, H: int) -> dict[int, pd.Series]:
    """Fixed components (from the full-sample EEMD), fixed models."""
    smooth, fluct = split_components(y.to_numpy(), imfs, residue, best["istar"])
    models = [best["smooth"], best["fluct"]]
    pmax = max(m["p"] for m in models)
    years = y.index.to_numpy()
    out = {}
    for h in range(1, H + 1):
        fc = {}
        for o in range(pmax - 1, len(y) - h):
            fc[years[o + h]] = iterate_forecast([smooth[:o + 1], fluct[:o + 1]], models, h)
        out[h] = pd.Series(fc)
    return out


def random_walk(y: pd.Series, H: int, drift: float = 0.0) -> dict[int, pd.Series]:
    return {h: pd.Series(y.to_numpy()[:-h] + h * drift, index=y.index[h:])
            for h in range(1, H + 1)}


# ==========================================================================
# plots
# ==========================================================================
def _style(ax, title, ylabel="Real home price index (1890 = 100)"):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9c8c2")
    ax.tick_params(colors=MUTED, labelsize=8)


def plot_decomposition(y, imfs, residue, path):
    rows = len(imfs) + 2
    fig, axes = plt.subplots(rows, 1, figsize=(8, 1.3 * rows), sharex=True)
    for ax, series, label in zip(axes, [y.to_numpy(), *imfs, residue],
                                 ["RHP"] + [f"IMF {i+1}" for i in range(len(imfs))] + ["Residue"]):
        ax.plot(y.index, series, color=SERIES[0] if label != "RHP" else INK, lw=1.5)
        _style(ax, "", ylabel=label)
    axes[0].set_title("EEMD of the real house price index", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_forecasts(y, lines: dict, years, title, path):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(years, y.loc[years], color=INK, lw=2, marker="o", ms=3, label="Actual")
    for color, (name, fc) in zip(SERIES, lines.items()):
        yr = [t for t in years if t in fc.index]
        ax.plot(yr, fc.loc[yr], color=color, lw=1.6, label=name)
    _style(ax, title)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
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
    ap.add_argument("--cv", choices=["kfold", "timeseries"], default="kfold",
                    help="kfold = paper's 4-fold CV; timeseries = forward-chaining")
    ap.add_argument("--max-lag", type=int, default=8)
    ap.add_argument("--horizons", type=int, default=10)
    ap.add_argument("--trials", type=int, default=100, help="EEMD ensemble size")
    ap.add_argument("--noise-grid", type=float, nargs="+",
                    default=[0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4],
                    help="EEMD noise std as a fraction of the series range")
    ap.add_argument("--noise-width", type=float, help="skip Guo & Tse search")
    ap.add_argument("--istar", type=int, help="fix the IMF split index i*")
    ap.add_argument("--kernels", nargs="+", default=["linear", "rbf", "poly", "sigmoid"])
    ap.add_argument("--rhp-agg", choices=["mean", "first"], default="mean")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    t0 = time.time()

    y = data_pipeline.load_rhp(rhp_agg=args.rhp_agg)
    y = y.loc[args.start:args.end].astype(float)
    y.index = y.index.astype(int)
    train_years = [t for t in y.index if t <= args.train_end]
    test_years = [t for t in y.index if t > args.train_end]
    print(f"RHP {y.index[0]}-{y.index[-1]}: train {train_years[0]}-{train_years[-1]} "
          f"({len(train_years)}), test {test_years[0]}-{test_years[-1]} ({len(test_years)})")

    out_dir = ROOT / "results" / f"full_{args.start}-{args.train_end}-{args.end}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cv, grid = make_cv(args.cv), param_grid(args.kernels)

    # --- EEMD noise level
    if args.noise_width:
        noise_width, noise_scores = args.noise_width, {}
    else:
        noise_width, noise_scores = select_noise_width(
            y.to_numpy(), args.noise_grid, args.trials, args.seed)
    print(f"EEMD noise width = {noise_width} (Guo & Tse scores: "
          f"{ {k: round(v, 3) for k, v in noise_scores.items()} })")

    # --- model selection
    print("Selecting i*, lags and SVR hyper-parameters ...")
    best, (imfs, residue) = select_model(y, args.train_end, noise_width, args, cv, grid)
    plot_decomposition(y, imfs, residue, out_dir / "fig_decomposition.png")

    # --- forecasts for every horizon
    H = args.horizons
    svr = forecast_full(y, best, imfs, residue, H)
    drift = float(np.diff(y.loc[:args.train_end].to_numpy()).mean())
    rw, rwd = random_walk(y, H), random_walk(y, H, drift)

    # --- Table 1 (one step ahead)
    t1 = {}
    for name, fc in (("RW", rw[1]), ("RW_drift", rwd[1]), ("EEMD-AR-SVR", svr[1])):
        i, o = evaluate(y, fc, train_years), evaluate(y, fc, test_years)
        t1[name] = {"in_MAPE": i["MAPE"], "in_DS": i["DS"],
                    "out_MAPE": o["MAPE"], "out_DS": o["DS"], "n_out": o["n"]}
    t1 = pd.DataFrame(t1).T
    t1.to_csv(out_dir / "table1_one_step.csv")

    # --- Table 2 (multi-step)
    t2 = {}
    for h in range(1, H + 1):
        r_in, r_out = evaluate(y, rw[h], train_years), evaluate(y, rw[h], test_years)
        s_in, s_out = evaluate(y, svr[h], train_years), evaluate(y, svr[h], test_years)
        t2[h] = {"RW_in_MAPE": r_in["MAPE"], "RW_in_DS": r_in["DS"],
                 "SVR_in_MAPE": s_in["MAPE"], "SVR_in_DS": s_in["DS"],
                 "RW_MAPE": r_out["MAPE"], "RW_DS": r_out["DS"],
                 "SVR_MAPE": s_out["MAPE"], "SVR_DS": s_out["DS"]}
    t2 = pd.DataFrame(t2).T.rename_axis("h")
    t2.to_csv(out_dir / "table2_multi_step.csv")

    # --- forecasts and selection details
    fc_df = pd.DataFrame({"actual": y,
                          **{f"RW_h{h}": rw[h] for h in range(1, H + 1)},
                          **{f"SVR_h{h}": svr[h] for h in range(1, H + 1)}})
    fc_df.index.name = "year"
    fc_df.to_csv(out_dir / "forecasts.csv")
    summary = {
        "args": vars(args), "noise_width": noise_width, "noise_scores": noise_scores,
        "n_imf": best["n_imf"], "istar": best["istar"], "cv_mape": best["cv_mape"],
        "smooth": {"lags": best["smooth"]["p"], "params": best["smooth"]["params"]},
        "fluct": {"lags": best["fluct"]["p"], "params": best["fluct"]["params"]},
        "rw_drift": drift,
    }
    (out_dir / "selection.json").write_text(json.dumps(summary, indent=2, default=str))

    # --- figures
    plot_forecasts(y, {"EEMD-AR-SVR": svr[1], "RW": rw[1], "RW with drift": rwd[1]},
                   test_years, "One-year-ahead out-of-sample forecasts",
                   out_dir / "fig_oos_one_step.png")
    plot_forecasts(y, {f"{h} year{'s' if h > 1 else ''} ahead": svr[h] for h in range(1, min(H, 4) + 1)},
                   test_years, "EEMD-AR-SVR multi-step forecasts",
                   out_dir / "fig_oos_multi_step.png")

    # --- report
    pd.set_option("display.float_format", "{:.3f}".format)
    sm, fl = summary["smooth"], summary["fluct"]
    kern = lambda p: p["regressor__svr__kernel"]
    print(f"\nSelected: {best['n_imf']} IMFs, i*={best['istar']}, "
          f"smooth lags={sm['lags']} ({kern(sm['params'])}), "
          f"fluct lags={fl['lags']} ({kern(fl['params'])}); paper: 6 and 2 lags, linear")
    print("\nTable 1 - one step ahead")
    print(t1.to_string())
    if (args.start, args.train_end, args.end) == (1890, 1988, 2012):
        print("\nPaper Table 1 (for comparison)")
        print(PAPER_TABLE1.to_string())
    print("\nTable 2 - out-of-sample, multi-step")
    print(t2[["RW_MAPE", "RW_DS", "SVR_MAPE", "SVR_DS"]].to_string())
    if (args.start, args.train_end, args.end) == (1890, 1988, 2012):
        print("\nPaper Table 2, out-of-sample (for comparison)")
        print(PAPER_TABLE2_OUT.to_string())
    print(f"\nSaved to {out_dir}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
