#!/usr/bin/env python3
"""Robustness analyses for "Severity Without Frequency" (PaperOrchestra refinement, 2026-11-29).

Same panel and specification as repo/methods/rescore_analysis.py: NB2 (alpha by MLE),
region fixed effects, log(passages) as a free covariate, region-clustered SEs.

  1. Outcome decomposition: all crashes = KSI + non-KSI. Non-KSI crashes are the
     frequency outcome that does not contain the severity outcome.
  2. Conditional severity: KSI among crashes, Binomial(n = all_crashes), region FE.
     This is "how badly a crash ends, given one happened"; KSI per passage is not.
  3. Exact wild-cluster score bootstrap (Kline & Santos 2012), with Rademacher
     weights enumerated over all 2^13 sign vectors, for each per-SD contrast.
     This addresses few, unequal clusters (MacKinnon & Webb 2017).

Usage: python severity_decomposition.py <panel_final_b46.csv>
"""
from __future__ import annotations

import itertools
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

SCORES = (("original (refetched)", "risk_old_refetch"), ("b46v1", "risk_b46"))
# identical to repo/methods/rescore_class_control.py CLASS_MAP; unmapped rows dropped there too
CLASS = {
    "motorway": "major", "trunk": "major", "trunk_link": "major",
    "primary": "major", "primary_link": "major",
    "secondary": "mid", "secondary_link": "mid", "tertiary": "mid",
    "tertiary_link": "mid", "busway": "mid",
    "residential": "minor", "unclassified": "minor", "service": "minor",
    "living_street": "minor", "platform": "minor",
}


def load(path: str, col: str) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["klass"] = d.hw_road.map(CLASS)
    d = d[d[col].notna() & (d.passages > 0) & d.klass.notna()].reset_index(drop=True)
    d["nonksi"] = d.all_crashes - d.ksi
    d["z"] = (d[col] - d[col].mean()) / d[col].std()
    return d


def design(d: pd.DataFrame, x: np.ndarray, with_class: bool, exposure: bool) -> np.ndarray:
    parts = [x]
    if exposure:
        parts.append(np.log(d.passages.values))
    parts.append(pd.get_dummies(d.city, drop_first=True).astype(float).values)
    if with_class:
        parts.append(pd.get_dummies(d.klass, drop_first=True).astype(float).values)
    return sm.add_constant(np.column_stack(parts))


def score_bootstrap(X: np.ndarray, resid_w: np.ndarray, info_w: np.ndarray,
                    groups: np.ndarray) -> float:
    """Exact Rademacher wild score bootstrap p for H0: beta_1 = 0.

    X: full design; resid_w: per-obs score weight (score_i = X_i * resid_w_i) at the
    RESTRICTED fit; info_w: per-obs expected-information weight at the restricted fit.
    """
    H = X.T @ (X * info_w[:, None])
    k = 1
    rest = [j for j in range(X.shape[1]) if j != k]
    proj = H[k, rest] @ np.linalg.pinv(H[np.ix_(rest, rest)])
    s_obs = X * resid_w[:, None]
    s_eff = s_obs[:, k] - s_obs[:, rest] @ proj
    labels, inv = np.unique(groups, return_inverse=True)
    sg = np.bincount(inv, weights=s_eff, minlength=len(labels))
    denom = np.sum(sg ** 2)
    t_obs = sg.sum() ** 2 / denom
    W = np.array(list(itertools.product((-1.0, 1.0), repeat=len(labels))))
    t_star = (W @ sg) ** 2 / denom
    return float(np.mean(t_star >= t_obs - 1e-12))


def nb_fit(y, X, groups):
    base = sm.NegativeBinomial(y, X, loglike_method="nb2").fit(disp=0, maxiter=800, method="bfgs")
    m = sm.NegativeBinomial(y, X, loglike_method="nb2").fit(
        disp=0, maxiter=800, start_params=base.params, cov_type="cluster",
        cov_kwds={"groups": groups, "use_correction": True})
    return m


def nb_contrast(d, y, x, with_class):
    """NB2 with the repo's documented fallback: Poisson + region-cluster SEs when NB2
    is degenerate (non-finite or |beta| >= 20). The score bootstrap uses the same family."""
    X = design(d, x, with_class, exposure=True)
    Xr = np.delete(X, 1, axis=1)
    g = d.city.values
    fam = "NB2"
    try:
        m = nb_fit(y, X, g)
        b, se = m.params[1], m.bse[1]
        if not (np.isfinite(b) and np.isfinite(se) and abs(b) < 20):
            raise ValueError("degenerate NB2 fit")
        mr = sm.NegativeBinomial(y, Xr, loglike_method="nb2").fit(disp=0, maxiter=800, method="bfgs")
        alpha = float(mr.params[-1])
        mu = np.exp(Xr @ mr.params[:-1])
        if not (np.all(np.isfinite(mu)) and np.isfinite(alpha) and alpha > 0):
            raise ValueError("degenerate restricted NB2 fit")
        rw, iw = (y - mu) / (1 + alpha * mu), mu / (1 + alpha * mu)
    except Exception:
        fam = "Poisson"
        m = sm.GLM(y, X, family=sm.families.Poisson()).fit(
            cov_type="cluster", cov_kwds={"groups": g})
        b, se = m.params[1], m.bse[1]
        mu = sm.GLM(y, Xr, family=sm.families.Poisson()).fit().predict(Xr)
        rw, iw = y - mu, mu
    p_boot = score_bootstrap(X, rw, iw, g)
    p = 2 * stats.norm.sf(abs(b / se))
    return np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), p, p_boot, fam


def binom_contrast(d, x, with_class):
    s = d[d.all_crashes > 0].reset_index(drop=True)
    xs = x[d.all_crashes.values > 0]
    X = design(s, xs, with_class, exposure=False)
    endog = np.column_stack([s.ksi.values, s.nonksi.values])
    g = s.city.values
    m = sm.GLM(endog, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": g, "use_correction": True})
    b, se = m.params[1], m.bse[1]
    Xr = np.delete(X, 1, axis=1)
    mr = sm.GLM(endog, Xr, family=sm.families.Binomial()).fit()
    n = s.all_crashes.values.astype(float)
    pr = mr.predict(Xr)
    p_boot = score_bootstrap(X, s.ksi.values - n * pr, n * pr * (1 - pr), g)
    p = 2 * stats.norm.sf(abs(b / se))
    return np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), p, p_boot, len(s)


def fmt(r):
    return f"{r[0]:5.2f} [{r[1]:4.2f}, {r[2]:4.2f}]  p={r[3]:.4f}  wild-boot p={r[4]:.4f}"


def main(path: str) -> None:
    for label, col in SCORES:
        d = load(path, col)
        print(f"\n=== {label}: n={len(d)}, crashes={int(d.all_crashes.sum())}, "
              f"KSI={int(d.ksi.sum())}, non-KSI={int(d.nonksi.sum())} ===")
        for wc in (False, True):
            tag = "+class" if wc else "marginal"
            for oc in ("all_crashes", "ksi", "nonksi"):
                r = nb_contrast(d, d[oc].values.astype(float), d.z.values, wc)
                print(f"  {r[5]:<7} {oc:<11} per-SD {tag:<8} RR {fmt(r)}")
            r = binom_contrast(d, d.z.values, wc)
            print(f"  BINOM   KSI|crash   per-SD {tag:<8} OR {fmt(r)}  (sites with >=1 crash: {r[5]})")
        # top-decile contrast, like the paper's >=80-equivalent cut, conditional severity
        q = d[col].quantile(0.888)
        x = (d[col] >= q).astype(float).values
        for wc in (False, True):
            r = binom_contrast(d, x, wc)
            print(f"  BINOM   KSI|crash   top 11.2% (>= {q:.1f}) {'+class' if wc else 'marginal'} OR {fmt(r)}")
            r = nb_contrast(d, d.nonksi.values.astype(float), x, wc)
            print(f"  {r[5]:<7} nonksi      top 11.2% (>= {q:.1f}) {'+class' if wc else 'marginal'} RR {fmt(r)}")


if __name__ == "__main__":
    main(sys.argv[1])


# ---------------------------------------------------------------- extensions (iter1)
MATCHED = {"risk_old_refetch": [(65, 65.0), (80, 80.0), (100, 100.0)],
           "risk_b46": [(65, 79.5), (80, 104.6), (100, 129.5)]}
COUNTRY = {"baden-wuerttemberg": "DE", "berlin": "DE", "berlin-bzm": "DE",
           "basel": "CH", "zurich": "CH", "belgium": "BE", "belgium-new": "BE",
           "bordeaux": "FR", "nantes": "FR", "paris": "FR", "telraam-fr": "FR",
           "toulouse": "FR", "madrid": "ES"}


def extensions(path: str) -> None:
    print("\n\n######## EXTENSIONS ########")
    for label, col in SCORES:
        d = load(path, col)
        print(f"\n=== {label}: conditional severity (Binomial KSI | crash) at the paper's matched cuts ===")
        for cut, cval in MATCHED[col]:
            x = (d[col] >= cval).astype(float).values
            for wc in (False, True):
                r = binom_contrast(d, x, wc)
                print(f"  >={cut:>3}-equiv (@{cval:6.1f}) {'+class' if wc else 'marginal':<8} OR {fmt(r)}")
        # country-level clustering (5 clusters; exact 2^5 enumeration, min attainable p = 1/16)
        dc = d.copy()
        dc["city_orig"] = dc.city
        print(f"=== {label}: per-SD, wild score bootstrap clustered by COUNTRY (5 clusters) ===")
        for wc in (False, True):
            X = design(d, d.z.values, wc, exposure=True)
            Xr = np.delete(X, 1, axis=1)
            gc = d.city.map(COUNTRY).values
            y = d.ksi.values.astype(float)
            mr = sm.NegativeBinomial(y, Xr, loglike_method="nb2").fit(disp=0, maxiter=800, method="bfgs")
            a = float(mr.params[-1]); mu = np.exp(Xr @ mr.params[:-1])
            pk = score_bootstrap(X, (y - mu) / (1 + a * mu), mu / (1 + a * mu), gc)
            s = d[d.all_crashes > 0].reset_index(drop=True)
            Xb = design(s, s.z.values, wc, exposure=False)
            endog = np.column_stack([s.ksi.values, s.nonksi.values])
            pr = sm.GLM(endog, np.delete(Xb, 1, axis=1), family=sm.families.Binomial()).fit().predict(np.delete(Xb, 1, axis=1))
            n = s.all_crashes.values.astype(float)
            pb = score_bootstrap(Xb, s.ksi.values - n * pr, n * pr * (1 - pr), s.city.map(COUNTRY).values)
            print(f"  {'+class' if wc else 'marginal':<8} KSI per passage p={pk:.4f}   KSI|crash p={pb:.4f}")
        # exposure elasticity and fixed-offset variant, KSI per-SD marginal
        y = d.ksi.values.astype(float)
        X = design(d, d.z.values, False, exposure=True)
        m = nb_fit(y, X, d.city.values)
        print(f"=== {label}: exposure elasticity (coef on log passages) KSI {m.params[2]:.3f} "
              f"[{m.params[2]-1.96*m.bse[2]:.3f}, {m.params[2]+1.96*m.bse[2]:.3f}]")
        ya = d.all_crashes.values.astype(float)
        mp = sm.GLM(ya, X, family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": d.city.values})
        print(f"    all crashes (Poisson) elasticity {mp.params[2]:.3f} [{mp.params[2]-1.96*mp.bse[2]:.3f}, {mp.params[2]+1.96*mp.bse[2]:.3f}]")
        Xo = np.delete(X, 2, axis=1)
        off = np.log(d.passages.values)
        # GLM-NB with alpha fixed at the free-elasticity MLE (the discrete NB2 Hessian is
        # singular with an offset on this panel); region-cluster SEs as elsewhere
        mo = sm.GLM(y, Xo, family=sm.families.NegativeBinomial(alpha=float(m.params[-1])), offset=off).fit(
            cov_type="cluster", cov_kwds={"groups": d.city.values})
        b, se = mo.params[1], mo.bse[1]
        print(f"    KSI per-SD with FIXED offset: RR {np.exp(b):.2f} [{np.exp(b-1.96*se):.2f}, {np.exp(b+1.96*se):.2f}] "
              f"p={2*stats.norm.sf(abs(b/se)):.4f}")


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "--ext":
    extensions(sys.argv[1])
