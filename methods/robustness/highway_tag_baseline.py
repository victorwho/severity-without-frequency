"""score vs the full highway tag (not 3 classes) for the KSI share and KSI per passage,
with LR tests AND exact wild-cluster score bootstrap for the score term; regional crash counts."""
import sys
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats
src = open("severity_decomposition.py", encoding="utf-8").read().split('if __name__ == "__main__":')[0]
exec(compile(src, "sd", "exec"))
P = sys.argv[1]
for label, col in SCORES:
    d = load(P, col)
    d["tag"] = d.hw_road.str.replace("_link", "", regex=False)
    s = d[d.all_crashes > 0].reset_index(drop=True)
    fe = pd.get_dummies(s.city, drop_first=True).astype(float).values
    tg = pd.get_dummies(s.tag, drop_first=True).astype(float).values
    endog = np.column_stack([s.ksi, s.nonksi])
    def fit(cols):
        return sm.GLM(endog, sm.add_constant(np.column_stack(cols)), family=sm.families.Binomial()).fit()
    mt, ms, mb = fit([fe, tg]), fit([s.z.values, fe]), fit([s.z.values, fe, tg])
    print(f"\n== {label}: highway tag levels: {s.tag.nunique()} ({', '.join(sorted(s.tag.unique()))})")
    print(f"  KSI share deviance: tag {mt.deviance:.1f}  score {ms.deviance:.1f}  both {mb.deviance:.1f}")
    print(f"  LR score|tag p={stats.chi2.sf(mt.deviance-mb.deviance,1):.3g}  LR tag|score p={stats.chi2.sf(ms.deviance-mb.deviance, tg.shape[1]):.3g}")
    X = sm.add_constant(np.column_stack([s.z.values, fe, tg]))
    Xr = np.delete(X, 1, axis=1)
    pr = sm.GLM(endog, Xr, family=sm.families.Binomial()).fit().predict(Xr)
    n = s.all_crashes.values.astype(float)
    pb = score_bootstrap(X, s.ksi.values - n * pr, n * pr * (1 - pr), s.city.values)
    fc = sm.GLM(endog, X, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": s.city.values})
    b, se = fc.params[1], fc.bse[1]
    print(f"  KSI share OR per SD | tag: {np.exp(b):.2f} [{np.exp(b-1.96*se):.2f}, {np.exp(b+1.96*se):.2f}] p*={pb:.4f}")
    # KSI per passage with tag
    y = d.ksi.values.astype(float)
    fed = pd.get_dummies(d.city, drop_first=True).astype(float).values
    tgd = pd.get_dummies(d.tag, drop_first=True).astype(float).values
    Xd = sm.add_constant(np.column_stack([d.z.values, np.log(d.passages.values), fed, tgd]))
    Xdr = np.delete(Xd, 1, axis=1)
    mr = sm.NegativeBinomial(y, Xdr, loglike_method="nb2").fit(disp=0, maxiter=3000, method="bfgs")
    mf = sm.NegativeBinomial(y, Xd, loglike_method="nb2").fit(disp=0, maxiter=3000, method="bfgs")
    ms2 = sm.NegativeBinomial(y, sm.add_constant(np.column_stack([d.z.values, np.log(d.passages.values), fed])), loglike_method="nb2").fit(disp=0, maxiter=3000, method="bfgs")
    a = float(mr.params[-1]); mu = np.exp(Xdr @ mr.params[:-1])
    pk = score_bootstrap(Xd, (y - mu) / (1 + a * mu), mu / (1 + a * mu), d.city.values)
    print(f"  KSI/passage AIC: tag {mr.aic:.1f} score {ms2.aic:.1f} both {mf.aic:.1f}; RR per SD | tag {np.exp(mf.params[1]):.2f}, p*={pk:.4f}")
d = load(P, "risk_b46")
g = d.groupby("city").agg(sites=("ksi", "size"), crashes=("all_crashes", "sum"), ksi=("ksi", "sum"))
print("\nregional counts\n", g)
