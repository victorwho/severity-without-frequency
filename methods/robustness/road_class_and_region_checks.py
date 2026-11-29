"""KSI share by location; per-region and leave-one-region-out KSI share;
score vs road class alone (AIC / LR); KSI share with crash-count and exposure terms.
Usage: python iter2_checks.py <validation/out dir>"""
import sys
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats
src = open("severity_decomposition.py", encoding="utf-8").read().split('if __name__ == "__main__":')[0]
exec(compile(src, "sd", "exec"))
out = sys.argv[1]
P = f"{out}/panel_final_b46.csv"

def binfit(s, cols, groups=True):
    X = sm.add_constant(np.column_stack(cols)) if cols else np.ones((len(s), 1))
    endog = np.column_stack([s.ksi_, s.non_])
    kw = dict(cov_type="cluster", cov_kwds={"groups": s.city.values}) if groups else {}
    return sm.GLM(endog, X, family=sm.families.Binomial()).fit(**kw)

for label, col in SCORES:
    d = load(P, col)
    s = d[d.all_crashes > 0].reset_index(drop=True)
    s["ksi_"], s["non_"] = s.ksi, s.nonksi
    fe = pd.get_dummies(s.city, drop_first=True).astype(float).values
    cl = pd.get_dummies(s.klass, drop_first=True).astype(float).values
    print(f"\n===== {label} =====")
    # model comparison
    m0 = binfit(s, [fe], False); mc = binfit(s, [fe, cl], False)
    ms = binfit(s, [s.z.values, fe], False); mb = binfit(s, [s.z.values, fe, cl], False)
    for nm, m in (("region FE only", m0), ("+ road class", mc), ("+ score", ms), ("+ score + class", mb)):
        print(f"  KSI share  {nm:<18} deviance {m.deviance:8.1f}  AIC {m.aic:8.1f}")
    print(f"  LR score added to class: chi2 {mc.deviance-mb.deviance:.2f} (1 df) p={stats.chi2.sf(mc.deviance-mb.deviance,1):.2g};"
          f" LR class added to score: chi2 {ms.deviance-mb.deviance:.2f} (2 df) p={stats.chi2.sf(ms.deviance-mb.deviance,2):.2g}")
    # same for KSI per passage (NB2)
    y = d.ksi.values.astype(float)
    def nbll(cols):
        X = sm.add_constant(np.column_stack(cols))
        return sm.NegativeBinomial(y, X, loglike_method="nb2").fit(disp=0, maxiter=2000, method="bfgs")
    lp = np.log(d.passages.values); fed = pd.get_dummies(d.city, drop_first=True).astype(float).values
    cld = pd.get_dummies(d.klass, drop_first=True).astype(float).values
    a0, ac, as_, ab = nbll([lp, fed]), nbll([lp, fed, cld]), nbll([d.z.values, lp, fed]), nbll([d.z.values, lp, fed, cld])
    for nm, m in (("region FE + exposure", a0), ("+ road class", ac), ("+ score", as_), ("+ score + class", ab)):
        print(f"  KSI/passage {nm:<20} logLik {m.llf:9.1f}  AIC {m.aic:8.1f}")
    print(f"  LR score added to class: chi2 {2*(ab.llf-ac.llf):.2f} p={stats.chi2.sf(2*(ab.llf-ac.llf),1):.2g};"
          f" LR class added to score: chi2 {2*(ab.llf-as_.llf):.2f} p={stats.chi2.sf(2*(ab.llf-as_.llf),2):.2g}")
    # crash-count and exposure terms
    for nm, extra in (("+ log crashes", [np.log(s.all_crashes.values)]),
                      ("+ log passages", [np.log(s.passages.values)]),
                      ("+ both", [np.log(s.all_crashes.values), np.log(s.passages.values)])):
        m = binfit(s, [s.z.values, fe, cl] + extra)
        print(f"  KSI share +class {nm:<15} OR {np.exp(m.params[1]):.2f} [{np.exp(m.params[1]-1.96*m.bse[1]):.2f}, {np.exp(m.params[1]+1.96*m.bse[1]):.2f}]"
              f"  coef log crashes={m.params[-len(extra)]:.3f}")
    # per region OR (class-free, within region) and LORO (class-controlled, bootstrap)
    per = []
    for r, g in s.groupby("city"):
        if g.ksi.sum() == 0 or g.nonksi.sum() == 0 or len(g) < 5:
            per.append((r, np.nan)); continue
        m = sm.GLM(np.column_stack([g.ksi, g.nonksi]), sm.add_constant(g.z.values), family=sm.families.Binomial()).fit()
        per.append((r, np.exp(m.params[1])))
    print("  per-region KSI-share OR per SD:", ", ".join(f"{r} {o:.2f}" for r, o in per))
    lo = []
    for r in sorted(s.city.unique()):
        dd = d[d.city != r].reset_index(drop=True)
        rr = binom_contrast(dd, dd.z.values, True)
        lo.append((r, rr[0], rr[4]))
    print("  LORO KSI share +class: OR range %.2f-%.2f, max p* %.3f" % (min(x[1] for x in lo), max(x[1] for x in lo), max(x[2] for x in lo)))
    print("   ", "; ".join(f"-{r}: {o:.2f} p*={p:.3f}" for r, o, p in lo))

# KSI share by location (junction-flagged subset, de-duplicated join)
d = pd.read_csv(P); d["klass"] = d.hw_road.map(CLASS); d = d[(d.passages > 0) & d.klass.notna()]
v = pd.read_csv(f"{out}/panel_v2.csv")[["city", "passages", "all_crashes", "ksi", "j_all", "j_ksi", "l_all", "l_ksi"]]
key = ["city", "passages", "all_crashes", "ksi"]
v = v[~v.duplicated(key, keep=False)]; d = d[~d.duplicated(key, keep=False)]
m = d.merge(v, on=key, how="inner", validate="one_to_one").reset_index(drop=True)
print("\n===== location subset =====")
print(m.groupby("city")[["j_all", "l_all", "j_ksi", "l_ksi"]].sum())
for label, col in SCORES:
    mm = m[m[col].notna()].copy(); mm["z"] = (mm[col] - mm[col].mean()) / mm[col].std()
    for loc in ("l", "j"):
        s = mm[mm[f"{loc}_all"] > 0].reset_index(drop=True)
        s["ksi"], s["all_crashes"] = s[f"{loc}_ksi"], s[f"{loc}_all"]; s["nonksi"] = s.all_crashes - s.ksi
        r = binom_contrast(s, s.z.values, True)
        print(f"  {label:<22} {'mid-block' if loc=='l' else 'junction':<9} KSI share +class OR {fmt(r)}  (n={r[5]}, regions={s.city.nunique()})")
