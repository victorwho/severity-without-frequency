"""Location x score interaction for the KSI share of crashes (stacked binomial), with
region x location and class x location effects; Wald (region-clustered) and exact wild score bootstrap."""
import sys
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats
src = open("severity_decomposition.py", encoding="utf-8").read().split('if __name__ == "__main__":')[0]
exec(compile(src, "sd", "exec"))
out = sys.argv[1]
d = pd.read_csv(f"{out}/panel_final_b46.csv"); d["klass"] = d.hw_road.map(CLASS); d = d[(d.passages > 0) & d.klass.notna()]
v = pd.read_csv(f"{out}/panel_v2.csv")[["city", "passages", "all_crashes", "ksi", "j_all", "j_ksi", "l_all", "l_ksi"]]
key = ["city", "passages", "all_crashes", "ksi"]
v = v[~v.duplicated(key, keep=False)]; d = d[~d.duplicated(key, keep=False)]
m = d.merge(v, on=key, how="inner", validate="one_to_one").reset_index(drop=True)
for label, col in SCORES:
    mm = m[m[col].notna()].copy(); mm["z"] = (mm[col] - mm[col].mean()) / mm[col].std()
    rows = []
    for jn, loc in ((0, "l"), (1, "j")):
        t = mm[mm[f"{loc}_all"] > 0].copy(); t["k"] = t[f"{loc}_ksi"]; t["n"] = t[f"{loc}_all"] - t[f"{loc}_ksi"]; t["jn"] = jn
        rows.append(t)
    st = pd.concat(rows, ignore_index=True)
    fe = pd.get_dummies(st.city + "_" + st.jn.astype(str), drop_first=True).astype(float).values
    cl = pd.get_dummies(st.klass + "_" + st.jn.astype(str), drop_first=True).astype(float).values
    X = sm.add_constant(np.column_stack([st.z * st.jn, st.z, fe, cl]))
    endog = np.column_stack([st.k, st.n])
    f = sm.GLM(endog, X, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": st.city.values})
    b, se = f.params[1], f.bse[1]
    Xr = np.delete(X, 1, axis=1)
    pr = sm.GLM(endog, Xr, family=sm.families.Binomial()).fit().predict(Xr)
    ntot = (st.k + st.n).values.astype(float)
    pb = score_bootstrap(X, st.k.values - ntot * pr, ntot * pr * (1 - pr), st.city.values)
    print(f"{label:<22} junction/mid-block ratio of ORs {np.exp(b):.2f} [{np.exp(b-1.96*se):.2f}, {np.exp(b+1.96*se):.2f}] "
          f"Wald p={2*stats.norm.sf(abs(b/se)):.4f} wild-boot p={pb:.3f} (clusters={st.city.nunique()})")
