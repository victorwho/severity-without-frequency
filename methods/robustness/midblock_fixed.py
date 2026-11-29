"""Mid-block vs junction split with a de-duplicated join (fixes the city+passages many-to-many
merge in repo/methods/rescore_class_control.py, which turned 1,186 sites into 1,320 rows),
plus a formal location x score interaction from a stacked model.
Usage: python midblock_fixed.py <validation/out dir>"""
import sys
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats
src = open("severity_decomposition.py", encoding="utf-8").read().split('if __name__ == "__main__":')[0]
exec(compile(src, "sd", "exec"))
out = sys.argv[1]
d = pd.read_csv(f"{out}/panel_final_b46.csv")
d["klass"] = d.hw_road.map(CLASS)
d = d[(d.passages > 0) & d.klass.notna()]
v = pd.read_csv(f"{out}/panel_v2.csv")[["city", "passages", "all_crashes", "ksi", "j_all", "j_ksi", "l_all", "l_ksi"]]
key = ["city", "passages", "all_crashes", "ksi"]
v = v[~v.duplicated(key, keep=False)]
d = d[~d.duplicated(key, keep=False)]
m = d.merge(v, on=key, how="inner", validate="one_to_one").reset_index(drop=True)
print(f"de-duplicated join: {len(m)} sites, link KSI={int(m.l_ksi.sum())}, junction KSI={int(m.j_ksi.sum())}, "
      f"link all={int(m.l_all.sum())}, junction all={int(m.j_all.sum())}")
for label, col in SCORES:
    s = m[m[col].notna()].reset_index(drop=True)
    s["z"] = (s[col] - s[col].mean()) / s[col].std()
    print(f"\n=== {label} (n={len(s)}) per-SD, class-controlled ===")
    for oc in ("l_ksi", "j_ksi", "l_all", "j_all"):
        r = nb_contrast(s, s[oc].values.astype(float), s.z.values, True)
        print(f"  {oc:<6} {r[5]:<7} RR {fmt(r)}")
    # stacked: each site twice (link, junction); interaction z x junction; region FE x location;
    # class dummies x location; log passages; clusters = region
    rows = []
    for loc, oc in ((0, "l_ksi"), (1, "j_ksi")):
        t = s.copy(); t["y"] = t[oc]; t["jn"] = loc; rows.append(t)
    st = pd.concat(rows, ignore_index=True)
    fe = pd.get_dummies(st.city + "_" + st.jn.astype(str), drop_first=True).astype(float).values
    cl = pd.get_dummies(st.klass + "_" + st.jn.astype(str), drop_first=True).astype(float).values
    X = sm.add_constant(np.column_stack([st.z * st.jn, st.z, np.log(st.passages), fe, cl]))
    y = st.y.values.astype(float)
    try:
        base = sm.NegativeBinomial(y, X, loglike_method="nb2").fit(disp=0, maxiter=2000, method="bfgs")
        mm = sm.NegativeBinomial(y, X, loglike_method="nb2").fit(disp=0, maxiter=2000, start_params=base.params,
              cov_type="cluster", cov_kwds={"groups": st.city.values, "use_correction": True})
        fam = "NB2"
    except Exception:
        mm = sm.GLM(y, X, family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": st.city.values})
        fam = "Poisson"
    b, se = mm.params[1], mm.bse[1]
    print(f"  interaction (junction vs link) ratio of RRs {np.exp(b):.2f} [{np.exp(b-1.96*se):.2f}, "
          f"{np.exp(b+1.96*se):.2f}] p={2*stats.norm.sf(abs(b/se)):.4f} ({fam})")
