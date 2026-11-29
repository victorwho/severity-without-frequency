"""Sensitivity to overlapping 150 m crash discs: re-attribute every crash to its NEAREST site
(within 150 m) in the nine regions whose raw crash files are available (DE: Baden-Wuerttemberg,
Berlin, Berlin-BZM; FR: Bordeaux, Nantes, Paris, Toulouse, Telraam-FR; ES: Madrid). Belgium (2),
Basel and Zurich keep their disc counts. Then re-run the per-SD headline models.
Usage: python nearest_site.py <validation/out dir> <raw crash dir> <scratch dir>"""
import math
import sys
import numpy as np, pandas as pd
src = open("severity_decomposition.py", encoding="utf-8").read().split('if __name__ == "__main__":')[0]
exec(compile(src, "sd", "exec"))
out, raw, scratch = sys.argv[1:4]
p = pd.read_csv(f"{out}/panel_final_b46.csv")
reg = pd.read_csv(f"{out}/panel_b46_registry.csv")
assert len(p) == len(reg) and (p.city.values == reg.city.values).all() and np.allclose(p.passages.fillna(-1), reg.passages.fillna(-1))
p["lon"], p["lat"] = reg.lon.values, reg.lat.values
FILES = {"de_bike_crashes.parquet": ["baden-wuerttemberg", "berlin", "berlin-bzm"],
         "fr_bike_crashes.parquet": ["bordeaux", "nantes", "paris", "toulouse", "telraam-fr"],
         "madrid_bike_crashes.parquet": ["madrid"]}
R = 150.0
new_all, new_ksi = p.all_crashes.values.copy(), p.ksi.values.copy()
for f, cities in FILES.items():
    cr = pd.read_parquet(f"{raw}/{f}")
    for c in (cities if f != "de_bike_crashes.parquet" else [cities[0], ("berlin", "berlin-bzm")]):
        group = [c] if isinstance(c, str) else list(c)
        idx = np.flatnonzero(p.city.isin(group).values & p.lon.notna().values)
        s = p.iloc[idx]
        kx = 111320 * math.cos(math.radians(s.lat.mean()))
        cx, cy = cr.lon.values * kx, cr.lat.values * 111320
        # bounding box prefilter
        bx = (cx > (s.lon.min() * kx - R)) & (cx < (s.lon.max() * kx + R)) & (cy > s.lat.min() * 111320 - R) & (cy < s.lat.max() * 111320 + R)
        cx, cy, k = cx[bx], cy[bx], cr.ksi.values[bx].astype(bool)
        d2 = np.stack([(cx - x * kx) ** 2 + (cy - y * 111320) ** 2 for x, y in zip(s.lon, s.lat)])  # sites x crashes
        disc = (d2 <= R * R)
        chk = disc.sum(1)
        match = float((chk == p.all_crashes.values[idx]).mean())
        near = np.where(disc.any(0), d2.argmin(0), -1)
        a = np.bincount(near[near >= 0], minlength=len(idx))
        kk = np.bincount(near[(near >= 0) & k], minlength=len(idx))
        print(f"{'+'.join(group):<22} sites {len(idx):>4}  disc-recount matches panel {match:.0%}  crashes {int(chk.sum())} -> {int(a.sum())}  KSI {int(disc[:, k].sum())} -> {int(kk.sum())}")
        new_all[idx], new_ksi[idx] = a, kk
q = p.copy(); q["all_crashes"], q["ksi"] = new_all, new_ksi
path = f"{scratch}/panel_nearest_b46.csv"; q.drop(columns=["lon", "lat"]).to_csv(path, index=False)
print(f"panel totals: crashes {int(p.all_crashes.sum())} -> {int(q.all_crashes.sum())}, KSI {int(p.ksi.sum())} -> {int(q.ksi.sum())}")
for label, col in SCORES:
    d = load(path, col)
    print(f"\n=== {label}, nearest-site attribution (n={len(d)}, crashes={int(d.all_crashes.sum())}, KSI={int(d.ksi.sum())}) ===")
    for wc in (False, True):
        tag = "+class" if wc else "marginal"
        for oc in ("ksi", "nonksi"):
            r = nb_contrast(d, d[oc].values.astype(float), d.z.values, wc)
            print(f"  {r[5]:<7} {oc:<7} per-SD {tag:<8} RR {fmt(r)}")
        r = binom_contrast(d, d.z.values, wc)
        print(f"  BINOM   KSI|crash per-SD {tag:<8} OR {fmt(r)}  (sites with >=1 crash: {r[5]})")
