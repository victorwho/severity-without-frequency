"""Wild-cluster score bootstrap for the single pre-specified contrast (G1 score >= 65)."""
import sys
sys.argv = ["x", sys.argv[1]]
src = open("severity_decomposition.py", encoding="utf-8").read().split('if __name__ == "__main__":')[0]
exec(compile(src, "sd", "exec"))
d = load(sys.argv[1], "risk_old_refetch")
x = (d.risk_old_refetch >= 65).astype(float).values
for wc in (False, True):
    for oc in ("ksi", "nonksi", "all_crashes"):
        r = nb_contrast(d, d[oc].values.astype(float), x, wc)
        print(f"G1 >=65 {oc:<11} {'+class' if wc else 'marginal':<8} {r[5]:<7} RR {fmt(r)}")
    r = binom_contrast(d, x, wc)
    print(f"G1 >=65 KSI|crash    {'+class' if wc else 'marginal':<8} BINOM   OR {fmt(r)}")
