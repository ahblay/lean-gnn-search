RUN=$1 KS=1,10,16,32,100 python - <<'EOF'
import csv, os, statistics as st
KS = [int(k) for k in os.environ["KS"].split(",")]
def recall(ranks, k):
    r = [int(x) for x in ranks.split(";") if x]
    return sum(x <= k for x in r) / len(r)
rows = []
with open(f"/home/sefeldma/scratch/lean-gnn/{os.environ['RUN']}/metrics.csv") as f:
    for r in csv.DictReader(f):
        try:
            if not r["ranks"] or not r["cos_ranks"]: continue
            rows.append({"epoch": int(r["epoch"]), "held": int(r["held_out"]), "pos": int(r["pos"]),
                         **{f"r{k}": recall(r["ranks"], k) for k in KS},
                         **{f"cos_r{k}": recall(r["cos_ranks"], k) for k in KS}})
        except (ValueError, TypeError, KeyError, ZeroDivisionError): pass
cols = [f"r{k}" for k in KS] + [f"cos_r{k}" for k in KS]
head = lambda first: print(f"{first:>14} {'n':>6} " + " ".join(f"{c:>8}" for c in cols))
line = lambda lab, b: print(f"{lab:>14} {len(b):>6,} " + " ".join(f"{st.mean(r[c] for r in b):>8.3f}" for c in cols))
for e in sorted({r["epoch"] for r in rows}):
    h = [r for r in rows if r["epoch"] == e and r["held"] == 1]
    print(f"\nepoch {e+1}, held-out"); head("|K|"); line("all", h)
    for lo in range(0, 500_000, 100_000):
        b = [r for r in h if lo <= r["pos"] < lo + 100_000]
        if b: line(f"{lo//1000}-{(lo+100_000)//1000}k", b)
EOF
