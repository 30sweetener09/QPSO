"""So sánh ghép cặp (Wilcoxon, α = 0.05) giữa các phiên bản EAD-QPSO và QPSO.

    python scripts/compare_ead_variants.py cec2017 10

Đọc results/ (ed_qpso, qpso của chiến dịch) và results_ablation/ (EAD-A, EAD, QPSO,
ead_qpso_v2). ED-QPSO trùng từng bit với cấu hình EAD-A, nên hai nguồn được gộp làm một.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
suite, dim = sys.argv[1], int(sys.argv[2])
sys.path.insert(0, str(ROOT))
from evobench import conventions as C
from evobench.analysis import compare_pair
dirs = {"ED-QPSO (ablation)": ROOT / "results_ablation/EAD-A" / suite / f"D{dim}" / "ead_qpso",
        "ED-QPSO (chiến dịch)": ROOT / "results" / suite / f"D{dim}" / "ed_qpso",
        "v2 (Lehmer)": ROOT / "results_ablation/ead_qpso_v2" / suite / f"D{dim}" / "ead_qpso_v2",
        "QPSO (chiến dịch)": ROOT / "results" / suite / f"D{dim}" / "qpso",
        "EAD (đủ)": ROOT / "results_ablation/EAD" / suite / f"D{dim}" / "ead_qpso",
        "QPSO (ablation)": ROOT / "results_ablation/QPSO" / suite / f"D{dim}" / "qpso"}
rows = []
for name, d in dirs.items():
    for p in d.glob("F*_run*.json"):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r["budget_ok"] and r.get("benchmark") and r["max_fes"] == C.max_fes(suite, dim):
            rows.append((name, r["fid"], r["run"], float(C.clean_error(r["final_error"]))))
df = pd.DataFrame(rows, columns=["cfg", "fid", "run", "err"])
# Gộp bản chiến dịch và bản ablation (cùng tham số, cùng seed -> cùng kết quả)
df["cfg"] = df["cfg"].str.replace(r" \((chiến dịch|ablation)\)", "", regex=True)
df = df.drop_duplicates(["cfg", "fid", "run"])
nf = len(C.SUITES[suite].funcs)
runs_by = {c: set(r for r, g in d.groupby("run") if g.fid.nunique() == nf) for c, d in df.groupby("cfg")}
print({c: len(v) for c, v in runs_by.items()})
def compare(a, b):
    common = sorted(runs_by[a] & runs_by[b])
    d = df[df.run.isin(common)]
    t = {"+": 0, "=": 0, "-": 0}
    for fid, g in d.groupby("fid"):
        w = g.pivot(index="run", columns="cfg", values="err")
        t[compare_pair(w[a].to_numpy(), w[b].to_numpy())[1]] += 1
    return len(common), t
for a, b in [("ED-QPSO", "v2 (Lehmer)"), ("ED-QPSO", "EAD (đủ)"), ("ED-QPSO", "QPSO"),
             ("v2 (Lehmer)", "EAD (đủ)"), ("v2 (Lehmer)", "QPSO"), ("EAD (đủ)", "QPSO")]:
    if a in runs_by and b in runs_by:
        n, t = compare(a, b)
        print(f"{a:12s} so với {b:12s} ({n:2d} lần chạy chung): + {t['+']:2d}  = {t['=']:2d}  - {t['-']:2d}")
