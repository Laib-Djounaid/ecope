"""Compare the numbers of tables tab:holdout and tab:tests of main_asof.tex with the frozen hold-out outputs.
Usage: .venv/Scripts/python tools/check_tables_asof.py main_asof.tex reports/holdout/scores.csv reports/holdout/tests.csv
Note: H7 is reported as MISSING because its CSV row is named H7_i; its values were checked by hand.
"""
import re, sys
import pandas as pd

tex = open(sys.argv[1], encoding="utf-8").read()
sc = pd.read_csv(sys.argv[2]); te = pd.read_csv(sys.argv[3])
COLS = [("pathogens", "S", 5), ("pathogens", "T", 5), ("P1_halys_europe", "S", 3),
        ("P2_halys_namerica", "S", 3), ("P3_popillia_namerica", "S", 3)]
MAC = {r"\Masof": "EcoPE-GAT_asof", r"\Masofplus": "EcoPE-GAT_asof_plus", r"\Mcausal": "EcoPE-GAT_causal",
       r"\Mnoctx": "GAT_noctx_causal", r"\Lg": "G_lgbm", r"\Lnbr": "G_lgbm_nbr", r"\Lasof": "G_lgbm_nbr_asof",
       r"\Mleaky": "EcoPE-GAT_leaky", r"\Lleaky": "G_lgbm_nbr_leaky"}
bad = 0

def num(s):
    return float(s.replace("$", "").replace("{", "").replace("}", "").replace("\\textbf", "").replace("\\textit", ""))

# ---- tab:holdout
blk = tex[tex.index("\\label{tab:holdout}"):]
blk = blk[:blk.index("\\end{tabular}")]
for line in blk.splitlines():
    m = re.match(r"\s*(?:\\textbf\{|\\textit\{)?(\\[A-Za-z]+)", line)
    if not m or m.group(1) not in MAC or "&" not in line:
        continue
    vals = [c.strip().rstrip("\\").strip() for c in line.split("&")[1:]]
    for (ds, st, N), v in zip(COLS, vals):
        if v == "--":
            continue
        r = sc[(sc.dataset == ds) & (sc.setting == st) & (sc.N == N) & (sc.model == MAC[m.group(1)])]
        exp = round(float(r.pr_auc.iloc[0]), 3)
        got = num(re.sub(r"[^\d.\-]", "", v))
        if abs(exp - got) > 0.0015:
            bad += 1; print("HOLDOUT", m.group(1), ds, st, "tex", got, "csv", exp)

# ---- tab:tests
blk = tex[tex.index("\\label{tab:tests}"):]
blk = blk[:blk.index("\\end{tabular}")]
for line in blk.splitlines():
    m = re.match(r"\s*([A-Z]\d+b?)(?:/([A-Z]\d+))?\s", line)
    if not m or "&" not in line:
        continue
    cells = [c.strip().rstrip("\\").strip() for c in line.split("&")[1:]]
    sub = "emergence" if "emergence" in line.split("&")[0] else "all"
    for (ds, st, N), c in zip(COLS, cells):
        if c == "--":
            continue
        h = m.group(1) if ds == "pathogens" or not m.group(2) else m.group(2)
        nums = [float(x) for x in re.findall(r"[-+]?\d+\.\d+", c)]
        r = te[(te.dataset == ds) & (te.setting == st) & (te.N == N) & (te.hypothesis == h) & (te.subset == sub)]
        if h == "E5":
            r = r[r.a == "EcoPE-GAT_asof"]
        if r.empty:
            print("MISSING", h, ds, st, sub); bad += 1; continue
        r = r.iloc[0]
        exp = [round(r["diff"], 3), round(r.ci_lo, 3), round(r.ci_hi, 3)]
        star = "ast" in c
        if any(abs(a - b) > 0.0015 for a, b in zip(nums, exp)) or star != bool(r.supported):
            bad += 1; print("TEST", h, ds, st, sub, "tex", nums, star, "csv", exp, r.supported)
print("mismatches:", bad)
