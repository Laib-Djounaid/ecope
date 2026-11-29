"""Static checks of main_asof.tex: environments, citations vs bibliography, labels vs references, braces,
number macros vs results/numbers.tex, $ balance.
Usage: .venv/Scripts/python tools/check_tex_asof.py main_asof.tex results/numbers.tex
"""
import re, sys, collections
t = open(sys.argv[1], encoding="utf-8").read()
BS = "\\"
b = collections.Counter(re.findall(re.escape(BS + "begin{") + r"(\w+\*?)\}", t))
e = collections.Counter(re.findall(re.escape(BS + "end{") + r"(\w+\*?)\}", t))
print("env mismatch:", {k: (b[k], e[k]) for k in set(b) | set(e) if b[k] != e[k]})
body = t.split(BS + "begin{thebibliography}")[0]
cites = set(k.strip() for g in re.findall(re.escape(BS) + r"cite[pt]?(?:\[[^\]]*\])*\{([^}]*)\}", body) for k in g.split(","))
items = set(re.findall(re.escape(BS) + r"bibitem\{([^}]*)\}", t))
print("cited not in bib:", cites - items)
print("bib not cited:", items - cites)
labels = set(re.findall(re.escape(BS) + r"label\{([^}]*)\}", t))
refs = set(re.findall(re.escape(BS) + r"(?:eq)?ref\{([^}]*)\}", t))
print("refs undefined:", refs - labels)
depth = 0
for i, ch in enumerate(t):
    if ch == "{" and t[i - 1] != BS:
        depth += 1
    elif ch == "}" and t[i - 1] != BS:
        depth -= 1
    if depth < 0:
        print("negative brace depth at line", t[:i].count("\n") + 1)
        break
print("final brace depth", depth)
num = set(re.findall(re.escape(BS) + r"newcommand\{" + re.escape(BS) + r"(\w+)\}", open(sys.argv[2], encoding="utf-8").read()))
used = set(re.findall(re.escape(BS) + r"((?:n|prev|gbif|pct|survey|prior|effort)[A-Z]\w*|bufferKm|blockKm|kNeighbours)", t))
print("number macros missing:", used - num)
dollars = body.count("$") - body.count(BS + "$")
print("dollar count even:", dollars % 2 == 0)
