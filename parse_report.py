"""Parse a Block B markdown report into one CSV row (Value column only).
Run: python parse_report.py report.md person.csv"""
import os, re, sys, pandas as pd
md, out = sys.argv[1], sys.argv[2]
spec = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "blockb_variable_types.csv"))
names = spec.iloc[:, 0].tolist()
def label(x):
    s = x.replace("_", " "); s = re.sub(r"\binr\b", "(INR)", s); return s[0].upper() + s[1:]
lab2name = {label(n).lower(): n for n in names}
text = open(md, encoding="utf-8").read()
pid = re.search(r"# Block B profile:\s*(\S+)", text).group(1)
row, unmatched = {"person_id": pid}, []
for line in text.splitlines():
    if not line.startswith("| ") or line.startswith("| Variable") or line.startswith("|---"):
        continue
    cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]
    if len(cells) < 2:
        continue
    lab, val = cells[0], cells[1]
    n = lab2name.get(lab.lower())
    if n is None:
        unmatched.append(lab); continue
    row[n] = None if val in ("", "—", "-") else val
pd.DataFrame([row], columns=["person_id"] + names).to_csv(out, index=False)
print(pid, "| variables with a value:", sum(v is not None for k, v in row.items() if k != "person_id"),
      "| unmatched labels:", len(unmatched), unmatched[:10])
