"""
BLOCK B SCORING  (implements the Block B scoring instruction set v1)
===================================================================
Turns one person's Block B fields into 0–10 scores with a confidence, using three methods:
  Method 1  log scale     money (net worth, pay, largest gift, company turnover)
  Method 2  points scale  counts (count curve) and yes/no checklists (IIT Madras affinity, ownership)
  Method 3  signed scale  events with a direction, weakened by age -> timing score
plus Part F confidence (source tier, websites agreeing, recency, range narrowness).

Ground rules followed: unknown stays unknown (A4), all anchors / points in scoring_config.yaml (A5),
absolute scales, nothing divided by the database maximum (A7), every score returns the steps that
produced it (the BREAKDOWN), so anyone can see how it was reached.

Used by prepare_features.py. Unit tests with the instruction set's worked examples: test_scoring.py.
"""
import copy
import functools
import math
import os
import re
from urllib.parse import urlparse

import numpy as np
import pandas as pd

import ranker as rk
import readers as rd
CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scoring_config.yaml")
MIN_AMOUNT = 10_000            # amounts below ₹10,000 inside text are prices / face values, not money


def load_config(path=None):
    """scoring_config.yaml + the numbers changed in the app (scoring_overrides.yaml, see settings.py)."""
    import settings
    return settings.load_config(path)


# ============================================================================ the three methods
def log_score(value_cr, anchor_5, anchor_10):
    """Method 1. score = 5 + 5 × log10(value ÷ anchor_5) ÷ log10(anchor_10 ÷ anchor_5), capped 0–10."""
    if value_cr is None or value_cr <= 0:
        return 0.0
    s = 5 + 5 * math.log10(value_cr / anchor_5) / math.log10(anchor_10 / anchor_5)
    return round(min(10.0, max(0.0, s)), 2)


def count_score(n, curve):
    """Method 2, counts: the first appearance matters more than the tenth."""
    c = {int(k): float(v) for k, v in curve.items()}
    n = min(int(n), max(c))
    return c[max(k for k in c if k <= n)]


RATING_MOVE = re.compile(r"from\s+([A-D]{1,3}[+-]?)\s+to\s+([A-D]{1,3}[+-]?)(?![A-Za-z])")


def rating_move(item, t):
    """'(revised from A+ to A by ICRA)' -> ('Credit rating down A+ → A', -1). None if no two known grades."""
    m = RATING_MOVE.search(item)
    scale = t.get("rating_scale", [])
    if not m or m.group(1) not in scale or m.group(2) not in scale:
        return None
    a, b = scale.index(m.group(1)), scale.index(m.group(2))
    way = "down" if b > a else "up" if b < a else "same"
    return f"Credit rating {way} {m.group(1)} → {m.group(2)}", t["rating_move_points"][way]


def age_weight(age_years, half_life):
    """Method 3: an event `half_life` years old counts half."""
    return 0.5 ** (max(age_years, 0) / half_life)


# ============================================================================ confidence (Part F)
def source_tier(text, cfg):
    for rule in cfg["source_tiers"]:
        if re.search(rule["match"], text, re.I):
            return rule["tier"]
    return cfg["other_tier"]


def _lookup(table, x, key):
    for row in table:
        if x <= row[key]:
            return row["value"]
    return table[-1]["value"]


def confidence(sources, newest_year, range_ratio, estimated, cfg, now=rd.NOW):
    """Part F. sources = list of source strings (URLs or names). Returns (confidence, parts dict)."""
    if not sources:
        return None, {"note": "no sources"}
    tier = max(source_tier(s, cfg) for s in sources)
    sites = {urlparse(s).netloc.replace("www.", "") if s.startswith("http") else s.lower()[:40] for s in sources}
    agree = cfg["agreement"][min(len(sites), max(cfg["agreement"]))]
    rec = _lookup(cfg["recency"], now - newest_year, "max_years") if newest_year else 0.4
    narrow = _lookup(cfg["narrowness"], range_ratio, "max_ratio") if range_ratio else 1.0
    w = cfg["weights"]
    c = w["tier"] * tier + w["agreement"] * agree + w["recency"] * rec + w["narrowness"] * narrow
    if estimated:
        c *= cfg["estimated_factor"]
    return round(c, 3), {"tier": tier, "sites": len(sites), "agreement": agree, "recency": rec,
                         "narrowness": narrow, "estimated": bool(estimated)}


# ============================================================================ helpers on one person's row
def _filled(v):
    return isinstance(v, str) and v.strip() != "" or (isinstance(v, (int, float, np.number)) and not pd.isna(v))


# ============================================================================ numbers written inside text
_TN = {}


def set_text_rules(cfg):
    """Compile the text_numbers rules of scoring_config.yaml (called by score_all; defaults to the config file)."""
    t = cfg.get("text_numbers", {})
    _tag_money.cache_clear()
    verbs = t.get("change_verbs", "(?!x)x")
    _TN.update(
        back=int(t.get("look_back_chars", 40)),
        neg=re.compile(t["negative_words"], re.I) if t.get("negative_words") else None,
        old=re.compile(t["old_value_words"], re.I) if t.get("old_value_words") else None,
        # "<verb> [up to 3 words] from X to " -> "<verb> ... to "  (X is the old value)
        chg_from=re.compile(rf"\b((?:{verbs})\b(?:\s+[A-Za-z]+){{0,3}}?)\s+from\s+[^;•()]*?\s+to\s+", re.I),
        # "<verb> [up to 2 words, no digits] to " : the value now comes after the LAST such marker
        chg_to=re.compile(rf"\b(?:{verbs})\b(?:\s+[A-Za-z]+){{0,2}}?\s+to\s+", re.I),
        mult={k.lower(): float(v) for k, v in (t.get("count_multipliers") or {}).items()},
        dedupe=bool(t.get("dedupe_total_across_columns", True)), cfg=id(cfg),
        kind_back=int(t.get("kind_look_back_chars", 60)),
        kinds=[(k, re.compile(rf"\b(?:{pat})\b", re.I)) for k, pat in (t.get("amount_kinds") or {}).items()])


def _kind_of(it, a, prev_end):
    """What kind of money one amount is: the word right after it ('₹300 crore revenue'), else the nearest kind
    word before it in the same clause and after the previous amount ('profit of ₹300 crore'). None if no word."""
    t = _tn()
    after = re.sub(r"^[\s)]+", "", it[a["end"]:a["end"] + 30])
    for k, rx in t["kinds"]:
        if rx.match(after):
            return k
    before = re.split(r"[;•|]|,\s+(?=[A-Za-z])", it[max(prev_end, a["start"] - t["kind_back"]):a["start"]])[-1]
    best, pos = None, -1
    for k, rx in t["kinds"]:
        for m in rx.finditer(before):
            if m.end() > pos:
                best, pos = k, m.end()
    return best


_SKIP = {}


def _skip_re(pattern):
    if not pattern:
        return None
    if pattern not in _SKIP:
        _SKIP[pattern] = re.compile(pattern, re.I)
    return _SKIP[pattern]


def _tn():
    if not _TN:
        set_text_rules(load_config())
    return _TN


def _clause_before(text, start):
    """The words just before position `start`, in the same clause (not past ; • | or a comma between phrases)."""
    seg = re.split(r"[;•|]|,\s+(?=[A-Za-z])", text[:start])[-1]
    return seg[-_tn()["back"]:]


def _current_part(it):
    """Keep what a change phrase says the value is NOW: 'reduced from 45% to 30%' -> 'reduced to 30%';
    '26% (diluted to 18% in 2023)' -> '18% in 2023)'."""
    t = _tn()
    it = t["chg_from"].sub(lambda m: m.group(1) + " to ", it)
    last = None
    for m in t["chg_to"].finditer(it):
        last = m
    return it[last.end():] if last and re.search(r"\d", it[last.end():]) else it


@functools.lru_cache(maxsize=300_000)
def _tag_money(it):
    """Every amount in one text item, read ONCE (cached: a routed column is read by several parts):
    tuples (value ₹, is range, words before it in the clause, kind word or None)."""
    it = _current_part(rd._strip_dates_prices(it))
    out, prev_end = [], 0
    for a in rd.scan_amounts(it):
        pe, prev_end = prev_end, a["end"]
        if abs(a["value"]) >= MIN_AMOUNT:
            out.append((a["value"], a["low"] is not None, _clause_before(it, a["start"]), _kind_of(it, a, pe)))
    return tuple(out)


def _read_money(it, skip=None, notes=None, kinds=None, default_kind=None, strict=False, fixed=False):
    """Every money amount in one text item, in ₹, SIGNED: an amount right after a loan / debt / loss word is
    negative, an amount after an old-value word ('up from') or after a part's skip words ('valuation') is left
    out, and with `kinds` an amount of another kind is left out (an amount with no kind word takes
    `default_kind`, the kind its column holds; with `strict` (a routed column) an amount of no known kind is left
    out too). Prices and face values are removed first; amounts below
    MIN_AMOUNT are ignored. Notes say what was done."""
    t, out = _tn(), []
    for x, is_range, before, k in _tag_money(it):
        shown = f"₹{x / 1e7:,.4g} crore"
        if fixed is True or (isinstance(fixed, (list, tuple)) and k in fixed):
            k = default_kind                                 # the column name decides the kind (always / for these words)
        else:
            k = k or default_kind
        if kinds and (k not in kinds if strict else (k is not None and k not in kinds)):
            if k is not None:
                notes is not None and notes.append(f"left out {shown} (it is {k}, not {'/'.join(kinds)})")
            continue
        if skip is not None and skip.search(before):
            notes is not None and notes.append(f"left out {shown} (after '{skip.search(before).group(0)}')")
            continue
        if not is_range and t["old"] is not None and t["old"].search(before):
            notes is not None and notes.append(f"left out {shown} (old value)")
            continue
        if t["neg"] is not None and t["neg"].search(before):
            notes is not None and notes.append(f"{shown} counted as minus (after '{t['neg'].search(before).group(0)}')")
            x = -abs(x)
        out.append(x)
    return out


_COUNT_NUM = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?:\s*(?:[-–]|to)\s*(\d[\d,]*(?:\.\d+)?))?\s*([A-Za-z]+)?", re.I)


def _read_count(it, notes=None):
    """The first plain number in a text item, after removing dates, years and old values:
    '2.3 lakh employees' -> 230000, '1.5k' -> 1500, '3-4x' -> 3.46 (geometric middle), 'Joined 2019-04-01; 21 years' -> 21."""
    t = _tn()
    it = _current_part(rd.strip_years(rd._strip_dates_prices(it)))
    it = re.sub(r"\b(?:19|20)\d\d-\d\d(?:-\d\d)?\b", " ", it)              # ISO dates are not quantities
    for m in _COUNT_NUM.finditer(it):
        if t["old"] is not None and t["old"].search(_clause_before(it, m.start())):
            continue
        a = float(m.group(1).replace(",", ""))
        b = float(m.group(2).replace(",", "")) if m.group(2) else None
        word = (m.group(3) or "").lower()
        if b is not None and not (1900 <= a <= 2100 and 1900 <= b <= 2100) and a > 0 and b > 0:
            x = rd.range_middle(a, b)
            notes is not None and notes.append(f"range {m.group(1)}–{m.group(2)} read as its middle {x:.3g}")
        else:
            x = a
        if word in t["mult"]:
            x *= t["mult"][word]
            notes is not None and notes.append(f"'{m.group(0).strip()}' read as {x:,.0f}")
        return x
    return None


def _amounts(v, kinds=None, notes=None, default_kind=None, strict=False, fixed=False):
    return [a for a in _read_money(v, None, notes, kinds, default_kind, strict, fixed) if abs(a) >= MIN_AMOUNT] if isinstance(v, str) else \
           ([float(v)] if _filled(v) else [])


def _money(v, kinds=None, notes=None):
    """One money value from a cell: the amount the cell STARTS with ('₹5–10 lakh', '₹4,132.50 crore'),
    otherwise the largest amount written in it. With kinds, amounts of other kinds are left out
    ('revenue ₹1,200 crore; net worth ₹85 crore' -> 85 for net worth)."""
    if isinstance(v, (int, float, np.number)):
        return float(v) if not pd.isna(v) else None
    x = rd.parse_amount(v) if isinstance(v, str) else np.nan
    n = []
    a = _amounts(v, kinds, n)
    if notes is not None:
        notes += n
    if isinstance(x, float) and not np.isnan(x) and x >= MIN_AMOUNT and (not kinds or not n or any(abs(y - x) < 1 for y in a)):
        return x
    return max(a) if a else None


def _range_ratio(v):
    """high ÷ low of the first money range in a cell (for confidence: a narrow range is more certain)."""
    rb = rd.range_bounds(v) if isinstance(v, str) else None
    return rb[1] / rb[0] if rb and rb[0] > 0 else None


class SourceIndex:
    """Finds the source / evidence-date column that belongs to a field (longest shared name prefix)."""
    def __init__(self, columns):
        self.sources = [c for c in columns if c.endswith(("_source", "_sources"))]
        self.dates = [c for c in columns if c.endswith("evidence_date")]
        self._memo = {}

    @staticmethod
    def _best(col, cands):
        best, n = None, 0
        for s in cands:
            k = len(os.path.commonprefix([col, s]))
            if k > n:
                best, n = s, k
        return best if n >= 10 else None

    def source_of(self, col):
        if ("s", col) not in self._memo:
            self._memo[("s", col)] = self._best(col, self.sources)
        return self._memo[("s", col)]

    def date_of(self, col):
        if ("d", col) not in self._memo:
            self._memo[("d", col)] = self._best(col, self.dates)
        return self._memo[("d", col)]


def _sources(row, cols, idx):
    out = []
    for c in cols:
        s = idx.source_of(c)
        if s and _filled(row.get(s)):
            out += rd.items(str(row[s]))
    return list(dict.fromkeys(out))


def _newest_year(row, cols, idx):
    ys = []
    for c in cols:
        for cc in (idx.date_of(c), c):
            if cc and _filled(row.get(cc)):
                y = rd.latest_year_cell(str(row[cc]))
                if not pd.isna(y) and y <= rd.NOW + 0.1:
                    ys.append(y)
    return max(ys) if ys else None


def _short(v, n=140):
    s = re.sub(r"\s*<br\s*/?>\s*", " ", str(v))
    return s if len(s) <= n else s[:n - 1] + "…"


# ============================================================================ scoring one person
def score_person(row, raw_row, cfg, idx, now=rd.NOW):
    """row = the person's fields AFTER the leak guard; raw_row = BEFORE it (only used for the display-only
    'has donated to IIT Madras' item). Returns (scores dict, breakdown rows)."""
    pid = row.get(rd.ID_COL)
    scores, bd = {}, []

    def step(dim, method, item, written="", converted="", points="", note=""):
        bd.append(dict(person_id=pid, dimension=dim, method=method, item=item, as_written=_short(written),
                       converted=converted, points_or_score=points, note=note))

    # ---- Method 1: log scale
    for dim, d in cfg["log_scale"].items():
        used, value = None, None
        for c in d["columns"]:
            v = row.get(c)
            if not _filled(v):
                continue
            notes, kinds = [], d.get("amount_kinds")
            routed = c in d.get("routed", {})                 # a Text/List column routed here by kind
            if routed or d.get("per_item"):
                if routed:
                    a = _amounts(v, d["routed"][c][0], notes, d["routed"][c][1], strict=True, fixed=d["routed"][c][2])
                else:
                    a = _amounts(v, kinds, notes)
                value = max(a) if a else None
            else:
                value = _money(v, kinds, notes)
            if value:
                used = c
                break
        if not value:
            scores[f"score_{dim}"], scores[f"conf_{dim}"] = None, None
            step(dim, "log scale", "(no amount found)", note="unknown stays unknown")
            continue
        cr = value / 1e7
        s = log_score(cr, d["anchor_5"], d["anchor_10"])
        ratio = _range_ratio(row.get(used))
        if used.endswith("_midpoint"):
            lo, hi = _money(row.get(used.replace("_midpoint", "_lower"))), _money(row.get(used.replace("_midpoint", "_upper")))
            ratio = hi / lo if lo and hi else ratio
        est = used in d.get("estimated_columns", [])
        if dim == "networth":                                           # extra inputs listed in confidence_inputs
            for lo_c, hi_c in [("personal_wealth_triangulated_networth_lower", "personal_wealth_triangulated_networth_upper"),
                               ("personal_wealth_estimated_networth_lower", "personal_wealth_estimated_networth_upper")]:
                lo, hi = _money(row.get(lo_c)), _money(row.get(hi_c))
                if ratio is None and lo and hi and lo > 0:
                    ratio = hi / lo
        conf, parts = confidence(_sources(row, [used], idx), _newest_year(row, [used], idx), ratio, est, cfg["confidence"], now)
        if dim == "networth" and conf is not None:
            n_src = _first_number(row.get("personal_wealth_triangulated_networth_source_count"))
            if n_src and n_src >= 3 and parts.get("agreement", 1) < 1:  # the LLM says 3+ sources agree
                conf = round(conf + cfg["confidence"]["weights"]["agreement"] * (1 - parts["agreement"]), 3)
                parts["agreement"] = 1.0
            lvl = str(row.get("personal_wealth_triangulated_networth_confidence") or "").strip().lower()
            f = cfg.get("llm_confidence_factor", {}).get(lvl)
            if f:
                conf = round(conf * f, 3)
                parts["llm_confidence"] = lvl
        scores[f"score_{dim}"], scores[f"conf_{dim}"] = s, conf
        step(dim, "log scale", used, row.get(used), f"₹{cr:,.2f} crore" + (f" [{'; '.join(dict.fromkeys(notes))}]" if notes else ""),
             s, f"5 + 5 × log10({cr:,.4g} ÷ {d['anchor_5']}) ÷ log10({d['anchor_10']} ÷ {d['anchor_5']}), capped 0–10")
        step(dim, "confidence", "sources", "; ".join(_sources(row, [used], idx))[:140], str(parts), conf)

    # ---- Method 2a: counts
    curve = cfg["count_curve"]
    for dim, d in cfg["counts"].items():
        cols = [c for c in d["columns"] if _filled(row.get(c))]
        if not cols:
            scores[f"score_{dim}"], scores[f"conf_{dim}"] = None, None
            step(dim, "count curve", "(nothing found)", note="unknown stays unknown")
            continue
        seen = set()
        for c in cols:
            names = [re.split(r"\s*\(", it, 1)[0].strip().lower() for it in rd.items(str(row[c]))]
            new = [x for x in names if x not in seen] if cfg.get("count_dedupe", True) else names
            seen.update(names)
            step(dim, "count curve", c, row[c], f"{len(new)} new item(s)" + (f" ({len(names) - len(new)} already counted)" if len(new) < len(names) else ""))
        n = len(seen) if cfg.get("count_dedupe", True) else sum(rd.count(row[c]) for c in cols)
        s = count_score(n, curve)
        conf, parts = confidence(_sources(row, cols, idx), _newest_year(row, cols, idx), None, False, cfg["confidence"], now)
        scores[f"score_{dim}"], scores[f"conf_{dim}"] = s, conf
        step(dim, "count curve", "TOTAL", "", f"{n} item(s)", s, "count curve: 0→0, 1→4, 2→6, 3→8, 4→9, 5+→10")

    # ---- Method 2b: checklists
    removed_iitm_gift = any(isinstance(raw_row.get(c), str) and raw_row.get(c) != row.get(c)
                            for c in raw_row.index if c not in (rd.ID_COL, rd.DONATION_COL))
    for dim, d in cfg["checklists"].items():
        total, model_total, known = 0.0, 0.0, False
        for it in d["items"]:
            if it.get("source") == "donated_to_iitm":
                ans = "yes" if removed_iitm_gift else "unknown"
                pts = it["points"] if ans == "yes" else 0
                ev = "gift(s) to IIT Madras found (removed from the model's inputs by the leak guard)" if ans == "yes" else ""
            else:
                cols = [c for c in it["columns"] if _filled(row.get(c))]
                if it.get("must_match"):
                    cols = [c for c in cols if re.search(it["must_match"], str(row[c]), re.I)]
                if not cols:
                    ans, pts, ev = "unknown", 0, ""
                elif "points_each" in it:
                    k = sum(rd.count(row[c]) for c in cols)
                    ans, pts, ev = str(k), min(it["max_points"], k * it["points_each"]), row[cols[0]]
                else:
                    ans, pts, ev = "yes", it["points"], row[cols[0]]
            known |= ans != "unknown"
            total += pts
            if not it.get("display_only"):
                model_total += pts
            step(dim, "checklist", it["question"], ev, ans, pts, "display only: never used to train the model" if it.get("display_only") else "")
        s = min(10.0, total) if known else None
        sm = min(10.0, model_total) if known else None
        scores[f"score_{dim}"] = sm                                  # model input (no display-only items)
        if any(it.get("display_only") for it in d["items"]):
            scores[f"score_{dim}_display"] = s                       # what the team sees
        cols = [c for it in d["items"] for c in it.get("columns", [])]
        scores[f"conf_{dim}"] = confidence(_sources(row, cols, idx), _newest_year(row, cols, idx), None, False, cfg["confidence"], now)[0] if known else None
        step(dim, "checklist", "TOTAL", "", "", s if s is not None else "unknown", f"capped at 10; model uses {sm}")

    # ---- Method 3: signed, aged events -> timing
    t = cfg["timing"]
    seen, aged_sum, n_events = set(), 0.0, 0
    for c in t["columns"]:
        if not _filled(row.get(c)):
            continue
        for item in rd.items(str(row[c])):
            mv = rating_move(item, t)
            pool = t["events"][:1] if c in t.get("criticism_only_columns", []) else t["events"]
            rule = {"name": mv[0], "points": mv[1]} if mv else \
                next((e for e in pool if re.search(e["match"], item, re.I)), None)
            if rule is None:
                continue
            y = rd.latest_year_cell(item)
            if pd.isna(y) or y > now + 0.1:
                step("timing", "signed scale", c, item, rule["name"], "skipped", "no usable date")
                continue
            key = (rule["name"], round(y, 1))
            if key in seen:                                           # same event repeated in another field
                continue
            seen.add(key)
            age = now - y
            w = age_weight(age, t["half_life_years"])
            aged_sum += rule["points"] * w
            n_events += 1
            step("timing", "signed scale", c, item, f"{rule['name']} · {y:.1f}",
                 round(rule["points"] * w, 2), f"{rule['points']:+d} × 0.5^({age:.2f} ÷ {t['half_life_years']}) = {rule['points'] * w:+.2f}")
    if n_events:
        s = round(min(10.0, max(0.0, t["start"] + aged_sum)), 2)
        conf = confidence(_sources(row, t["columns"], idx), _newest_year(row, t["columns"], idx), None, False, cfg["confidence"], now)[0]
    else:
        s, conf = None, None
    scores["score_timing"], scores["conf_timing"] = s, conf
    step("timing", "signed scale", "TOTAL", "", f"{n_events} event(s)", s if s is not None else "unknown",
         f"{t['start']} + sum of aged points, capped 0–10" if n_events else "no events: unknown")
    return scores, bd


# ============================================================================ 19 group scores
NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")
PCT_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*%")


def _first_number(v):
    if isinstance(v, (int, float, np.number)):
        return None if pd.isna(v) else float(v)
    m = NUM_RE.search(str(v)) if _filled(v) else None
    return float(m.group(0).replace(",", "")) if m else None


def _values(row, cols, unit, skip=None, notes=None, dedupe=False, kinds=None, routed=None):
    """All values in the columns, one per item: money in crore (signed: debts and losses count as minus),
    plain numbers, or percentages. With dedupe, an amount with the same year already read from ANOTHER column
    is the same fact and is counted once."""
    out, seen = [], {}
    for c in cols:
        v = row.get(c)
        if not _filled(v):
            continue
        if isinstance(v, (int, float, np.number)):
            out.append(float(v) / (1e7 if unit == "crore" else 1))
            continue
        for it in rd.items(str(v)) or [str(v)]:
            it = rd.strip_names(it)                                   # digits inside names are not values
            if unit == "crore":
                whole = rd.parse_amount(rd._strip_dates_prices(it))
                n = []
                if routed and c in routed:                    # routed column: only amounts of the routed kind
                    k_c, dk, fx = routed[c]
                    vals = _read_money(it, skip, n, k_c, dk, strict=True, fixed=fx)
                    whole = np.nan
                else:
                    vals = _read_money(it, skip, n, kinds)
                if isinstance(whole, float) and not np.isnan(whole) and whole >= MIN_AMOUNT and len(it) < 40 and not n:
                    vals = [whole]                                     # the cell IS one amount ('₹5–10 lakh')
                if notes is not None:
                    notes += n
                year = rd.latest_year_cell(it) if dedupe and vals else np.nan     # slow: only when needed
                label = _item_label(it) if dedupe and vals and pd.isna(year) else ""
                for x in vals:
                    # same fact = same amount + same year; with no year, same amount + same description
                    key = (round(x, -3), int(year) if not pd.isna(year) else (label or None))
                    if dedupe and key[1] is not None and seen.get(key, c) != c:
                        notes is not None and notes.append(f"₹{x / 1e7:,.4g} crore ({key[1]}) already counted from another column")
                        continue
                    seen.setdefault(key, c)
                    out.append(x / 1e7)
            elif unit == "percent":
                cur = _current_part(rd._strip_dates_prices(it))
                for m in PCT_RE.finditer(cur):
                    if _tn()["old"] is not None and _tn()["old"].search(_clause_before(cur, m.start())):
                        continue
                    out.append(float(m.group(1)))
            else:
                x = _first_number(it) if "share" in it else _read_count(it, notes)
                if x is not None:
                    out.append(x)
    return out


def _item_label(it):
    """What an item is about, without its amounts and dates: 'Residential property – Pune (₹90.7 lakh)' ->
    'residential property pune'. Empty when the item is only an amount."""
    t = re.sub(r"\([^)]*\)", " ", str(it))
    t = re.sub(rf"(?:{rd.CURRENCY})\s*[\d.,]+\s*\w*|\b\d[\d.,]*\b", " ", t, flags=re.I)
    return " ".join(re.findall(r"[a-z]+", t.lower()))


def _distinct_items(row, cols, match=None):
    seen = []
    for c in cols:
        if _filled(row.get(c)):
            for it in rd.items(str(row[c])):
                if match and not re.search(match, it, re.I):
                    continue
                key = re.split(r"\s*\(", it, 1)[0].strip().lower()
                if key and key not in seen and not rd.UNKNOWN_RE.search(key):
                    seen.append(key)
    return seen


def _points(v, table):
    s = str(v).strip().lower()
    if not s or rd.UNKNOWN_RE.search(s):
        return None
    for t in table:
        if re.search(t["match"], s, re.I):
            return t["points"]
    return None


def score_component(comp, row, cfg, idx, dims, now=rd.NOW):
    """One component -> (score or None, written evidence, converted value, formula text)."""
    m = comp["method"]
    cols = comp.get("columns", [])
    if m == "dimension":
        d = comp["dimension"]
        return dims.get(f"score_{d}"), "", "", f"the '{d.replace('_', ' ')}' score above"
    if m == "checklist":
        tot, known, ev = 0, False, []
        for it in comp["items"]:
            hit = [c for c in it["columns"] if _filled(row.get(c)) and not rd.UNKNOWN_RE.search(str(row[c]))]
            if hit:
                known, tot = True, tot + it["points"]
                ev.append(f"{it['question']} (+{it['points']})")
        return (min(10.0, tot) if known else None), "; ".join(ev), "", "sum of yes items, capped at 10"
    filled = [c for c in cols if _filled(row.get(c))]
    if not filled:
        return None, "", "", ""
    written = row[filled[0]]
    if m == "log":
        unit, notes = comp.get("unit", "crore"), []
        skip = _skip_re(comp.get("skip_amounts_after"))
        vals = _values(row, filled, unit, skip, notes, dedupe=comp.get("agg") == "total" and len(filled) > 1 and _tn()["dedupe"],
                       kinds=comp.get("amount_kinds"), routed=comp.get("routed"))
        vals = [v for v in vals if v != 0] if unit == "crore" else [v for v in vals if v > 0]   # money is signed
        if not vals:
            return None, written, "; ".join(notes), "no value found"
        x = sum(vals) if comp.get("agg") == "total" else max(vals)
        u = {"crore": "₹{:,.2f} crore", "percent": "{:,.1f}%", "number": "{:,.4g}"}[unit]
        return (log_score(x, comp["anchor_5"], comp["anchor_10"]), written, u.format(x) + (f" ({comp['agg']} of {len(vals)})" if len(vals) > 1 else "")
                + (f" [{'; '.join(notes)}]" if notes else "") + (" (minus or zero: score 0)" if x <= 0 else ""),
                f"5 + 5 × log10({x:,.4g} ÷ {comp['anchor_5']}) ÷ log10({comp['anchor_10']} ÷ {comp['anchor_5']})" if x > 0 else "minus or zero after debts or losses: score 0")
    if m == "log_count":
        n = len(_distinct_items(row, filled))
        if n == 0:
            return None, written, "", "no items"
        return (log_score(n, comp["anchor_5"], comp["anchor_10"]), written, f"{n} distinct item(s)",
                f"5 + 5 × log10({n} ÷ {comp['anchor_5']}) ÷ log10({comp['anchor_10']} ÷ {comp['anchor_5']})")
    if m == "curve":
        n = len([c for c in filled if not rd.UNKNOWN_RE.search(str(row[c]))]) if comp.get("count_filled_columns") \
            else len(_distinct_items(row, filled, comp.get("match")))
        return count_score(n, cfg["count_curve"]), written, f"{n} item(s)" + (f" matching '{comp['match']}'" if comp.get("match") else ""), "count curve 0,4,6,8,9,10"
    if m == "points":
        pts = [p for c in filled for it in (rd.items(str(row[c])) or [str(row[c])]) for p in [_points(it, comp["table"])] if p is not None]
        if not pts:
            return None, written, "", "no matching words"
        return float(max(pts)), written, "", "points table (best match)"
    if m == "recency":
        ys = [y for c in filled for y in [rd.latest_year_cell(str(row[c]))] if not pd.isna(y) and y <= now + 0.1]
        if not ys:
            return None, written, "", "no date"
        age = now - max(ys)
        return float(next(t["points"] for t in cfg["recency"] if age <= t["max_years"])), written, f"latest {max(ys):.1f} ({age:.1f} yrs ago)", "recency table"
    if m == "thresholds":
        x = _first_number(rd.strip_years(rd.strip_names(str(written))))
        if x is None:
            return None, written, "", "no number"
        tab = comp["table"]
        pts = next((p for lim, p in tab if x <= lim), tab[-1][1]) if comp["direction"] == "lower_better" \
            else next((p for lim, p in tab if x >= lim), tab[-1][1])
        return float(pts), written, f"{x:g}", f"bands ({comp['direction'].replace('_', ' ')})"
    raise ValueError(m)


def _dim_summary(bd_rows):
    """For each instruction-set score: (value as written, converted, formula) from its own breakdown rows,
    so the group table shows what the ★ part read. Its full steps stay in the breakdown under its own name."""
    out = {}
    for r in bd_rows:
        d = r["dimension"]
        if r["item"] == "TOTAL" or (r["method"] in ("log scale",) and r["item"] != "sources" and d not in out):
            out[d] = (r["as_written"], r["converted"], r["note"])
    return out


def _comp_columns(comp, cfg):
    """The input columns one group part reads (for a 'dimension' part: the columns of that score)."""
    if comp["method"] != "dimension":
        return comp.get("columns") or [c for it in comp.get("items", []) for c in it["columns"]]
    d = comp["dimension"]
    if d == "timing":
        return list(cfg["timing"]["columns"])
    for sec in ("log_scale", "counts"):
        if d in cfg.get(sec, {}):
            return list(cfg[sec][d]["columns"])
    if d in cfg.get("checklists", {}):
        return [c for it in cfg["checklists"][d]["items"] for c in it.get("columns", [])]
    return []


def score_groups(row, cfg, idx, dims, now=rd.NOW, dim_bd=None):
    """19 group scores = weighted average of the known components. Returns (scores dict, breakdown rows).
    The 10 instruction-set scores are parts of their groups, marked ★."""
    dim_bd = dim_bd or {}
    pid = row.get(rd.ID_COL)
    out, bd = {}, []
    for gk, g in cfg["groups"].items():
        num = den = cnum = cden = 0.0
        n_known = 0
        years = []                                               # newest date of each known part (Layer 3 recency)
        known_rows = []                                          # (breakdown row, weight × score) -> contribution
        for comp in g["components"]:
            sc_, written, conv, formula = score_component(comp, row, cfg, idx, dims, now)
            conf = None
            if sc_ is not None:
                if comp["method"] == "dimension":
                    conf = dims.get(f"conf_{comp['dimension']}")
                else:
                    cols = comp.get("columns") or [c for it in comp.get("items", []) for c in it["columns"]]
                    rt = comp.get("routed") or {}          # Part F: a routed column counts only if it gave an amount
                    cols = [c for c in cols if c not in rt or _values(row, [c], comp.get("unit", "crore"), routed=rt)]
                    conf = confidence(_sources(row, cols, idx), _newest_year(row, cols, idx), None, False, cfg["confidence"], now)[0]
                num += comp["weight"] * sc_
                den += comp["weight"]
                n_known += 1
                y_ = _newest_year(row, _comp_columns(comp, cfg), idx)
                if y_ is not None:
                    years.append(y_)
                if conf is not None:
                    cnum, cden = cnum + comp["weight"] * conf, cden + comp["weight"]
            out[f"comp_{gk}_" + re.sub(r"\W+", "_", comp["name"]).strip("_")] = sc_
            label = f"G{int(gk[1:]):02d} {g['name']}"
            item = comp["name"]
            if comp["method"] == "dimension":
                item = "★ " + item
                if sc_ is not None and comp["dimension"] in dim_bd:
                    written, conv, f = dim_bd[comp["dimension"]]
                    formula = f"instruction-set score: {f}" if f else "instruction-set score (steps below)"
            how = ""
            if sc_ is not None:                                   # the whole calculation in one line
                f_ = re.sub(r"^instruction-set score: ", "", formula or "")
                f_ = {"points table (best match)": "points for the matching words", "count curve 0,4,6,8,9,10":
                      "count curve (0→0, 1→4, 2→6, 3→8, 4→9, 5+→10)"}.get(f_, f_)
                how = " → ".join(x for x in [f'"{_short(written, 60)}"' if _filled(written) else "", conv, f_] if x) + f" = {round(sc_, 2)}"
                if comp["method"] in ("log", "log_count") and sc_ in (0.0, 10.0):
                    how += " (formula went past the 0–10 scale: capped)"
            else:
                how = "nothing written in its columns: unknown, left out of the average"
            bd.append(dict(person_id=pid, dimension=label, method=comp["method"], item=item, how=how,
                           as_written=_short(written) if sc_ is not None else "", converted=conv,
                           points_or_score=round(sc_, 2) if sc_ is not None else "unknown", weight=comp["weight"],
                           adds_to_group="",
                           note=(f"weight {comp['weight']}; {formula}" if sc_ is not None else "unknown: left out of the average")))
            if sc_ is not None:
                known_rows.append((bd[-1], comp["weight"] * sc_))
        key = f"group_{gk}"
        out[key] = round(num / den, 2) if den else None
        for r_, ws in known_rows:
            r_["adds_to_group"] = round(ws / den, 3)                # weight × score ÷ total known weight
        out[f"conf_{key}"] = round(cnum / cden, 3) if cden else None
        out[f"year_{key}"] = round(max(years), 2) if years else None      # display only (Layer 3 recency)
        parts_txt = " + ".join(f"{r_['points_or_score']}×{r_['weight']:g}" for r_, _ in known_rows)
        bd.append(dict(person_id=pid, dimension=f"G{int(gk[1:]):02d} {g['name']}", method="group", item="GROUP SCORE",
                       how=(f"({parts_txt}) ÷ {den:g} = {out[key]}" if den else "no part known: unknown"),
                       as_written="", converted="", points_or_score=out[key] if den else "unknown", weight=den or "",
                       adds_to_group=out[key] if den else "",
                       note=(f"weighted average of {n_known} known of {len(g['components'])} components: "
                             f"{num:.2f} ÷ {den:g}") if den else "no component known"))
    return out, bd


def parts_reading(cfg):
    """{column: [(group key, part)]} for every column a group part reads (★ parts: the instruction-set score's columns)."""
    dim_cols = {}
    for d, v in cfg["log_scale"].items():
        dim_cols[d] = list(v["columns"])
    for d, v in cfg["counts"].items():
        dim_cols[d] = list(v["columns"])
    for d, v in cfg["checklists"].items():
        dim_cols[d] = [c for it in v["items"] for c in it.get("columns", [])]
    dim_cols["timing"] = list(cfg["timing"]["columns"])
    out = {}
    for gk, g in cfg["groups"].items():
        for comp in g["components"]:
            cols = dim_cols.get(comp.get("dimension"), []) if comp["method"] == "dimension" else \
                comp.get("columns", []) + [c for it in comp.get("items", []) for c in it["columns"]]
            for c in dict.fromkeys(cols):
                out.setdefault(c, []).append((gk, comp))
    return out


def column_read_as(row, col, comp, cfg, idx):
    """What one column holds, read the way its part reads it: (read as, score of this column alone)."""
    v = row.get(col)
    if not _filled(v) or rd.UNKNOWN_RE.search(str(v)):
        return "empty", None
    m = comp["method"]
    if m == "dimension":
        a = _money(v) if comp.get("dimension") in cfg["log_scale"] else None
        return (f"₹{a / 1e7:,.2f} crore" if a else f"{rd.count(v)} item(s)"), None
    if m == "checklist":
        q = [it["question"] for it in comp["items"] if col in it["columns"]]
        return f"yes: {q[0]}" if q else "yes", None
    sc_, _, conv, _ = score_component({**comp, "columns": [col]}, row, cfg, idx, {})
    return (conv or ("no value found" if sc_ is None else "")), (round(sc_, 2) if sc_ is not None else None)


def _fixed_rule(v):
    """column_kinds third value: 'fixed' -> True (the column name always decides the kind);
    a list of kinds -> words of those kinds are read as the column's kind; nothing -> False."""
    if v == "fixed":
        return True
    return list(v) if isinstance(v, (list, tuple)) else False


def route_text_numbers(cfg, columns, spec=None):
    """Part B for Text/List columns that no part names: attach each to the EXISTING part for every money kind
    (text_numbers.kind_parts), and event lists to the timing score. Decided from column names and data types
    only, never from the data (A7). Returns a copy of cfg; the column also stays in embeddings."""
    t = cfg.get("text_numbers", {})
    if not t.get("route_unscored_text") or cfg.get("_routed") is not None:
        return cfg
    cfg = copy.deepcopy(cfg)
    spec = rd.load_spec(rd.SPEC_FILE) if spec is None else spec
    taken = scored_columns(cfg) | set(cfg.get("not_scored", {})) | set(cfg.get("confidence_inputs", {}))
    typ = re.compile(t.get("route_types", "^(?:Text|List)"))
    auto = [c for c in columns if c not in taken and c not in (rd.ID_COL, rd.DONATION_COL)
            and not c.endswith(rd.SKIP) and typ.search(str(spec.get(c, "")))]
    parts = {comp["name"]: comp for g in cfg["groups"].values() for comp in g["components"]}
    routed = {}
    for c in auto:
        ck, fx = next(((r[0], _fixed_rule(r[2] if len(r) > 2 else None)) for r in t.get("column_kinds", [])
                       if re.search(r[1], c)), (None, False))
        for k, v in t.get("kind_parts", {}).items():
            if isinstance(v, dict):
                v = next((pp for pre, pp in v.items() if pre != "default" and c.startswith(pre)), v.get("default"))
            d = cfg["log_scale"][v[1:]] if v.startswith("★") else parts[v]
            if c not in d["columns"]:
                d["columns"] = list(d["columns"]) + [c]
            r = d.setdefault("routed", {}).setdefault(c, [[], ck, fx])
            r[0].append(k)
            routed.setdefault(c, []).append(v)
    ev = re.compile(t["event_columns"]) if t.get("event_columns") else None
    if ev is not None:
        cfg["timing"]["columns"] = list(cfg["timing"]["columns"]) + [c for c in auto if ev.search(c)]
    cfg["_routed"] = routed
    return cfg


def scored_columns(cfg):
    """Every column read by a score (instruction-set scores and group parts)."""
    out = set()
    for v in cfg["log_scale"].values():
        out |= set(v["columns"])
    for v in cfg["counts"].values():
        out |= set(v["columns"])
    for v in cfg["checklists"].values():
        for it in v["items"]:
            out |= set(it.get("columns", []))
    out |= set(cfg["timing"]["columns"])
    for g in cfg["groups"].values():
        for comp in g["components"]:
            out |= set(comp.get("columns", [])) | {c for it in comp.get("items", []) for c in it["columns"]}
    return out


def coverage(columns, spec_types, cfg, text_cols):
    """Where every input column goes. One row per column; nothing may be left without a destination."""
    dest = {c: [] for c in columns}
    rt = lambda d_, c: f" (routed: {'/'.join(d_['routed'][c][0])} amounts)" if c in d_.get("routed", {}) else ""
    for d, v in cfg["log_scale"].items():
        for c in v["columns"]:
            dest.setdefault(c, []).append(f"score: {d.replace('_', ' ')}{rt(v, c)}")
    for d, v in cfg["counts"].items():
        for c in v["columns"]:
            dest.setdefault(c, []).append(f"score: {d.replace('_', ' ')}")
    for d, v in cfg["checklists"].items():
        for it in v["items"]:
            for c in it.get("columns", []):
                dest.setdefault(c, []).append(f"score: {d.replace('_', ' ')} ({it['question']})")
    for c in cfg["timing"]["columns"]:
        dest.setdefault(c, []).append("score: timing (events)")
    for gk, g in cfg["groups"].items():
        for comp in g["components"]:
            for c in comp.get("columns", []) + [c for it in comp.get("items", []) for c in it["columns"]]:
                dest.setdefault(c, []).append(f"G{int(gk[1:]):02d} score: {comp['name']}{rt(comp, c)}")
    for c in text_cols:
        dest.setdefault(c, []).append("embeddings (text score)")
    for c, why in cfg.get("confidence_inputs", {}).items():
        dest.setdefault(c, []).append(why)
    for c, why in cfg.get("not_scored", {}).items():
        dest.setdefault(c, []).append("not scored: " + why)
    rows = []
    for c in columns:
        if c in (rd.ID_COL, rd.DONATION_COL):
            continue
        dd = dest.get(c, [])
        if not dd and c.endswith(("_source", "_sources")):
            dd = ["confidence: source tier and websites agreeing"]
        if not dd and c.endswith("evidence_date"):
            dd = ["confidence: recency"]
        if not dd and spec_types.get(c, "").startswith(("Year", "Date")):
            dd = ["confidence: recency (date of the facts in this group)"]
        g = rk.group_of_feature(c)
        rows.append(dict(column=c, group=g, data_type=spec_types.get(c, ""), goes_to=" | ".join(dict.fromkeys(dd)) or "UNASSIGNED",
                         scored=any("score:" in x and not x.startswith("not") for x in dd),
                         embedded=any(x.startswith("embeddings") for x in dd)))
    return pd.DataFrame(rows)


def score_all(people, raw_people, cfg=None):
    """Score everyone. Returns (scores DataFrame, breakdown DataFrame).
    Scores kept: the 74 parts (comp_*, the model's inputs), the 19 group averages and their confidence (group_*,
    conf_group_*), and the display-only IIT Madras affinity incl. past gifts. The breakdown has every step,
    including the detailed steps of the 10 instruction-set (★) scores."""
    cfg = route_text_numbers(cfg or load_config(), list(people.columns))
    set_text_rules(cfg)
    idx = SourceIndex(people.columns)
    rows, bds = [], []
    for i in range(len(people)):
        row = people.iloc[i]
        s, bd = score_person(row, raw_people.iloc[i], cfg, idx)
        gs, gbd = score_groups(row, cfg, idx, s, dim_bd=_dim_summary(bd))
        bd += gbd
        keep = {k: v for k, v in gs.items()}                                  # comp_* (74), group_*, conf_group_*
        keep["score_iitm_affinity_display"] = s.get("score_iitm_affinity_display")   # display only: incl. past IITM gifts
        rows.append({rd.ID_COL: row[rd.ID_COL], **keep})
        bds += bd
    out = pd.DataFrame(rows)
    out["scoring_version"] = cfg.get("version", "")
    bd = pd.DataFrame(bds)
    if len(bd):
        bd["points_or_score"] = bd["points_or_score"].map(lambda v: "" if v == "" or v is None else str(v))
        bd["converted"] = bd["converted"].astype(str)
    return out, bd


if __name__ == "__main__":
    print(__doc__.strip().splitlines()[0] if __doc__ else __name__)
    print("\nThis file is a library used by the others; it has nothing to run on its own.\n"
          "To get results run one of:\n"
          "  python train_model.py                 (whole pipeline on the test data, prints the results)\n"
          "  streamlit run app.py                  (the web page)\n"
          "  python test_scoring.py                (checks)")
