"""
READERS — turn what is written in a cell into a value
=====================================================
Money (₹ / Rs / crore / lakh / million / ranges), plain numbers, percentages, dates, lists of items,
"unknown" words, and the guards that stop dates, share prices and company names being read as values.
Also the shared settings (ID column, donation column, today, number of folds) and the data-type list.
"""
import datetime
import functools
import os
import re

import numpy as np
import pandas as pd


N_FOLDS = 5


# ---- input column settings -------------------------------------------------
ID_COL = "person_id"


# LABEL RULES
# If the people CSV has a donation column (DONATION_COL), the label is based on
# TOTAL MONEY DONATED; otherwise on the NUMBER OF PROJECTS backed (from donor_ids).
# The donation column is used ONLY for the label and is never given to the model.
DONATION_COL = "total_donated"          # change with --donation_col


DATE_RE = r"\d{4}-\d{2}(?:-\d{2})?"


# =============================================================================================
# MONEY: ONE unit table, ONE currency list, ONE amount pattern. Every money reader below uses them.
# =============================================================================================
UNIT = {"lakh crore": 1e12, "lakh crores": 1e12, "lac crore": 1e12, "lac crores": 1e12, "lakh cr": 1e12,   # ₹1.2 lakh crore
        "thousand crore": 1e10, "thousand crores": 1e10,                                                # ₹50 thousand crore
        "crore": 1e7, "crores": 1e7, "cr": 1e7,
        "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5, "l": 1e5,
        "million": 1e6, "mn": 1e6, "m": 1e6,
        "billion": 1e9, "bn": 1e9, "b": 1e9,
        "thousand": 1e3, "k": 1e3}
UNIT_NEEDS_CURRENCY = {"l", "m", "b", "k", "thousand"}   # money only after ₹ / Rs / INR / $ ("5L" could be litres,
                                                       # "Series B", "5k followers"); crore, lakh, million, billion,
                                                       # cr, mn, bn mean money on their own
CURRENCY = r"(?:₹|\brs\b\.?|\binr\b|\busd\b|\$)"
UNIT_ALT = "|".join(sorted((re.escape(u).replace("\\ ", r"\s*") for u in UNIT), key=len, reverse=True))   # longest first: lakh crore before lakh
COUNT_WORDS = re.compile(r"\s*(?:equity\s+)?(?:shares?|units?|users?|customers?|clients?|people|persons?|employees?|staff|"
                         r"members?|students?|subscribers?|downloads?|copies|views?|followers?|visitors?|"
                         r"beneficiar(?:y|ies)|families|households|farmers?|patients?|trees?|acres?|hectares?|"
                         r"tonnes?|litres?|options?|votes?|policies|accounts?|transactions?|orders?)\b", re.I)
AMOUNT_TOKEN = re.compile(rf"(?P<cur>{CURRENCY})?\s*(?P<num>-?(?:\d[\d,]*(?:\.\d+)?|\.\d+))"
                          rf"(?:\s*(?P<unit>(?:{UNIT_ALT}))(?![a-z]))?", re.I)
RANGE_SEP = re.compile(r"\s*(?:–|—|-|to)\s*", re.I)
AND_SEP = re.compile(r"\s*and\s*", re.I)                  # "between ₹5 crore and ₹10 crore" is one range
BETWEEN = re.compile(r"between\s*$", re.I)


def _token(m, inherit_currency=False):
    """One matched amount -> (value in ₹, has currency, unit used or None). A unit that needs a currency
    sign but has none is ignored ('5L' stays 5). The second end of a range inherits the first end's sign."""
    cur, unit = bool(m.group("cur")) or inherit_currency, re.sub(r"\s+", " ", (m.group("unit") or "").lower()) or None
    if unit in UNIT_NEEDS_CURRENCY and not cur:
        unit = None
    x = float(m.group("num").replace(",", "")) * (UNIT[unit] if unit else 1)
    return x, cur, unit


def scan_amounts(v, need_marker=True):
    """Every amount written in a text, left to right: a list of dicts {value, low, high, start, end}.
    A range ('₹5–10 lakh', '₹5 crore to ₹10 crore', '₹500k–1m') is ONE amount: value = geometric middle,
    and a unit written only once applies to both ends. With need_marker, a number counts as money only
    if it has a currency sign or a money unit not followed by a count word ('1.2 crore shares' is a count)."""
    if not isinstance(v, str):
        return []
    v = v.replace("−", "-")
    out, pos = [], 0
    while (m := AMOUNT_TOKEN.search(v, pos)):
        x, cur, unit = _token(m)
        end, low, high = m.end(), None, None
        sep = RANGE_SEP.match(v, end) or (BETWEEN.search(v[max(0, m.start() - 12):m.start()]) and AND_SEP.match(v, end))
        m2 = AMOUNT_TOKEN.match(v, sep.end()) if sep else None
        if m2 and not m2.group("num").startswith("-"):
            y, cur2, unit2 = _token(m2, inherit_currency=cur)
            if unit2 and not unit:                                   # "₹5–10 lakh": unit written once
                x *= UNIT[unit2]
            if unit or unit2 or cur or cur2:
                low, high, unit, cur, end = min(x, y), max(x, y), unit or unit2, cur or cur2, m2.end()
                x = range_middle(low, high)
        counted = unit and not cur and COUNT_WORDS.match(v, end)
        if (not need_marker) or ((cur or unit) and not counted):
            out.append(dict(value=x, low=low, high=high, start=m.start(), end=end))
        pos = max(end, m.start() + 1)
    return out


def range_middle(low, high):
    """Middle of a money range = GEOMETRIC middle, √(low × high) (Block B scoring instruction set, Part C).
    Money ranges are multiplicative: for ₹10–1,000 crore the plain average (₹505 crore) sits near the top,
    the geometric middle (₹100 crore) is the honest centre. Falls back to the plain average if a bound is
    zero or negative."""
    lo, hi = min(low, high), max(low, high)
    return float(np.sqrt(lo * hi)) if lo > 0 else (lo + hi) / 2


def parse_amount(v):
    """The amount at the START of a cell: '₹17,000 crore' -> 1.7e11, '₹4.6 lakh' -> 460000, '$13.5M' -> 13500000,
    '₹5 lacs' -> 500000, '₹30,000' -> 30000, '45%' -> 45, '₹5 crore – ₹15 crore' -> 8.66e7 (geometric middle).
    A plain number at the start is accepted (money columns hold plain numbers too). $ amounts are NOT
    converted to ₹ (the reports' INR columns are already in ₹)."""
    if not isinstance(v, str):
        return v
    found = scan_amounts(v.lstrip(), need_marker=False)
    return found[0]["value"] if found and found[0]["start"] == 0 else np.nan


def range_bounds(v):
    """(low, high) of the first money range written in a cell, else None."""
    r_ = next((a for a in scan_amounts(v) if a["low"] is not None), None)
    return (r_["low"], r_["high"]) if r_ else None


def number_cell(v):
    """One Numeric cell -> a number: '₹77.2 crore (FY2023)' -> 7.72e8, '5.1x' -> 5.1, '33%' -> 33."""
    if isinstance(v, (int, float, np.number)):
        return float(v)
    if not isinstance(v, str) or not v.strip():
        return np.nan
    found = scan_amounts(v)
    if found:
        x = parse_amount(v)
        return x if isinstance(x, float) and not np.isnan(x) else found[0]["value"]
    m = NUM_RE.search(v)
    return float(m.group(0).replace(",", "")) if m else np.nan


def latest_year_cell(v):
    """Any date / year cell -> latest year as a decimal year ('• Co (filed; 2019-02-16) <br> ...' -> 2019.1)."""
    if isinstance(v, (int, float, np.number)) and not pd.isna(v):
        return float(v) if 1900 <= v <= 2100 else np.nan
    if not isinstance(v, str):
        return np.nan
    return _latest_year_str(v)


@functools.lru_cache(maxsize=500_000)
def _latest_year_str(v):
    """Cached; reads YYYY-MM(-DD) directly (same result as pd.to_datetime, ~50× faster). Invalid dates are skipped."""
    best = None
    for s in re.findall(DATE_RE, v):
        try:
            d = datetime.date(int(s[:4]), int(s[5:7]), int(s[8:10]) if len(s) >= 10 else 1)
        except ValueError:
            continue
        best = d if best is None or d > best else best
    if best is not None:
        return best.year + (best.timetuple().tm_yday - 1) / 365
    ys = [int(y) for y in re.findall(r"\b(19[5-9]\d|20[0-4]\d)\b", v)]
    return float(max(ys)) if ys else np.nan


NOW = 2026.95            # "today" for recency


SKIP = ("_source", "_sources", "_evidence_date", "_url")


# ---------------------------------------------------------------------------------------------
# 1. SMALL HELPERS  (each turns one cell into a number)
# ---------------------------------------------------------------------------------------------
def items(v):
    """'• a <br> • b' -> ['a', 'b'];  plain text -> [text];  empty -> []"""
    if not isinstance(v, str) or not v.strip():
        return []
    v = re.sub(r"\s*<br\s*/?>\s*", " ", v)
    parts = [p.strip(" ;") for p in v.split("•") if p.strip(" ;")]
    return parts or [v.strip()]


def count(v):
    return len(items(v))


def amounts(v):
    """All money amounts written inside a cell -> list of ₹ numbers (a range counts once, as its geometric middle)."""
    if isinstance(v, (int, float, np.number)) and not pd.isna(v):
        return [float(v)]
    return [a["value"] for a in scan_amounts(v)]


def money(v):
    """A money cell ('₹351 crore', '₹5 – 15 crore') -> one number (range -> geometric middle)."""
    if isinstance(v, (int, float, np.number)):
        return float(v)
    x = parse_amount(v) if isinstance(v, str) else np.nan
    return x if isinstance(x, float) and not np.isnan(x) else (max(amounts(v)) if amounts(v) else np.nan)


UNKNOWN_RE = re.compile(r"insufficient|unknown|not (?:available|disclosed|found)|no data|\bn/?a\b", re.I)


SPEC_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "blockb_variable_types.csv")


NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


# ---------------------------------------------------------------------------------------------
# 1. SPEC
# ---------------------------------------------------------------------------------------------
def load_spec(path):
    if not path or not os.path.exists(path):
        print(f"  (no spec file at {path}: every column will use the automatic type check)")
        return {}
    s = pd.read_csv(path)
    return dict(zip(s.iloc[:, 0], s.iloc[:, 1]))


# ---------------------------------------------------------------------------------------------
# 2. CONVERTERS (one per spec type)
# ---------------------------------------------------------------------------------------------
def number(v):
    """'₹77.2 crore (FY2023)' -> 7.72e8 ; '5.1x' -> 5.1 ; '0.92' -> 0.92 ; '33%' -> 33"""
    if isinstance(v, (int, float, np.number)):
        return float(v)
    if not isinstance(v, str) or not v.strip():
        return np.nan
    v = strip_names(_strip_dates_prices(v))
    if scan_amounts(v):
        return money(v)
    v = strip_years(re.sub(r"\b(?:19|20)\d\d-\d{2}(?:-\d{2})?\b", " ", v))
    m = NUM_RE.search(v)
    return float(m.group(0).replace(",", "")) if m else np.nan


MONTHS = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"


DATE_WORDS = re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+{MONTHS},?\s+(?:19|20)\d\d\b|\b{MONTHS}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+(?:19|20)\d\d\b"
                        rf"|\b\d{{1,2}}[-/.]\d{{1,2}}[-/.](?:19|20)\d\d\b|\b\d{{1,2}}(?:st|nd|rd|th)\s+{MONTHS}\b", re.I)


NOT_MONEY = re.compile(r"face value(?: of)?\s*(?:₹|rs\.?|re\.?)\s?\d+(?:\.\d+)?(?:/-)?|\bre\.?\s?1/-|"
                       r"(?:issue price|price band|listed at|listing price|offer price|at a price of|priced at)(?: of)?\s*(?:₹|rs\.?)\s?[\d,.]+(?:\s*[-–]\s*[\d,.]+)?|"
                       r"(?:₹|rs\.?)\s?[\d,.]+(?:\s*[-–]\s*[\d,.]+)?\s*(?:per (?:equity )?share|/share|a share)", re.I)


YEAR_CONTEXT = re.compile(r"\b(?:since|in|from|by|until|till|to|as of|as at|during|year|FY|CY|AY)\s*'?(?:19|20)\d\d(?:[-–/]\d{2,4})?\b"
                          r"|\b(?:19|20)\d\d\s*(?:[-–]|to)\s*(?:present|now|current|today)\b", re.I)


UNIT_SUFFIX = rf"(?:x|{'|'.join(sorted((re.escape(u) for u in UNIT if u not in UNIT_NEEDS_CURRENCY), key=len, reverse=True))}|k|yrs?|years?|st|nd|rd|th)"


GLUED_LEFT = re.compile(r"\b[A-Za-z]+[\d.]*\d[A-Za-z\d]*\b")                          # Zee5, Network18, MP3


GLUED_RIGHT = re.compile(rf"\b\d[\d.]*(?!{UNIT_SUFFIX}\b)[A-Za-z][A-Za-z\d]*\b", re.I)   # 3M, 1mg, 5G (not 21yrs, 2.5cr, 4x)


SLASH_NUM = re.compile(r"\b\d+/\d+\b")                                                     # 24/7


def strip_names(v):
    """Digits that are part of a NAME are not quantities: '3M India', 'Network18', 'Zee5', '1mg', '24/7.ai'.
    A trailing m/b ('$5m', '₹2B') stays when the cell has a currency sign."""
    money = bool(re.search(CURRENCY, v, re.I))
    def right(m):
        tok = m.group(0)
        if money and re.fullmatch(rf"\d[\d.]*(?:{UNIT_ALT})", tok, re.I):     # '₹5L', '$1.2B', '₹500k' stay
            return tok
        return " "
    return GLUED_RIGHT.sub(right, GLUED_LEFT.sub(" ", SLASH_NUM.sub(" ", v)))


def strip_years(v):
    """'Since 2003', 'in 2019', 'FY2024', '2012–present' are dates, not quantities: remove before reading a number."""
    return YEAR_CONTEXT.sub(" ", v)


def _strip_dates_prices(v):
    """Remove dates written in words ('July 30, 2026', '6th August 2024', '31-03-2026') and amounts that are
    not money held or moved (face value ₹1, share / issue prices) before numbers are read."""
    years = [m.group(0) for m in DATE_WORDS.finditer(v)]
    v = DATE_WORDS.sub(lambda m: " " + (re.search(r"(?:19|20)\d\d", m.group(0)).group(0) if re.search(r"(?:19|20)\d\d", m.group(0)) else "") + " ", v)
    return NOT_MONEY.sub(" ", v)


def _free_text(series):
    """A 'Categorical' column that really holds sentences (long, mostly different values)."""
    vals = series.dropna().astype(str)
    return len(vals) > 0 and vals.str.len().mean() >= 40 and vals.nunique() / len(vals) > 0.5


if __name__ == "__main__":
    print(__doc__.strip().splitlines()[0] if __doc__ else __name__)
    print("\nThis file is a library used by the others; it has nothing to run on its own.\n"
          "To get results run one of:\n"
          "  python train_model.py                 (whole pipeline on the test data, prints the results)\n"
          "  streamlit run app.py                  (the web page)\n"
          "  python test_scoring.py                (checks)")
