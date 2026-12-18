"""Layer 3: cross-block derived scores, per person.

From 'Decision_Variables_Master_with_BlockB_NetWorth_Queries_All_16_Groups (Final)_27 Query_03122026.xlsx',
sheet 'Layer 3_Cross block derived scores':

  Financial Capacity        30%   Influence               20%   Philanthropic Capacity 20%
  IITM Relationship Strength 15%  Opportunity Timing      15%   -> Overall Donor Opportunity Score

Each of the five is a weighted average of 0–10 items: mostly the group scores (group_G01..G18) that
scoring.py already works out. As everywhere else, an unknown item is left out and the weights of the known
items are spread over 100%. Confidence = weighted average of the items' confidence; evidence = items known.

DISPLAY ONLY: these scores are never model inputs. 'Donation history' is the donation grade, i.e. the thing
the model learns to predict, so feeding it back in would leak the answer.

Items that are not a group score (no such column in Block B, so worked out from what there is):
  donation history          donation grade ÷ top grade × 10
  event participation       IITM alumni engagement events (count)
  meeting / interactions    IITM faculty / department ties (count)
  volunteer / mentor / adv. IITM engagement items that say mentor, volunteer, advisor, judge, speaker…
  alumni recognition / roles IITM engagement items that say award, president, representative, organiser…
  email / campaign response not in Block B: always unknown
  career progression        executive_career_progression (as the sheet says): each role's title -> level 0–10;
                            70% the level reached now + 30% how far up the ladder they climbed from their first
                            role. No roles written -> G09 Leadership group score as a stand-in.
Opportunity Timing is multiplied by the age-of-signal multiplier of the newest timing event
(<3 months 1, 3–6 m 0.95, 6–12 m 0.9, 1–2 y 0.8, 2–5 y 0.75, >5 y 0.7).

Per score, as in the sheet's columns: Score 0–10 · Confidence 0–1 (weighted confidence of the known items) ·
Evidence count (items known) · Recency 0–1 (weighted recency of the items with a date: ≤1 year 1.0, ≤3 years 0.7,
older 0.4, the same table as the scoring confidence) · Age of signal multiplier (Opportunity Timing only).

Every weight and number here is a default: scoring_config.yaml -> layer3 (editable in the app, ⚙️ Settings).
"""
import re

import numpy as np
import pandas as pd

import ranker as rk
import readers as rd

G = lambda n: f"group_G{n:02d}"                                     # noqa: E731

# item -> weight, as in the sheet. Keys are column names in the scores table, or one of the ITEM_* below.
ITEM_DONATION, ITEM_EVENTS, ITEM_MEETINGS = "donation history", "event participation", "meeting / interactions"
ITEM_EMAIL, ITEM_VOLUNTEER, ITEM_RECOGNITION = "email / campaign response", "volunteer / mentor / advisory", \
    "alumni recognition / institutional roles"
ITEM_CAREER = "career progression"

# All the numbers below are DEFAULTS: scoring_config.yaml -> layer3 replaces them (settings.apply -> configure).
SCORES = {
    "Financial Capacity": {G(1): .30, G(4): .40, G(5): .15, G(6): .05, G(7): .10},
    "Influence": {G(8): .15, G(9): .25, G(10): .20, G(11): .20, G(12): .10, G(14): .10},
    "Philanthropic Capacity": {G(1): .35, G(6): .15, G(13): .20, G(18): .25, G(14): .05},
    "IITM Relationship Strength": {G(16): .30, ITEM_DONATION: .20, ITEM_EVENTS: .10, ITEM_MEETINGS: .10,
                                   ITEM_EMAIL: .10, ITEM_VOLUNTEER: .10, ITEM_RECOGNITION: .10},
    "Opportunity Timing": {G(15): .55, G(16): .10, ITEM_DONATION: .10, ITEM_EVENTS: .05, ITEM_CAREER: .20},
}
OVERALL = {"Financial Capacity": .30, "Influence": .20, "Philanthropic Capacity": .20,
           "IITM Relationship Strength": .15, "Opportunity Timing": .15}
COUNT_CURVE = {0: 0.0, 1: 5.0, 2: 6.5, 3: 8.0, 4: 9.0}   # number of items -> 0–10 (more than the last -> the last)
DONATION_SCALE = 10.0          # top donation grade -> this score (grade ÷ top grade × DONATION_SCALE)
DERIVED_CONFIDENCE = 0.6       # confidence of an item worked out from counts (donation history: 1.0)
UNKNOWN_CONFIDENCE = 0.5       # confidence used when a known group score has no confidence
AGE_OLDER = 0.7                # multiplier when the newest timing event is older than the last AGE_MULTIPLIER row
TIMING_SCORE = "Opportunity Timing"     # the score multiplied by the age-of-signal multiplier
# short names used in scoring_config.yaml -> layer3 for the items that are not a group score
ITEM_KEYS = {"donation_history": ITEM_DONATION, "event_participation": ITEM_EVENTS,
             "meetings_interactions": ITEM_MEETINGS, "email_campaign_response": ITEM_EMAIL,
             "volunteer_mentor_advisory": ITEM_VOLUNTEER, "alumni_recognition_roles": ITEM_RECOGNITION,
             "career_progression": ITEM_CAREER}
OVERALL_NAME = "Overall Donor Opportunity"

GROUP_NAMES = {G(k): rk.group_label(k) for k in rk.GROUPS}      # 'group_G04' -> 'G04 Personal wealth'

ENGAGE = ["iitm_alumni_engagement_activities", "iitm_alumni_engagement_roles", "iitm_alumni_engagement_events"]
EVENTS = ["iitm_alumni_engagement_events"]
TIES = ["iitm_faculty_department_ties_relationships", "iitm_faculty_department_ties_activities"]
VOLUNTEER_RE = r"mentor|volunteer|advis|judge|speaker|guest lect|coach|panel|jury|review"
RECOGNITION_RE = r"award|honou?r|distinguished|president|secretary|chair|board|council|trustee|governor|" \
                 r"representative|organi[sz]|coordinator|convenor|convener|founder|lead"
AGE_MULTIPLIER = [(0.25, 1.0), (0.5, 0.95), (1.0, 0.9), (2.0, 0.8), (5.0, 0.75)]     # (years up to, multiplier)
RECENCY = [(1.0, 1.0), (3.0, 0.7), (999.0, 0.4)]     # (years old up to, recency 0–1): scoring_config confidence.recency

# career progression: title -> level 0–10, first match wins (top to bottom); scoring_config.yaml layer3.career_progression
CAREER_COL, CAREER_DATE_COL = "executive_career_progression", "executive_career_progression_evidence_date"
CAREER_LEVELS = [(8, r"senior vice president|executive vice president|\b[se]vp\b"),
                 (7, r"vice president|\bvp\b"),
                 (10, r"chief|\bc[a-z]o\b|cxo|founder|chair|managing director|president|owner"),
                 (5, r"associate director|general manager|principal"),
                 (6, r"director|head\b|head of|partner"),
                 (4, r"senior manager|\blead\b|lead "),
                 (3, r"manager|senior"),
                 (2, r"consultant|engineer|scientist|analyst|associate|developer|officer|executive|specialist"),
                 (1, r"intern|trainee|junior|apprentice")]
CAREER_REACHED, CAREER_CLIMB = 0.7, 0.3      # score = 0.7 × level now + 0.3 × share of the ladder climbed × 10
ROLE_RE = re.compile(r"\(([^()]+?)\s+at\s+([^()]*)\)", re.I)                  # "(Title at Company; ₹0; 2003–2009)"
START_RE = re.compile(r"((?:19|20)\d\d)\s*[–-]\s*(?:(?:19|20)\d\d|current|present|now)", re.I)
# date columns behind the items that are not a group score (for recency)
ITEM_DATES = {ITEM_EVENTS: ["iitm_alumni_engagement_dates", "iitm_alumni_engagement_evidence_date"],
              ITEM_MEETINGS: ["iitm_faculty_department_ties_dates", "iitm_faculty_department_ties_evidence_date"],
              ITEM_VOLUNTEER: ["iitm_alumni_engagement_dates", "iitm_alumni_engagement_evidence_date"],
              ITEM_RECOGNITION: ["iitm_alumni_engagement_dates", "iitm_alumni_engagement_evidence_date"],
              ITEM_CAREER: [CAREER_DATE_COL]}


def _item(key):
    """'G01' -> 'group_G01', 'donation_history' -> 'donation history'; anything else is kept."""
    k = str(key)
    if k.upper().startswith("G") and k[1:].isdigit():
        return G(int(k[1:]))
    return ITEM_KEYS.get(k, k)


def configure(c):
    """Take the Layer 3 numbers from scoring_config.yaml -> layer3 (called by settings.apply)."""
    global SCORES, OVERALL, COUNT_CURVE, DONATION_SCALE, DERIVED_CONFIDENCE, UNKNOWN_CONFIDENCE, AGE_MULTIPLIER, AGE_OLDER
    global RECENCY, CAREER_LEVELS, CAREER_REACHED, CAREER_CLIMB
    if c.get("scores"):
        SCORES = {name: {_item(k): float(w) for k, w in items.items()} for name, items in c["scores"].items()}
    if c.get("overall"):
        OVERALL = {name: float(w) for name, w in c["overall"].items() if name in SCORES}
    if c.get("count_curve"):
        COUNT_CURVE = {int(k): float(v) for k, v in c["count_curve"].items()}
    DONATION_SCALE = float(c.get("donation_scale", DONATION_SCALE))
    DERIVED_CONFIDENCE = float(c.get("derived_item_confidence", DERIVED_CONFIDENCE))
    UNKNOWN_CONFIDENCE = float(c.get("unknown_confidence", UNKNOWN_CONFIDENCE))
    if c.get("age_multiplier"):
        AGE_MULTIPLIER = sorted((float(a), float(m)) for a, m in c["age_multiplier"])
    AGE_OLDER = float(c.get("age_multiplier_older", AGE_OLDER))
    if c.get("recency"):                                   # passed in from confidence.recency by settings.apply
        RECENCY = [(float(r["max_years"]), float(r["value"])) for r in c["recency"]]
    cp = c.get("career_progression") or {}
    if cp.get("levels"):
        CAREER_LEVELS = [(float(r["level"]), str(r["match"])) for r in cp["levels"]]
    CAREER_REACHED = float(cp.get("reached", CAREER_REACHED))
    CAREER_CLIMB = float(cp.get("climb", CAREER_CLIMB))
YEAR_RE = re.compile(r"·\s*(\d{4}(?:\.\d)?)")


def _filled(v):
    return v is not None and not (isinstance(v, float) and np.isnan(v)) and str(v).strip() not in ("", "nan")


def _items(row, cols, match=None):
    out = []
    for c in cols:
        if c in row and _filled(row[c]):
            for it in rd.items(str(row[c])):
                if rd.UNKNOWN_RE.search(it) or (match and not re.search(match, it, re.I)):
                    continue
                key = re.split(r"\s*\(", it, 1)[0].strip().lower() + "|" + it.lower()
                if key not in out:
                    out.append(key)
    return out


def _count_score(n):
    """Number of items -> 0–10 by COUNT_CURVE (the first ones matter most); more than the last step -> the last."""
    n = min(int(n), max(COUNT_CURVE))
    return COUNT_CURVE[max(k for k in COUNT_CURVE if k <= n)]


def age_multiplier(age_years):
    if age_years is None or np.isnan(age_years):
        return None
    return next((m for up_to, m in AGE_MULTIPLIER if age_years <= up_to), AGE_OLDER)


def recency(year, now=rd.NOW):
    """Year of the newest fact -> 0–1 (None if no date)."""
    if year is None or (isinstance(year, float) and np.isnan(year)):
        return None
    age = max(now - float(year), 0)
    return next((v for up_to, v in RECENCY if age <= up_to), RECENCY[-1][1])


def _newest(prow, cols):
    ys = [rd.latest_year_cell(prow[c]) for c in cols if c in prow and _filled(prow[c])]
    ys = [y for y in ys if not np.isnan(y) and y <= rd.NOW + 0.1]
    return max(ys) if ys else None


def career_level(title):
    t = str(title).lower()
    return next((lv for lv, rx in CAREER_LEVELS if re.search(rx, t)), None)


def career_progression(prow):
    """executive_career_progression -> (score 0–10 or None, how). Roles in order of start year (else as written)."""
    v = prow.get(CAREER_COL) if hasattr(prow, "get") else None
    if not _filled(v):
        return None, "no career progression written"
    roles = []
    for i, part in enumerate(re.split(r"\s*<br\s*/?>\s*|\s*•\s*|\n", str(v))):
        m = ROLE_RE.search(part)                       # "• Co (Title at Co; 2003–2009)"
        title, rest = (m.group(1), m.group(2)) if m else \
            (part.split(" at ", 1) if re.search(r"\sat\s", part) else (part, ""))   # "Title at Co"
        lv = career_level(title) if str(title).strip() else None
        y = START_RE.search(rest) or START_RE.search(part)
        if lv is not None:
            roles.append((int(y.group(1)) if y else 9999, i, str(title).strip(), lv))
    if not roles:
        return None, "career progression written, but no job title recognised"
    roles.sort()
    (_, _, t0, l0), (_, _, t1, l1) = roles[0], roles[-1]
    if len(roles) == 1:
        return float(l1), f"1 role: {t1} (level {l1:g}) = {l1:g}"
    climb = (10.0 if l1 >= 10 else 0.0) if l0 >= 10 else min(max((l1 - l0) / (10 - l0), 0), 1) * 10
    sc = round(CAREER_REACHED * l1 + CAREER_CLIMB * climb, 2)
    return sc, (f"{len(roles)} roles: {t0} (level {l0:g}) → now {t1} (level {l1:g}); "
                f"{CAREER_REACHED:g}×{l1:g} + {CAREER_CLIMB:g}×climb {climb:.1f} = {sc:g}")


def newest_timing_year(breakdown):
    """person_id -> year of their newest dated timing event (from scoring.py's breakdown)."""
    if breakdown is None or not len(breakdown):
        return {}
    t = breakdown[(breakdown["dimension"] == "timing") & (breakdown["item"] != "TOTAL")]
    years = t["converted"].astype(str).str.extract(YEAR_RE)[0].astype(float)
    return years.groupby(t[rd.ID_COL]).max().to_dict()


def _engagement_items(prow):
    """The IITM items that are not a group score, each (score 0–10 or None, how)."""
    has_engage = any(c in prow and _filled(prow[c]) for c in ENGAGE)
    ev = _items(prow, EVENTS)
    ties = _items(prow, TIES)
    vol = _items(prow, ENGAGE, VOLUNTEER_RE)
    rec = _items(prow, ENGAGE, RECOGNITION_RE)
    out = {
        ITEM_EVENTS: (_count_score(len(ev)), f"{len(ev)} IITM engagement event(s)") if ev or has_engage
        else (None, "no IITM engagement recorded"),
        ITEM_MEETINGS: (_count_score(len(ties)), f"{len(ties)} faculty / department tie(s)") if ties
        else (None, "no faculty / department ties recorded"),
        ITEM_VOLUNTEER: (_count_score(len(vol)), f"{len(vol)} mentor / volunteer / advisory item(s)") if has_engage
        else (None, "no IITM engagement recorded"),
        ITEM_RECOGNITION: (_count_score(len(rec)), f"{len(rec)} recognition / institutional role item(s)") if has_engage
        else (None, "no IITM engagement recorded"),
        ITEM_EMAIL: (None, "not in Block B data"),
    }
    return out


def compute(scores, people, ranked, breakdown=None, now=rd.NOW):
    """Returns (table, detail).
    table:  one row per person: each Layer 3 score, its confidence and evidence, and the overall score.
    detail: one row per person × score × item: item score, weight, weight used, how it was worked out."""
    sc = scores.set_index(rd.ID_COL)
    pp = people.set_index(rd.ID_COL) if people is not None and rd.ID_COL in people else pd.DataFrame()
    grade = ranked.set_index(rd.ID_COL)["label"]
    by_amount = "total_donated" in ranked and ranked["total_donated"].notna().any()
    top = rk.max_grade(by_amount) or 1
    newest = newest_timing_year(breakdown)
    rows, detail = [], []
    for pid in ranked[rd.ID_COL]:
        srow = sc.loc[pid] if pid in sc.index else pd.Series(dtype=float)
        prow = pp.loc[pid] if pid in pp.index else pd.Series(dtype=object)
        extra = _engagement_items(prow)
        g = grade.get(pid)
        extra[ITEM_DONATION] = (min(float(g), top) / top * DONATION_SCALE,
                                f"donation grade {int(g)} of {top} → {min(float(g), top) / top * DONATION_SCALE:.1f}") if pd.notna(g) \
            else (None, "no donation grade")
        extra[ITEM_CAREER] = career_progression(prow)
        car_from_col = extra[ITEM_CAREER][0] is not None
        if not car_from_col:
            car = srow.get(G(9))
            extra[ITEM_CAREER] = (float(car), extra[ITEM_CAREER][1] + "; stand-in: G09 Leadership score") \
                if pd.notna(car) else (None, extra[ITEM_CAREER][1] + "; G09 Leadership unknown")
        item_year = {k: _newest(prow, cols) for k, cols in ITEM_DATES.items()}
        if not car_from_col:
            item_year[ITEM_CAREER] = srow.get(f"year_{G(9)}")
        out = {rd.ID_COL: pid}
        for name, weights in SCORES.items():
            known_w = num = conf_num = rec_num = rec_w = 0.0
            n_known = 0
            rows_ = []
            for item, w in weights.items():
                if item.startswith("group_"):
                    v = srow.get(item)
                    v = float(v) if pd.notna(v) else None
                    cf = srow.get("conf_" + item)
                    cf = float(cf) if pd.notna(cf) else None
                    how = GROUP_NAMES.get(item, item) + (" score" if v is not None else ": unknown")
                    label = GROUP_NAMES.get(item, item)
                    yr = srow.get("year_" + item)
                else:
                    v, how = extra.get(item, (None, "no such item"))
                    cf, label = (1.0 if item == ITEM_DONATION else DERIVED_CONFIDENCE) if v is not None else None, item
                    yr = item_year.get(item)
                rc = recency(float(yr)) if v is not None and yr is not None and pd.notna(yr) else None
                if v is not None:
                    known_w += w
                    num += w * v
                    conf_num += w * (cf if cf is not None else UNKNOWN_CONFIDENCE)
                    n_known += 1
                    if rc is not None:
                        rec_num, rec_w = rec_num + w * rc, rec_w + w
                rows_.append({rd.ID_COL: pid, "score": name, "item": label, "item score": v, "weight": w,
                              "confidence": cf if v is not None else None, "recency": rc, "how": how})
            s = num / known_w if known_w else None
            for r_ in rows_:                                   # weight spread over the known items; item × weight
                r_["weight used"] = r_["weight"] / known_w if r_["item score"] is not None else 0.0
                r_["adds"] = round(r_["item score"] * r_["weight used"], 3) if r_["item score"] is not None else None
            mult = None
            if name == TIMING_SCORE and s is not None:
                y = newest.get(pid)
                mult = age_multiplier(now - y) if y is not None and not np.isnan(y) else None
                if mult is not None:
                    rows_.append({rd.ID_COL: pid, "score": name, "item": "× age of signal multiplier",
                                  "item score": None, "weight": None, "confidence": None, "recency": None,
                                  "how": f"newest timing event {now - y:.1f} years ago → × {mult:g}",
                                  "weight used": None, "adds": round(s * mult - s, 3)})
                    s *= mult
            detail += rows_
            out[name] = round(s, 2) if s is not None else None
            out[f"{name} confidence"] = round(conf_num / known_w, 2) if known_w else None
            out[f"{name} evidence"] = n_known
            out[f"{name} recency"] = round(rec_num / rec_w, 2) if rec_w else None
            if name == TIMING_SCORE:
                out["age of signal multiplier"] = mult
        known = {k: w for k, w in OVERALL.items() if out.get(k) is not None}
        tot = sum(known.values())
        out[OVERALL_NAME] = round(sum(out[k] * w for k, w in known.items()) / tot, 2) if tot else None
        rows.append(out)
    return pd.DataFrame(rows), pd.DataFrame(detail)
