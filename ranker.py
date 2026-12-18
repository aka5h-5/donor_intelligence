"""
RANKER — labels, leak guard, LambdaRank, test table, explanations
================================================================
Leak guard (removes gifts to IIT Madras), donation grades 0–4, LightGBM LambdaRank (5 seeds, monotone),
test table (Random / Wealth list / Our method), friendly scores and "why", and the 19 groups used
to add up the explanation per group and per dimension.
"""
import re

import numpy as np
import pandas as pd
from sklearn.metrics import ndcg_score

import lightgbm as lgb

import readers as rd

# The test table has three rows: random order, a wealth list (sort by net worth, no model) and our
# method, so you can see how much the model adds over the obvious approach.
WEALTH_COLS = ["personal_wealth_reported_networth", "personal_wealth_estimated_networth",
               "personal_wealth_triangulated_networth_midpoint", "personal_wealth_triangulated_networth_upper"]


DONOR_SEP = ";"


AMOUNT_STEPS = [1, 1_00_000, 10_00_000, 1_00_00_000]       # ₹0 -> 0, <₹1L -> 1, ₹1L–<₹10L -> 2, ₹10L–<₹1Cr -> 3,
                                                          # ₹1Cr+ -> 4   (grade = number of steps reached)


GRADE_CUTS = [(0, 0), (1, 1), (3, 2)]                   # 0 projects -> 0, 1 -> 1, 2–3 -> 2, 4+ -> 3


# LEAK GUARD: the label is money given to IIT Madras. Real reports mention those gifts in many places,
# not only the giving fields: "• Donor (Major donor to IIT Madras incl. Rs. 228 crore …)" in alumni
# engagement, "IIT Madras sold half of its gifted stake" in IPO events, "IITMSAT grant ₹1.5 crore" in
# family grants. Left in, the model would just read the answer. So before training:
#   1. in GIVING columns (name matches LEAK_COLUMNS): every bullet mentioning IIT Madras is removed
#   2. in ALL other columns: every bullet mentioning IIT Madras AND a gift word (LEAK_GIFT_WORDS) is removed
#   3. in columns ABOUT IIT Madras / university ties / recognition (LEAK_CONTEXT_COLUMNS): every bullet describing
#      an act of giving (LEAK_GIVING_ACTS) or a building named after someone is removed, even without the name
# Engagement without gifts (reunions, mentoring, guest lectures, awards) stays: it's a fair signal.
LEAK_GUARD = True


LEAK_COLUMNS = r"giving|donation|grant|philanthrop|support|csr|programmes|social_impact|sustainability|community"


LEAK_TERMS = r"IIT[\s-]*Madras|\bIITM\w*|IIT-M\b|Indian Institute of Technology,?\s*Madras|\bShaastra\b"


LEAK_ALUMNI_TERMS = r"alma mater|\balumn(?:us|a|i|ae)\b"     # in GIVING columns these mean IIT Madras too


                                                               # (everyone in the data is an IIT Madras alumnus)
# Columns that are ABOUT IIT Madras (or the person's university ties): here a gift word alone is enough,
# because "Donation of Rs. 5.5 crore for hostel renovation" doesn't repeat the institute's name.
LEAK_CONTEXT_COLUMNS = r"^(iitm_|academic_university_|public_recognition_|personal_cause|personal_speaking)"


LEAK_GIVING_ACTS = (r"donat|\bgift|endow|pledg|contributed|sponsored|\bfunded\b|philanthropic funds|"
                    r"giving back|give back|made possible by|alumni giving|alma mater")     # acts of giving (stricter, for IITM-context columns)


LEAK_NAMING = r"named (?:in|after|for)|in (?:his|her|their) honou?r|\b[A-Z][a-z]+ [A-Z][a-z]+ (?:Block|Hall|Building|Auditorium|Wing|Chair)\b"


LEAK_GIFT_WORDS = (r"donat|\bdonor|\bgift|endow|pledg|\bgrant|sponsor|contribut(?!ions to the community)|\bgiving\b|give back|"
                   r"scholarship|fellowship|\bchair\b|corpus|\bfunded\b|\bfunding\b|philanthrop|benefact|"
                   r"stake (sale|sold)|\bOFS\b|offer for sale|naming|named after")


def mask_leaks(people):
    """Remove bullets about gifts to IIT Madras (see LEAK GUARD above). Returns (people, bullets removed)."""
    if not LEAK_GUARD:
        return people, 0
    people, removed = people.copy(), 0
    for c in people.columns:
        if c in (rd.ID_COL, rd.DONATION_COL) or pd.api.types.is_numeric_dtype(people[c]):
            continue
        giving_col = bool(re.search(LEAK_COLUMNS, c))
        context_col = bool(re.search(LEAK_CONTEXT_COLUMNS, c))

        def leaks(item):
            gift = re.search(LEAK_GIFT_WORDS, item, re.I) or re.search(LEAK_NAMING, item)
            if context_col and (re.search(LEAK_GIVING_ACTS, item, re.I) or re.search(LEAK_NAMING, item)):
                return True                                    # about IIT Madras + an act of giving: enough
            if giving_col:
                return bool(re.search(LEAK_TERMS, item, re.I) or re.search(LEAK_ALUMNI_TERMS, item, re.I))
            return bool(re.search(LEAK_TERMS, item, re.I) and gift)

        def clean(v):
            nonlocal removed
            if not isinstance(v, str) or not (context_col or re.search(LEAK_TERMS, v, re.I)
                                              or (giving_col and re.search(LEAK_ALUMNI_TERMS, v, re.I))):
                return v
            items = [x for x in re.split(r"\s*(?:<br>\s*)?•\s*", v) if x.strip()]
            keep = [x for x in items if not leaks(x)]
            removed += len(items) - len(keep)
            if len(keep) == len(items):
                return v
            return " <br> ".join(f"• {x}" for x in keep) if keep else np.nan
        people[c] = people[c].map(clean)
    return people, removed


# ============================================================================
# 1. LABELS from the projects file
# ============================================================================
def make_labels(people, projects):
    """Returns (projects_backed, total_donated, grade, description).
    People CSV has DONATION_COL -> grade 0–len(AMOUNT_STEPS) from TOTAL AMOUNT (AMOUNT_STEPS).
    Otherwise                   -> grade 0–len(GRADE_CUTS) from NUMBER OF PROJECTS backed (GRADE_CUTS).
    Both come from scoring_config.yaml -> labels (settings.apply)."""
    if "donor_ids" in projects:
        n_backed, count_grade = labels_from_projects(people, projects)
    else:
        n_backed, count_grade = np.zeros(len(people), dtype=int), None
    if rd.DONATION_COL not in people:
        if count_grade is None:
            raise SystemExit(f"No '{rd.DONATION_COL}' column in people CSV and no donor_ids in projects CSV: "
                             "nothing to build labels from.")
        return n_backed, np.full(len(people), np.nan), count_grade, "number of projects backed"
    total = pd.to_numeric(people[rd.DONATION_COL], errors="coerce").fillna(0).to_numpy()
    grade = sum((total >= s).astype(int) for s in AMOUNT_STEPS)
    return n_backed, total, grade, f"total amount donated ('{rd.DONATION_COL}')"


def max_grade(by_amount=True):
    """The top donation grade: number of amount steps (or project-count cuts)."""
    return len(AMOUNT_STEPS) if by_amount else len(GRADE_CUTS)


def labels_from_projects(people, projects):
    backed = {}
    for d in projects["donor_ids"].fillna(""):
        for pid in filter(None, (x.strip() for x in str(d).split(DONOR_SEP))):
            backed[pid] = backed.get(pid, 0) + 1
    n = people[rd.ID_COL].map(backed).fillna(0).astype(int).to_numpy()
    grade = np.full(len(n), len(GRADE_CUTS))                 # more than the last cut -> the top grade
    for cut, g in reversed(GRADE_CUTS):
        grade[n <= cut] = g
    return n, grade


def _label(col, sec):
    """Field name without its group prefix, readable: 'family_wealth_trust_names' -> 'trust names'."""
    base = col[:-5] if col.endswith("_text") else col
    rest = base[len(sec) + 1:] if base.startswith(sec + "_") else base
    return rest.replace("_", " ") or base.replace("_", " ")


# ============================================================================
# 6. LAMBDARANK + CROSS-VALIDATION
# ============================================================================
PARAMS = dict(objective="lambdarank", n_estimators=400, learning_rate=0.05, num_leaves=10,
              min_child_samples=50, colsample_bytree=0.7, subsample=0.8, subsample_freq=1,
              reg_lambda=5.0, lambdarank_truncation_level=300, verbose=-1)


EARLY_STOP = False       # tested: early stopping on a 15% hold-out LOWERED NDCG (too few top


EARLY_STOP_ROUNDS = 50   # donors in the hold-out, so it stops too soon). Try True on big data.


N_SEEDS = 5              # train this many models with different random seeds and average them.


RANK_GROUP_SIZE = 300   # people are shuffled into random groups of about this size for training


# ---- explainability settings ----------------------------------------------
# MONOTONE: for these features a higher value can never LOWER a person's score.
# Patterns are matched against column names ("*" = any text).
MONOTONE_INCREASING = ["*_score", "score_*", "group_G*", "comp_G*", "col_*", "text_part_*", "project_fit_*"]


USE_MONOTONE = True


def monotone_vector(columns):
    from fnmatch import fnmatch
    return [1 if any(fnmatch(c, p) for p in MONOTONE_INCREASING) else 0 for c in columns]


def _group_sizes(n):
    """Split n shuffled rows into random groups of about RANK_GROUP_SIZE people.
    Each group is one ranking example; more, smaller groups = more examples to learn from."""
    return [len(a) for a in np.array_split(np.arange(n), max(1, round(n / RANK_GROUP_SIZE)))]


def fit_ranker(X, y, cat_cols=(), seed=0, monotone=None, extra=None):
    """Train LambdaRank.
    - extra: settings that override PARAMS (used by tuning)
    - early stopping: 15% of the given people are held back; trees stop being added
      when NDCG@100 on them stops improving
    - people are shuffled into random groups of ~RANK_GROUP_SIZE; LambdaRank learns the order
      inside each group (same "who ranks above whom" rule everywhere)"""
    monotone = USE_MONOTONE if monotone is None else monotone
    params = {**PARAMS, **(extra or {})}
    if monotone:
        params["monotone_constraints"] = monotone_vector(X.columns)
        params["monotone_constraints_method"] = "advanced"
    y = np.asarray(y)
    order = np.random.default_rng(seed).permutation(len(y))
    cats = list(cat_cols) or "auto"
    model = lgb.LGBMRanker(**params)
    if EARLY_STOP and len(y) >= 300:
        import warnings
        warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")
        n_val = int(len(y) * 0.15)
        va, tr = order[:n_val], order[n_val:]
        model.fit(X.iloc[tr], y[tr], group=_group_sizes(len(tr)), categorical_feature=cats,
                  eval_set=[(X.iloc[va], y[va])], eval_group=[_group_sizes(len(va))], eval_at=[100],
                  callbacks=[lgb.early_stopping(EARLY_STOP_ROUNDS, verbose=False)])
    else:
        model.fit(X.iloc[order], y[order], group=_group_sizes(len(y)), categorical_feature=cats)
    return model


class RankerEnsemble:
    """N_SEEDS LambdaRank models trained with different random seeds; their outputs are averaged.
    SHAP values average too, so 'Top reasons' and the score breakdown still add up exactly."""
    def __init__(self, models):
        self.models = models
        self.n_estimators = models[0].n_estimators
        self.best_iteration_ = None

    def predict(self, X, pred_contrib=False):
        return np.mean([m.predict(X, pred_contrib=pred_contrib) for m in self.models], axis=0)

    def feature_importance(self):
        return np.mean([m.booster_.feature_importance("gain") for m in self.models], axis=0)


def fit_ensemble(X, y, cat_cols=(), n_seeds=None, extra=None, **kw):
    n_seeds = N_SEEDS if n_seeds is None else n_seeds
    return RankerEnsemble([fit_ranker(X, y, cat_cols, seed=sd, extra={**(extra or {}), "random_state": sd}, **kw)
                           for sd in range(n_seeds)])


def cv_lambdarank(X, y, folds, cat_cols=(), **kw):
    oof = np.zeros(len(y))
    for k in range(rd.N_FOLDS):
        tr, te = folds != k, folds == k
        m = fit_ensemble(X[tr], y[tr], cat_cols, **kw)
        oof[te] = m.predict(X[te])
    return oof


NDCG_K = None   # None = automatic: 10% of a test fold, kept between NDCG_K_MIN and NDCG_K_MAX
NDCG_K_MIN, NDCG_K_MAX = 10, 100   # past ~100 the test looks deeper than any nurture list the team works


def metric_k(n_people):
    return NDCG_K or int(min(NDCG_K_MAX, max(NDCG_K_MIN, round(n_people / rd.N_FOLDS / 10))))


def ndcg_col(df):
    return next(c for c in df.columns if str(c).startswith("NDCG@"))


def baseline_rows(people, y, folds):
    """The two comparison rows of the test table (no model):
       Random order                    the floor any method must beat
       Wealth list: sort by net worth  largest of the WEALTH_COLS; people with none go last"""
    rows = []
    r = evaluate("Random order", y, np.random.default_rng(0).random(len(y)), folds)
    r["model settings"] = "no model"
    rows.append(r)
    have = [c for c in WEALTH_COLS if c in people.columns]
    if have:
        w = pd.concat([people[c].map(rd.number_cell) for c in have], axis=1).max(axis=1).to_numpy(dtype=float)
        r = evaluate("Wealth list: sort by net worth", y, np.nan_to_num(w, nan=-1.0), folds)
        r["model settings"] = "no model"
        rows.append(r)
    return rows


def evaluate(name, y, score, folds):
    K = metric_k(len(y))
    ndcg, rate = [], []
    for k in range(rd.N_FOLDS):
        m = folds == k
        yk, sk = y[m], score[m]
        top = np.argsort(-sk)[:K]
        ndcg.append(ndcg_score([yk], [sk], k=K))
        rate.append((yk[top] >= 1).mean())
    return {"model": name, f"NDCG@{K}": np.mean(ndcg),
            f"donor rate in top {K}": np.mean(rate)}


# ============================================================================
# 7. REASONS (LightGBM's built-in SHAP values)
# ============================================================================
def pretty(name):
    """One naming for every input, always starting with its group's full name (the same as in the charts):
    'comp_G04_networth' -> 'G04 Personal wealth: net worth'; 'text_part_G16_IIT_Madras_engagement' ->
    'G16 IIT Madras engagement: text'; 'group_G13' -> 'G13 Institutional giving: group average';
    'text_score' -> 'Text (overall score)'; 'text_sections_filled' -> 'Text: groups with text'."""
    import re as _re
    m = _re.match(r"^(comp|group|text_part)_G(\d\d)_?(.*)$", name)
    if m:
        kind, k, rest = m.group(1), int(m.group(2)), m.group(3)
        what = {"group": "group average", "text_part": "text"}.get(kind) or \
            rest.replace("_", " ").replace("networth", "net worth").strip()
        return f"{group_label(k)}: {what}"
    if name == "text_score":
        return TEXT_OVERALL
    if name == "text_sections_filled":
        return "Text: groups with text"
    if name.startswith("text_part_"):
        return f"{group_of_feature(name)}: text"
    if name.startswith(("col_", "score_")):
        return f"{group_of_feature(name)}: " + name.split("_", 1)[1].replace("_", " ")
    return name.replace("_", " ")


def reasons(model, X, k=3, text_parts=None):
    """Top-k features pushing each person UP. If text_score is one of them and the text was
    scored by groups, add the 2 groups that raised it most, e.g. text_score=0.91 (+1.20) [philanthropy, iitm_alumni]."""
    contrib = model.predict(X, pred_contrib=True)[:, :-1]
    cols = np.array(X.columns)
    out = []
    for n, (row, vals) in enumerate(zip(contrib, X.itertuples(index=False))):
        idx = [i for i in np.argsort(-row) if row[i] > 0][:k]
        bits = []
        for i in idx:
            b = f"{pretty(cols[i])} = {_fmt(vals[i])} (+{row[i]:.2f})"
            if cols[i] == "text_score" and text_parts is not None:
                top = text_parts.iloc[n].dropna().sort_values(ascending=False)
                top = top[top > 0].index[:2].tolist()
                if top:
                    b += f" [mostly {', '.join(group_of_feature('text_part_' + t) for t in top)}]"
            bits.append(b)
        out.append("; ".join(bits))
    return out


BANDS = {"very_high": 99, "high": 95, "medium": 80}   # percentile at or above which a band starts (scoring_config.yaml)


def friendly_scores(model, X):
    """Turn raw LambdaRank output into numbers people can read.
      score      = raw output minus the model's average (starting value),
                   so an average person = 0 and the score is just the sum of the pushes
      percentile = 0–100, share of alumni this person ranks above
      band       = Very high / High / Medium / Low
    Ranking is unchanged: everyone is shifted by the same amount."""
    raw = model.predict(X)
    base = float(model.predict(X.iloc[[0]], pred_contrib=True)[0][-1])   # same for everyone
    pct = pd.Series(raw).rank(pct=True).to_numpy() * 100
    band = np.select([pct >= BANDS["very_high"], pct >= BANDS["high"], pct >= BANDS["medium"]],
                     ["Very high", "High", "Medium"], "Low")
    return raw - base, np.round(pct, 1), band, base


def _fmt(v):
    if isinstance(v, float):
        return "missing" if np.isnan(v) else (f"{v:,.0f}" if abs(v) >= 100 else f"{v:.2f}")
    return str(v)


# ---------------------------------------------------------------------------------------------
# 2. WHICH COLUMNS BELONG TO WHICH OF THE 19 GROUPS  (by name prefix)
# ---------------------------------------------------------------------------------------------
GROUPS = {
    1: ("Compensation", ["financial_compensation"]),
    2: ("Company financial strength", ["current_employer", "owned_controlled", "company_financial", "company_operating"]),
    3: ("Company growth", ["company_growth", "company_funding"]),
    4: ("Personal wealth", ["personal_wealth"]),
    5: ("Ownership and control", ["other_company", "founder_company", "control_company"]),
    6: ("Family wealth network", ["family_wealth"]),
    7: ("Investments", ["personal_investment"]),
    8: ("Business network", ["business_network", "iit_madras_network"]),
    9: ("Leadership", ["executive_career", "executive_profile", "executive_advisory"]),
    10: ("Board roles", ["board_governance", "company_directorship"]),
    11: ("Industry associations", ["industry_association", "industry_leadership"]),
    12: ("University relationships", ["academic_university"]),
    13: ("Institutional giving", ["institutional_", "company_csr", "nonprofit_governance"]),
    14: ("Public visibility", ["public_recognition", "professional_visibility", "personal_speaking"]),
    15: ("Wealth and timing events", ["wealth_creation", "opportunity_timing", "founder_owner", "capital_market",
                                     "leadership_change", "employee_equity"]),
    16: ("IIT Madras engagement", ["iitm_alumni", "iitm_faculty", "iitm_family"]),
    17: ("Cause positions", ["personal_cause", "personal_social_media_cause", "personal_social_media_advocacy",
                             "personal_social_media_personal_positions", "personal_social_media_supported"]),
    18: ("Personal giving", ["personal_family"]),
    19: ("Social profiles", ["personal_social_media_profile", "personal_social_media_platforms",
                             "personal_social_media_evidence"]),
}


# Score by group: the model's pushes (SHAP) added up per group. They add up EXACTLY to the
# person's score, so they explain the rank (unlike percentiles, which only compare with other alumni).
GROUP_OVERRIDES = {"personal_social": 19, "personal_social_media_associations": 19, "personal_social_media_post_dates": 19, "personal_social_media_source": 19}        # text group "personal_social" covers both G17 and G19 columns


SCORE_GROUPS = {"networth": 4, "compensation": 1, "largest_gift": 18, "company_turnover": 2, "giving_history": 18,
                "board_roles": 10, "public_visibility": 14, "iitm_affinity": 16, "ownership": 5, "timing": 15}


LAI = {"Linkage (connection to IIT Madras)": [8, 12, 16],
       "Ability (capacity to give)": [1, 2, 3, 4, 5, 6, 7, 15],
       "Interest (inclination to give)": [13, 17, 18],
       "Access & standing": [9, 10, 11, 14, 19]}


TEXT_OVERALL = "Text (overall score)"


def group_label(k):
    return f"G{k:02d} {GROUPS[k][0]}"


def group_of_feature(name, rule_groups=None):
    """Which of the 19 groups a model column belongs to.
    Rule features: from build_features. Anything else (as-is columns, text_part_*, items_*, raw columns):
    by the Block B column prefix. text_score / text_sections_filled -> 'Text (overall score)'."""
    if rule_groups and name in rule_groups:
        return group_label(rule_groups[name])
    m = re.match(r"^(?:comp|group|col|conf_group|text_part)_G(\d\d)(?:_|$)", name)     # 74 scores / group averages: G number in the name
    if m:
        return group_label(int(m.group(1)))
    if name.startswith("col_"):                                  # one score per column: by the column's own prefix
        name = name[4:]
    m = re.match(r"^(?:score|conf)_(.+)$", name)                # 0–10 scores from scoring.py
    if m and m.group(1) in SCORE_GROUPS:
        return group_label(SCORE_GROUPS[m.group(1)])
    base = re.sub(r"^(text_part_|items_)", "", name).split("__")[0]
    if base in ("text_score", "text_sections_filled"):
        return TEXT_OVERALL
    if base in GROUP_OVERRIDES:
        return group_label(GROUP_OVERRIDES[base])
    hits = [k for k, (_, prefixes) in GROUPS.items()
            if any(base.startswith(p) or p.startswith(base + "_") for p in prefixes)]
    return group_label(hits[0]) if hits else "Other"


def push_table(model, X):
    """People x inputs: how much each input moved each person's score (SHAP). Rows add up exactly to the score."""
    return pd.DataFrame(model.predict(X, pred_contrib=True)[:, :-1], columns=X.columns, index=X.index)


# KIND OF INPUT: since text is scored in two ways, every group gets its push from two kinds of input:
#   numbers  its 0–10 scores (comp_G*): number columns AND amounts read out of its text columns
#   text     its text part (text_part_G*): what the text in that group MEANS (one logistic regression over all groups)
# text_score / text_sections_filled read all groups at once, so they stay a separate "Text (overall score)".
KIND_NUMBERS, KIND_TEXT, KIND_TEXT_ALL = "numbers", "text", "text overall"
KIND_COLORS = {KIND_NUMBERS: "#257de0", KIND_TEXT: "#f47230"}     # same two colours in every chart


def input_kind(name):
    if name.startswith("text_part_"):
        return KIND_TEXT
    if name in ("text_score", "text_sections_filled"):
        return KIND_TEXT_ALL
    return KIND_NUMBERS


def _group_order(cols):
    return [group_label(k) for k in GROUPS if group_label(k) in cols] + [c for c in (TEXT_OVERALL, "Other") if c in cols]


def group_pushes(model, X, rule_groups=None, P=None):
    """People x groups table of summed pushes (+ 'Text (overall score)', 'Other'). Rows add up to the score."""
    P = push_table(model, X) if P is None else P
    labels = [group_of_feature(c, rule_groups) for c in P.columns]
    out = P.T.groupby(labels).sum().T
    return out[_group_order(out.columns)]


def kind_pushes(P):
    """People x kinds (numbers / text / text overall): summed pushes. Rows add up to the score."""
    out = P.T.groupby([input_kind(c) for c in P.columns]).sum().T
    return out[[k for k in (KIND_NUMBERS, KIND_TEXT, KIND_TEXT_ALL) if k in out]]


def group_split(p, rule_groups=None):
    """One person's pushes (Series: input -> push) -> one row per group: numbers, text, total."""
    df = pd.DataFrame({"group": [group_of_feature(c, rule_groups) for c in p.index],
                       "kind": [input_kind(c) for c in p.index], "push": p.to_numpy()})
    df.loc[df.kind == KIND_TEXT_ALL, "kind"] = KIND_TEXT
    out = df.pivot_table(index="group", columns="kind", values="push", aggfunc="sum", fill_value=0.0)
    for k in (KIND_NUMBERS, KIND_TEXT):
        if k not in out:
            out[k] = 0.0
    out = out[[KIND_NUMBERS, KIND_TEXT]].reindex(_group_order(out.index))
    out["total"] = out.sum(axis=1)
    return out


def drivers(P, X, rule_groups=None, top_share=0.05):
    """The overall pattern, over everyone: what moves the ranking and what sets the top apart.
    Returns (by_input, by_group):
      by_input  one row per input: group, kind, average size of its push (mean |push|), average push for the
                top `top_share` of the list, share of people it pushed up, and direction (does a higher value go with
                a higher push: Spearman correlation of value and push, over people with a value)
      by_group  one row per group: average size of its push from numbers and from text, and their average push
                in the top `top_share` (what makes those people rank high)"""
    score = P.sum(axis=1)
    top = score >= score.quantile(1 - top_share)
    rows = []
    for c in P.columns:
        v, p = pd.to_numeric(X[c], errors="coerce"), P[c]
        known = v.notna()
        direction = (v[known].rank().corr(p[known].rank()) if known.sum() > 10 and v[known].nunique() > 1 else np.nan)
        rows.append(dict(input=c, name=pretty(c), group=group_of_feature(c, rule_groups), kind=input_kind(c),
                         avg_size=p.abs().mean(), avg_push_top=p[top].mean(), pushed_up=(p > 1e-9).mean(),
                         known=known.mean(), direction=direction))
    by_input = pd.DataFrame(rows).sort_values("avg_size", ascending=False).reset_index(drop=True)
    by_input["share"] = by_input["avg_size"] / by_input["avg_size"].sum()
    gk = by_input.assign(kind=by_input.kind.replace({KIND_TEXT_ALL: KIND_TEXT}))
    size = gk.pivot_table(index="group", columns="kind", values="avg_size", aggfunc="sum", fill_value=0.0)
    topp = gk.pivot_table(index="group", columns="kind", values="avg_push_top", aggfunc="sum", fill_value=0.0)
    by_group = pd.DataFrame(index=_group_order(size.index))
    for k in (KIND_NUMBERS, KIND_TEXT):
        by_group[f"size {k}"] = size.get(k, 0.0)
        by_group[f"top {k}"] = topp.get(k, 0.0)
    by_group = by_group.fillna(0.0)
    by_group["size total"] = by_group[f"size {KIND_NUMBERS}"] + by_group[f"size {KIND_TEXT}"]
    by_group["top total"] = by_group[f"top {KIND_NUMBERS}"] + by_group[f"top {KIND_TEXT}"]
    by_group["share"] = by_group["size total"] / by_group["size total"].sum()
    return by_input, by_group.rename_axis("group").reset_index()


def lai_pushes(gp):
    """Group pushes -> the 3 LAI dimensions (+ access & standing, text overall, other). Rows still add up to the score."""
    out = {}
    for name, ks in LAI.items():
        cols = [group_label(k) for k in ks if group_label(k) in gp]
        out[name] = gp[cols].sum(axis=1)
    for c in (TEXT_OVERALL, "Other"):
        if c in gp:
            out[c] = gp[c]
    return pd.DataFrame(out)


if __name__ == "__main__":
    print(__doc__.strip().splitlines()[0] if __doc__ else __name__)
    print("\nThis file is a library used by the others; it has nothing to run on its own.\n"
          "To get results run one of:\n"
          "  python train_model.py                 (whole pipeline on the test data, prints the results)\n"
          "  streamlit run app.py                  (the web page)\n"
          "  python test_scoring.py                (checks)")
