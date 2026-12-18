"""
Donor Intelligence — frontend (Streamlit)

  pip install streamlit lightgbm scikit-learn pandas numpy
  streamlit run app.py

Needs in the same folder: readers.py, scoring.py, scoring_config.yaml, text_model.py, ranker.py,
prepare_features.py, train_model.py and blockb_variable_types.csv (Block B column types).
"""

import hashlib
import io
import os
import re
import sys

from streamlit.runtime import exists as _streamlit_running

if not _streamlit_running():
    print("\nThis is a Streamlit app. Start it with:\n\n    streamlit run app.py\n\n"
          "or, if 'streamlit' is not recognized:\n\n    python -m streamlit run app.py\n")
    sys.exit(0)

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import layer3 as l3
import prepare_features as pf
import ranker as rk
import readers as rd
import scoring as sc
import settings
import text_model as tm
import train_model as trm

SPEC_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "blockb_variable_types.csv")

st.set_page_config(page_title="Donor Intelligence", page_icon="🎓", layout="wide")
settings.apply(settings.load_config())          # grades, bands, Layer 3 from scoring_config.yaml (+ the app's changes)
TOP_NAME = f"Top {100 - rk.BANDS['high']:g}%"       # the 'High' band and above


# ============================================================================
# PIPELINE (cached: re-runs only when the input files or settings change)
# ============================================================================
_LOG = [lambda *a: None]          # set to the progress box while a build runs


@st.cache_resource(show_spinner=False)
def _built():
    """Results already built, by inputs + settings. A plain dict, not a cached function: the build writes
    progress lines into the page, and Streamlit can't replay those on a cache hit (CacheReplayClosureError)."""
    return {}


def run_pipeline(people_bytes, projects_bytes, embedder, id_col="person_id", donation_col="total_donated"):
    """Stage 1 + stage 2, the same as the command-line scripts. Built once per inputs + settings."""
    rd.ID_COL, rd.DONATION_COL, rk.USE_MONOTONE = id_col, donation_col, True
    key = (hashlib.sha256(people_bytes).hexdigest(), hashlib.sha256(projects_bytes).hexdigest(),
           embedder, id_col, donation_col, settings.fingerprint("model"))
    store = _built()
    if key not in store:
        people = pd.read_csv(io.BytesIO(people_bytes))
        projects = pd.read_csv(io.BytesIO(projects_bytes))
        r = trm.run(people.copy(), projects, SPEC_PATH, embedder, log=lambda *a: _LOG[0](*a))
        r.update(people=people, projects=projects, settings_fp=settings.fingerprint("model"),
                 display_fp=settings.fingerprint("display"))
        store[key] = r
    return store[key]


def pitch_list(res, title, description, pool, fit_weight, top):
    """Fit of the top `pool` people to a NEW project: best match between the project text and one of
    each person's text chunks. Mixed with the nurture score; the matching sentence is worked out only
    for the `top` people shown (fast)."""
    enc = res["encoder"]
    vec = enc.encode([f"{title}. {description}"])[0]
    p = res["ranked"].head(pool).copy()
    use_chunks = getattr(enc, "chunk_vecs", None) is not None
    if use_chunks:
        fit, _ = tm.match_text(enc, p[rd.ID_COL].tolist(), vec, evidence_for=[])
    else:                                                            # fallback: averaged profiles
        pos = {pid: i for i, pid in enumerate(res["ids"])}
        idx = p[rd.ID_COL].map(pos).to_numpy()
        fit = res["profiles"][idx] @ vec
        fit[~res["has_profile"][idx]] = np.nan
    p["project_fit"] = fit
    p["pitch_score"] = ((1 - fit_weight) * p["score"].rank(pct=True)
                        + fit_weight * p["project_fit"].rank(pct=True).fillna(0))
    p = p.sort_values("pitch_score", ascending=False).head(top)
    # why they fit: the 3 profile items closest to the project, each from a different field (only for people shown)
    prof, tcols = res.get("profile"), res.get("text_cols")
    if prof is not None and tcols:
        rows_ = prof.set_index(rd.ID_COL)
        matches = [tm.explain_fit(enc, rows_.loc[pid], tcols, vec) if pid in rows_.index else [] for pid in p[rd.ID_COL]]
    else:
        matches = [[] for _ in range(len(p))]
    p["matches"] = matches
    p["matches_in"] = [", ".join(dict.fromkeys(m["group"] for m in ms)) for ms in matches]
    p["evidence"] = [" | ".join(f"{m['group'][:3]} {m['field']}: {m['text']}" for m in ms) for ms in matches]
    return p


def complete(res):
    """Fill in what older results (built before the numbers / text split) don't have yet."""
    if "pushes" not in res:
        res["pushes"] = rk.push_table(res["model"], res["X"])
        res["drivers"], res["drivers_by_group"] = rk.drivers(res["pushes"], res["X"], res.get("group_of"))
    if "group_pushes_all" not in res:
        res["group_pushes_all"] = rk.group_pushes(res["model"], res["X"], res.get("group_of"), P=res["pushes"])
    if "from_numbers" not in res["ranked"]:
        K = rk.kind_pushes(res["pushes"]).reindex(columns=[rk.KIND_NUMBERS, rk.KIND_TEXT, rk.KIND_TEXT_ALL], fill_value=0.0)
        k = pd.DataFrame({rd.ID_COL: res["ids"], "from_numbers": K[rk.KIND_NUMBERS].round(2).to_numpy(),
                          "from_text": (K[rk.KIND_TEXT] + K[rk.KIND_TEXT_ALL]).round(2).to_numpy(),
                          "top_group": res["group_pushes_all"].idxmax(axis=1).to_numpy()})
        res["ranked"] = res["ranked"].merge(k, on=rd.ID_COL, how="left")
    if "layer3" not in res:
        prof = res.get("profile") if res.get("profile") is not None else res["people"]
        res["layer3"], res["layer3_detail"] = l3.compute(res["scores"], prof, res["ranked"], res.get("breakdown"))
    if l3.OVERALL_NAME not in res["ranked"]:
        res["ranked"] = res["ranked"].merge(res["layer3"][[rd.ID_COL, l3.OVERALL_NAME]], on=rd.ID_COL, how="left")
    if res.get("display_fp") != settings.fingerprint("display"):
        refresh_display(res)
    return res


def refresh_display(res):
    """Layer 3 scores and likelihood bands from the current settings, without rebuilding the model."""
    raw = pd.Series(res["pushes"].sum(axis=1).to_numpy(), index=res["ids"])       # = model output − average
    pct = res["ranked"][rd.ID_COL].map(raw.rank(pct=True) * 100).to_numpy()
    B = rk.BANDS
    res["ranked"]["band"] = np.select([pct >= B["very_high"], pct >= B["high"], pct >= B["medium"]],
                                      ["Very high", "High", "Medium"], "Low")
    prof = res.get("profile") if res.get("profile") is not None else res["people"]
    res["layer3"], res["layer3_detail"] = l3.compute(res["scores"], prof, res["ranked"], res.get("breakdown"))
    res["ranked"] = res["ranked"].drop(columns=[l3.OVERALL_NAME], errors="ignore").merge(
        res["layer3"][[rd.ID_COL, l3.OVERALL_NAME]], on=rd.ID_COL, how="left")
    res["display_fp"] = settings.fingerprint("display")


def top5_mask(res):
    """True for the top of the nurture list (band High and above), in the order of res['ids'] (the model table)."""
    top = set(res["ranked"].loc[res["ranked"]["percentile"] >= rk.BANDS["high"], rd.ID_COL])
    return np.array([i in top for i in res["ids"]])


def reasons_chart(p, top=10):
    """One person's biggest SHAP values (pushes), up and down, coloured numbers / text."""
    d = p[p != 0].sort_values(key=abs, ascending=False).head(top)
    df = pd.DataFrame({"input": [rk.pretty(c) for c in d.index], "push": d.to_numpy(),
                       "kind": [rk.KIND_NUMBERS if rk.input_kind(c) == rk.KIND_NUMBERS else rk.KIND_TEXT
                                for c in d.index]})
    return alt.Chart(df).mark_bar().encode(
        x=alt.X("push:Q", title="push (SHAP value)"),
        y=alt.Y("input:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
        color=alt.Color("kind:N", scale=alt.Scale(domain=[rk.KIND_NUMBERS, rk.KIND_TEXT],
                                                  range=[rk.KIND_COLORS[rk.KIND_NUMBERS], rk.KIND_COLORS[rk.KIND_TEXT]]),
                        legend=alt.Legend(title=None, orient="bottom")),
        tooltip=["input", alt.Tooltip("push:Q", format="+.3f"), "kind"]).properties(height=32 * len(df) + 40)


def kind_bar(df, x):
    """Horizontal bars, numbers (blue) and text (orange) stacked, in the order of `df`."""
    data = df[[x, rk.KIND_NUMBERS, rk.KIND_TEXT]]
    try:
        st.bar_chart(data, x=x, y=[rk.KIND_NUMBERS, rk.KIND_TEXT], horizontal=True, stack=True, sort=False,
                     color=[rk.KIND_COLORS[rk.KIND_NUMBERS], rk.KIND_COLORS[rk.KIND_TEXT]], x_label="", y_label="push")
    except TypeError:                                                   # older Streamlit
        st.bar_chart(data.set_index(x), horizontal=True)


@st.cache_data(show_spinner=False)
def _static_usage(_fp):
    """How each column is taken in, from the data types + scoring_config.yaml (no data needed)."""
    return pf.feature_usage(SPEC_PATH)


def features_section(res=None):
    """One row per input column: how it is taken in (0–10 scores, embeddings, confidence, not used)."""
    built = res is not None and res.get("coverage") is not None
    u = pf.usage_table(res["coverage"]) if built else _static_usage(settings.fingerprint("model"))
    st.subheader(f"How each of the {len(u):,} input columns is taken in")
    st.caption(("From the last build. " if built else
                "From the data types (blockb_variable_types.csv) and the scoring rules, before any data is loaded. ")
               + "**Score** = read into one or more of the 74 0–10 scores (numbers, amounts read out of text, counts, "
               "checklists, dates). **Embeddings** = its words go into the text vectors of its group's text part (and "
               "the overall text score). **Confidence** = not a score itself; it sets how much a group score is "
               "trusted (source, recency, range). Rules: `scoring_config.yaml`.")
    n = u["taken_in_as"].value_counts().reindex(pf.USE_ORDER, fill_value=0)
    n = n[(n > 0) | (n.index != "Unassigned")]
    for col, (k, v) in zip(st.columns(len(n)), n.items()):
        col.metric(k, f"{v:,}", f"{v / len(u):.0%}", delta_color="off")

    g1, g2 = st.columns([3, 2])
    for box, by, title in ((g1, "group", "**By group**"), (g2, "data_type", "**By data type**")):
        t = pd.crosstab(u[by], u["taken_in_as"]).reindex(columns=list(n.index), fill_value=0)
        t["total"] = t.sum(axis=1)
        box.markdown(title)
        box.dataframe(t if by == "group" else t.sort_values("total", ascending=False), width="stretch")

    st.markdown("**Every column**")
    f1, f2, f3 = st.columns(3)
    pick = f1.multiselect("Taken in as", list(n.index), placeholder="all", key="fu_pick")
    grp = f2.multiselect("Group", sorted(u["group"].dropna().unique()), placeholder="all", key="fu_group")
    q = f3.text_input("Column name contains", "", key="fu_q")
    v = u
    if pick:
        v = v[v["taken_in_as"].isin(pick)]
    if grp:
        v = v[v["group"].isin(grp)]
    if q.strip():
        v = v[v["column"].str.contains(q.strip(), case=False, regex=False)]
    st.dataframe(v, width="stretch", hide_index=True, height=560, column_config={
        "column": st.column_config.TextColumn("column", width="large"),
        "data_type": st.column_config.TextColumn("data type"),
        "taken_in_as": st.column_config.TextColumn("taken in as"),
        "scores": st.column_config.TextColumn("0–10 score(s) it feeds", width="large"),
        "text_part": st.column_config.TextColumn("text part (embeddings)"),
        "other_use": st.column_config.TextColumn("confidence / why not used", width="large")})
    st.caption(f"{len(v):,} of {len(u):,} columns shown.")
    st.download_button("Download all (CSV)", u.to_csv(index=False).encode(), "feature_usage.csv", "text/csv",
                       key="dl_usage")


def l3_summary(L3):
    """One person's Layer 3 row in the sheet's columns, + how each score adds to the overall."""
    known = {k: w for k, w in l3.OVERALL.items() if pd.notna(L3.get(k))}
    tot = sum(known.values()) or np.nan
    rows = [{"Layer 3 score": k, "score": L3.get(k), "confidence": L3.get(f"{k} confidence"),
             "evidence": f"{L3.get(f'{k} evidence')} of {len(l3.SCORES[k])}" if not isinstance(L3.get(f"{k} evidence"), str)
             else L3.get(f"{k} evidence"),
             "recency": L3.get(f"{k} recency"),
             "age multiplier": L3.get("age of signal multiplier") if k == l3.TIMING_SCORE else None,
             "overall weight": l3.OVERALL.get(k),
             "adds to overall": L3.get(k) * known[k] / tot if k in known else None} for k in l3.SCORES]
    rows.append({"Layer 3 score": l3.OVERALL_NAME, "score": L3.get(l3.OVERALL_NAME),
                 "adds to overall": L3.get(l3.OVERALL_NAME)})
    return pd.DataFrame(rows)


SEGMENTS = {"Everyone": None, "New prospects (never gave)": (0, 0),      # (lowest, highest) donation grade
            "Upgrade candidates (lowest donor grade)": (1, 1), "Strong donors (grade 2+)": (2, None)}


# ============================================================================
# SETTINGS — the few numbers that change over time (saved to scoring_overrides.yaml)
# ============================================================================
def _rupees(x):
    x = float(x)
    return f"₹{x / 1e7:,.4g} crore" if x >= 1e7 else f"₹{x / 1e5:,.4g} lakh" if x >= 1e5 else f"₹{x:,.0f}"


def settings_page():
    st.subheader("⚙️ Settings")
    st.caption("Only the numbers that change over time or are the team's own call. Everything else (scoring rules, "
               "points, word lists) is in `scoring_config.yaml`. Changes here are saved to `scoring_overrides.yaml` "
               "on top of it.")
    if st.session_state.get("settings_msg"):
        st.success(st.session_state.pop("settings_msg"))
    cfg = settings.load_config()
    anchors = settings.money_anchors(cfg)

    with st.form("settings_form"):
        st.markdown("**Donation grades** — needs **Build nurture list** again")
        st.caption("Grade = how many steps a person's total donation reaches (₹0 → grade 0). "
                   "Add a row to add a grade when bigger donors come in.")
        steps = st.data_editor(pd.DataFrame({"grade starts at (₹)": [float(s) for s in cfg["labels"]["amount_steps"]]}),
                               num_rows="dynamic", hide_index=True, key="set_steps",
                               column_config={"grade starts at (₹)": st.column_config.NumberColumn(
                                   format="%,.0f", min_value=1, required=True)})
        with st.expander("Grades from number of projects backed (used only when the people CSV has no amount column)"):
            cuts = st.data_editor(pd.DataFrame({"up to this many projects": [int(c) for c, _ in
                                                                           cfg["labels"]["project_grade_cuts"]]}),
                                  num_rows="dynamic", hide_index=True, key="set_cuts",
                                  column_config={"up to this many projects": st.column_config.NumberColumn(
                                      format="%d", min_value=0, step=1, required=True)})
            st.caption("Row 1 = grade 0, row 2 = grade 1, …; more than the last row = the next grade.")

        st.markdown("**Likelihood bands** — applied straight away")
        b = cfg["bands"]
        c1, c2, c3 = st.columns(3)
        vh = c1.number_input("Very high: percentile from", 0.0, 100.0, float(b["very_high"]), 0.5)
        hi = c2.number_input("High: from", 0.0, 100.0, float(b["high"]), 0.5)
        me = c3.number_input("Medium: from (below = Low)", 0.0, 100.0, float(b["medium"]), 0.5)

        st.markdown("**Money anchors** (₹ crore) — needs **Build nurture list** again")
        st.caption("A money score is 5 at the first amount and 10 at the second (log scale). "
                   "Raise them as amounts grow over the years.")
        anc = st.data_editor(pd.DataFrame({
            "score": [name for _, name in anchors],
            "score 5 at": [float(settings._get(cfg, p + ("anchor_5",))) for p, _ in anchors],
            "score 10 at": [float(settings._get(cfg, p + ("anchor_10",))) for p, _ in anchors]}),
            hide_index=True, disabled=["score"], key="set_anchors", width="stretch",
            column_config={k: st.column_config.NumberColumn(format="%g", min_value=0, required=True)
                           for k in ("score 5 at", "score 10 at")})
        st.markdown("**Layer 3 weights** — applied straight away (display only, never the ranking)")
        st.caption("How much each item counts in each of the five scores. Blank or 0 = not used. In each column the "
                   "weights of the items known for a person are spread over 100%, so they need not add up to 1.")
        l3w = st.data_editor(l3_matrix(cfg), hide_index=True, key="set_l3", width="stretch", disabled=["item"],
                             height=35 * (len(L3_ITEMS) + 1) + 3,
                             column_config={"key": None, **{k: st.column_config.NumberColumn(
                                 format="%.2f", min_value=0, step=0.05) for k in cfg["layer3"]["scores"]}})
        l3o = st.data_editor(pd.DataFrame({"score": list(cfg["layer3"]["scores"]),
                                           "weight in Overall Donor Opportunity": [
                                               float(cfg["layer3"]["overall"].get(k, 0)) for k in cfg["layer3"]["scores"]]}),
                             hide_index=True, key="set_l3o", disabled=["score"], column_config={
                                 "weight in Overall Donor Opportunity": st.column_config.NumberColumn(
                                     format="%.2f", min_value=0, step=0.05)})

        st.markdown("**Source trust** — needs **Build nurture list** again")
        st.caption("How much a fact is trusted from where it came from (part of each group score's confidence). "
                   "A source is checked against the rows top to bottom; the first row it contains wins. "
                   "Use | for 'or', e.g. `screener\\.in|tofler`. Add a row for a new website.")
        conf = cfg["confidence"]
        tiers = st.data_editor(pd.DataFrame({"trust (0–1)": [float(t["tier"]) for t in conf["source_tiers"]],
                                             "source contains": [str(t["match"]) for t in conf["source_tiers"]]}),
                               num_rows="dynamic", hide_index=True, key="set_tiers", width="stretch",
                               column_config={"trust (0–1)": st.column_config.NumberColumn(
                                   format="%.2f", min_value=0.0, max_value=1.0, step=0.05, required=True),
                                   "source contains": st.column_config.TextColumn(width="large", required=True)})
        other = st.number_input("Trust of any other source", 0.0, 1.0, float(conf["other_tier"]), 0.05)
        saved = st.form_submit_button("Save", type="primary")

    if saved:
        new = settings.load_config()
        new["labels"]["amount_steps"] = sorted(int(v) if float(v).is_integer() else float(v)
                                               for v in steps.iloc[:, 0].dropna())
        new["labels"]["project_grade_cuts"] = [[int(c), g] for g, c in enumerate(sorted(cuts.iloc[:, 0].dropna()))]
        new["bands"].update(very_high=vh, high=hi, medium=me)
        for (path, _), a5, a10 in zip(anchors, anc["score 5 at"], anc["score 10 at"]):
            settings._set(new, path + ("anchor_5",), _num(a5))
            settings._set(new, path + ("anchor_10",), _num(a10))
        for name in new["layer3"]["scores"]:
            new["layer3"]["scores"][name] = {k: _num(w) for k, w in zip(l3w["key"], l3w[name])
                                             if pd.notna(w) and float(w) > 0}
        new["layer3"]["overall"] = {k: _num(w) for k, w in zip(l3o["score"], l3o.iloc[:, 1])
                                    if pd.notna(w) and float(w) > 0}
        new["confidence"]["source_tiers"] = [{"tier": _num(t), "match": str(m).strip()}
                                             for t, m in zip(tiers.iloc[:, 0], tiers.iloc[:, 1])
                                             if pd.notna(t) or (pd.notna(m) and str(m).strip())]
        new["confidence"]["other_tier"] = _num(other)
        errs = settings.validate(new)
        if errs:
            st.error("Not saved:\n\n" + "\n".join(f"- {e}" for e in errs))
        else:
            old_fp = settings.fingerprint("model")
            settings.save_overrides(new)
            settings.apply(settings.load_config())
            st.session_state.settings_msg = (
                "Saved. Click **Build nurture list** to re-score and retrain with them."
                if settings.fingerprint("model") != old_fp else "Saved and applied.")
            st.rerun()

    grades = [_rupees(s) for s in cfg["labels"]["amount_steps"]]
    st.caption("Grades now: 0 = nothing · " + " · ".join(
        f"{g + 1} = {lo}" + (f" to under {grades[g + 1]}" if g + 1 < len(grades) else " and up")
        for g, lo in enumerate(grades)))
    n_over = len(settings.load_overrides())
    if st.button(f"Reset to defaults ({n_over} changed)", disabled=not n_over):
        settings.reset_overrides()
        settings.apply(settings.load_config())
        st.session_state.settings_msg = "Back to the defaults. Click **Build nurture list** if grades or anchors changed."
        st.rerun()


def _num(v):
    return int(v) if float(v).is_integer() else float(v)


# Layer 3 items as written in scoring_config.yaml: the 19 groups, then the items that are not a group score
L3_ITEMS = [f"G{k:02d}" for k in sorted(rk.GROUPS)] + list(l3.ITEM_KEYS)


def l3_matrix(cfg):
    """Items × the five Layer 3 scores, weight or blank; 'key' (hidden) is the name used in scoring_config.yaml."""
    sc_ = cfg["layer3"]["scores"]
    extra = [k for w in sc_.values() for k in w if str(k) not in L3_ITEMS]
    keys = L3_ITEMS + list(dict.fromkeys(str(k) for k in extra))
    m = pd.DataFrame({"key": keys, "item": [rk.group_label(int(k[1:])) if k[1:].isdigit() and int(k[1:]) in rk.GROUPS
                                            else l3.ITEM_KEYS.get(k, k) for k in keys]})
    for name, w in sc_.items():
        w = {str(k): v for k, v in w.items()}
        m[name] = [float(w[k]) if k in w else None for k in keys]
    return m


# ============================================================================
# SIDEBAR — inputs
# ============================================================================
st.sidebar.title("🎓 Donor Intelligence")
st.sidebar.caption("Who to nurture now, and whom to pitch when a project comes.")
people_file = st.sidebar.file_uploader("People CSV", type="csv",
                                       help="person_id + the profile columns (types from blockb_variable_types.csv) "
                                            "+ a donation amount column (e.g. total_donated)")
projects_file = st.sidebar.file_uploader("Projects CSV", type="csv",
                                         help="project_id, title, description, donor_ids (A001;A045;...)")


def _st_available():
    try:
        import sentence_transformers  # noqa: F401
        return True
    except ImportError:
        return False


with st.sidebar.expander("Advanced settings"):
    id_col = st.text_input("Person ID column", "person_id")
    donation_col = st.text_input(
        "Donation amount column", "total_donated",
        help="Column in the people CSV with total money donated. Used ONLY to make the labels "
             "(never as a model input). If missing, labels use number of projects backed.")
    has_st = _st_available()
    embedder = st.selectbox(
        "Text embedding", ["tfidf", "st"], index=0,
        format_func=lambda k: {"st": "Sentence-transformer (better, slow on a laptop: 10+ min, ~90 MB download)",
                               "tfidf": "Fast stand-in (default, about 2–3 min)"}[k])
    if embedder == "st" and not has_st:
        st.caption("sentence-transformers isn't installed (pip install sentence-transformers); "
                   "the fast stand-in will be used.")
        embedder = "tfidf"

run = st.sidebar.button("Build nurture list", type="primary", width="stretch")

if run:
    if people_file and projects_file:
        st.session_state.inputs = (people_file.getvalue(), projects_file.getvalue())
    else:
        st.sidebar.error("Upload both CSVs first.")
    if "inputs" in st.session_state:
        st.session_state.pop("pitch", None)
        with st.status("Building the nurture list… (about 2–3 min for 1,000 people)", expanded=True) as box:
            _LOG[0] = lambda *a: box.write(" ".join(str(x) for x in a).strip())
            st.session_state.res = run_pipeline(*st.session_state.inputs, embedder, id_col, donation_col)
            _LOG[0] = lambda *a: None
            box.update(label="Nurture list ready", state="complete", expanded=False)

if "res" in st.session_state and st.session_state.res.get("settings_fp") != settings.fingerprint("model"):
    st.sidebar.warning("Settings changed since this list was built. Click **Build nurture list** to use them.")

if "res" not in st.session_state:
    st.title("Donor Intelligence")
    start, feat_tab, set_tab = st.tabs(["Start", "📑 Features", "⚙️ Settings"])
    with feat_tab:
        features_section()
    with set_tab:
        settings_page()
    start.info("Upload the **people** and **projects** CSVs and click "
               "**Build nurture list** in the sidebar.")
    start.markdown("""
**What this does**
1. Learns from past projects who donated, and what their profiles look like
2. Ranks every alumnus by how likely they are to donate in future → **nurture list**
3. When a new project comes, picks the nurtured people who fit it best → **pitch list**
""")
    st.stop()

res = complete(st.session_state.res)
ranked = res["ranked"]

# ============================================================================
# HEADER
# ============================================================================
st.title("Donor Intelligence")
st.caption("Every group read two ways: 74 separate 0–10 scores (from number columns and amounts written in text) "
           "+ what the text means (one text part per group), ranked by LightGBM LambdaRank")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Alumni", f"{len(ranked):,}")
c2.metric("Past projects", f"{len(res['projects']):,}")
c3.metric("Have donated", f"{(ranked.label > 0).sum():,}")
cvt = res["cv"]
best = cvt[cvt["model"].str.startswith("Our method")].iloc[0]
ref = cvt[cvt["model"].str.startswith("Wealth")]
ref = ref.iloc[0] if len(ref) else cvt.iloc[0]
NDCG = rk.ndcg_col(res["cv"])                                   # "NDCG@20" for 1,000 people, "NDCG@100" for 5,000+
c4.metric(f"Model {NDCG}", f"{best[NDCG]:.2f}",
          f"{best[NDCG] - ref[NDCG]:+.2f} vs " + ("wealth list" if ref["model"].startswith("Wealth") else ref["model"].lower()))

tab1, tab2, tab3, tab4, tab_f, tab5 = st.tabs(["📋 Nurture list", "🎯 Pitch a new project", "👤 Person", "📊 Model",
                                               "📑 Features", "⚙️ Settings"])

# ---- TAB 1: nurture list --------------------------------------------------
with tab1:
    a, b, c = st.columns([2, 1, 1])
    seg = a.selectbox("Segment", list(SEGMENTS))
    n = b.number_input("Show top", 1, len(ranked), min(50, len(ranked)), step=10)
    q = c.text_input("Search person ID")
    lo_hi = SEGMENTS[seg]
    view = ranked if lo_hi is None else ranked[(ranked.label >= lo_hi[0]) &
                                               ((ranked.label <= lo_hi[1]) if lo_hi[1] is not None else True)]
    if q:
        view = view[view[rd.ID_COL].str.contains(q, case=False)]
    view = view.head(int(n))
    cols = ["rank", rd.ID_COL, "projects_backed"] + \
           (["total_donated"] if ranked["total_donated"].notna().any() else []) + \
           ["band", "percentile", "score", "from_numbers", "from_text", "top_group", "why",
            "best_fit_project_themes", "fit_evidence"]
    st.caption(f"Donor grades (labels) are based on **{res['label_basis']}**.")
    st.dataframe(view[cols],
                 width="stretch", hide_index=True,
                 column_config={"total_donated": st.column_config.NumberColumn(
                                    "total donated (₹)", format="%,.0f"),
                                "score": st.column_config.NumberColumn(
                                    "score", format="%.2f",
                                    help="Sum of the pushes (SHAP values) in 'Top reasons'. Average person = 0."),
                                "percentile": st.column_config.ProgressColumn(
                                    "percentile", min_value=0, max_value=100, format="%.1f",
                                    help="Ranks above this % of alumni"),
                                "from_numbers": st.column_config.NumberColumn(
                                    "from numbers", format="%+.2f",
                                    help="Part of the score from the 0–10 scores (number columns + amounts read from text)"),
                                "from_text": st.column_config.NumberColumn(
                                    "from text", format="%+.2f",
                                    help="Part of the score from what the text means. from numbers + from text = score"),
                                "top_group": st.column_config.TextColumn(
                                    "strongest group", help="The group that raised this person's rank most"),
                                "why": st.column_config.TextColumn("Top reasons", width="large"),
                                "best_fit_project_themes": st.column_config.TextColumn(
                                    "Best-fit projects (fit)", width="large",
                                    help="Top projects (one per theme) with fit 0–1: how closely the project "
                                         "matches one sentence group in this person's profile"),
                                "fit_evidence": st.column_config.TextColumn(
                                    "Why they fit (best match)", width="large",
                                    help="The sentence from the profile that matched the top project best")})
    st.download_button("Download this list (CSV)", view.to_csv(index=False).encode(),
                       f"nurture_{seg.split()[0].lower()}.csv", "text/csv")

# ---- TAB 2: pitch a new project -------------------------------------------
with tab2:
    st.subheader("A new project came in — whom do we pitch?")
    t = st.text_input("Project title", "Medical technology lab")
    d = st.text_area("Project description",
                     "Funding a medical devices and healthcare research lab at IIT Madras")
    a, b, c = st.columns(3)
    pool = a.number_input("Consider top N of nurture list", 1, len(ranked), min(300, len(ranked)), step=50)
    w = b.slider("Weight on project fit", 0.0, 1.0, 0.5, 0.1,
                 help="0 = only likelihood to give, 1 = only fit to this project")
    top = c.number_input("People to pitch", 1, len(ranked), min(10, len(ranked)))
    if res.get("encoder") is not None:                               # text vectors are always built
        if st.button("Find people to pitch", type="primary"):
            if not (t.strip() or d.strip()):
                st.warning("Enter a project title or description first.")
            else:
                with st.spinner("Matching the project against every profile…"):
                    cov, unknown = res["encoder"].coverage(f"{t}. {d}")
                    st.session_state.pitch = dict(list=pitch_list(res, t, d, pool, w, int(top)),
                                                  title=t, cov=cov, unknown=unknown)
        pt = st.session_state.get("pitch")
        if pt is not None:                                               # keep the last list on screen
            if pt["cov"] < 0.6:
                st.warning(
                    f"The fast stand-in embedding doesn't recognise {len(pt['unknown'])} key word(s) in this "
                    f"description ({', '.join(pt['unknown'][:8])}), so it can't tell this project apart and the "
                    "list will look like the nurture list. Use words from your projects/profiles, or switch "
                    "**Embedding** to *Sentence-transformer* in the sidebar for real understanding.")
            pl = pt["list"]
            st.markdown(f"**Pitch list for:** {pt['title']}  ·  {len(pl)} people")
            st.dataframe(pl[["rank", rd.ID_COL, "projects_backed", "project_fit", "pitch_score",
                             "matches_in", "evidence", "why"]]
                         .rename(columns={"rank": "nurture rank"}),
                         width="stretch", hide_index=True,
                         column_config={"project_fit": st.column_config.NumberColumn(format="%.2f"),
                                        "matches_in": st.column_config.TextColumn("Matches in", width="medium"),
                                        "evidence": st.column_config.TextColumn("Why they fit (top 3 profile items)", width="large"),
                                        "why": st.column_config.TextColumn("Why likely to give"),
                                        "pitch_score": st.column_config.ProgressColumn(
                                            min_value=0, max_value=1, format="%.2f")})
            st.caption("Open a person for the full reasons: the profile items closest to this project, each from a "
                       "different field, and why they are likely to give at all.")
            for _, row in pl.iterrows():
                with st.expander(f"{row[rd.ID_COL]}: nurture rank {row['rank']}, project fit {row['project_fit']:.2f}"):
                    if row["matches"]:
                        st.markdown("**Closest to this project in their profile**")
                        for m in row["matches"]:
                            st.markdown(f"- **{m['group']}** · {m['field']} (match {m['sim']:.2f})  \n  {m['text']}")
                    else:
                        st.caption("No profile text close to this project.")
                    st.markdown(f"**Why likely to give:** {row['why']}")
            st.download_button("Download pitch list (CSV)", pl.drop(columns=["matches"]).to_csv(index=False).encode(),
                               "pitch_list.csv", "text/csv")

# ---- TAB 3: person view ---------------------------------------------------
with tab3:
    pid = st.selectbox("Person", ranked[rd.ID_COL].tolist())
    r = ranked[ranked[rd.ID_COL] == pid].iloc[0]
    a, b, c, d = st.columns(4)
    a.metric("Nurture rank", f"#{r['rank']}")
    b.metric("Likelihood band", r["band"])
    c.metric("Percentile", f"{r['percentile']:.1f}", help="Ranks above this % of alumni")
    d.metric("Score (avg = 0)", f"{r['score']:+.2f}")
    given = (f" · total donated ₹{r['total_donated']:,.0f}" if pd.notna(r["total_donated"]) else "")
    st.caption(f"Projects backed so far: {int(r['projects_backed'])}{given}")
    st.markdown(f"**Best-fit projects (fit 0–1):** {r['best_fit_project_themes'] or '—'}")
    if r.get("fit_evidence"):
        st.markdown(f"**Why they fit the top project:** _{r['fit_evidence']}_")
    i = res["ids"].index(pid)
    row = res["X"].iloc[[i]]
    p = res["pushes"].iloc[i]                                       # this person's push (SHAP value) from every input

    w1, w2 = st.columns([2, 3])
    with w1:
        st.markdown("**Why ranked here:**")
        for part in str(r["why"]).split("; "):
            st.markdown(f"- {part}")
    with w2:
        n_push = st.number_input("Pushes shown", 1, int((p != 0).sum()) or 1, min(10, int((p != 0).sum()) or 1))
        st.markdown(f"**Main reasons for this rank** — the {n_push} biggest pushes (SHAP values)")
        st.altair_chart(reasons_chart(p, int(n_push)), width="stretch")
    st.caption("A push is the input's SHAP value: how much it moved this person's score away from the average person "
               "(+ up, − down). All pushes add up exactly to the score.")

    # ---- Layer 3: cross-block derived scores (from the Decision Variables sheet) ----
    st.divider()
    st.subheader("Donor opportunity scores (Layer 3)")
    L3 = res["layer3"].set_index(rd.ID_COL).loc[pid]
    names = list(l3.SCORES) + [l3.OVERALL_NAME]
    for col, name in zip(st.columns(len(names)), names):
        v = L3[name]
        col.metric(name.replace(" Strength", ""), "—" if pd.isna(v) else f"{v:.1f}")
    st.caption("0–10, as in the Decision Variables sheet (Layer 3; weights in ⚙️ Settings). Unknown items are left "
               "out and their weight spread over the known ones. Shown for the team only: the model does not use "
               "these (they include the donation grade).")
    st.markdown("**Layer 3 table** (the sheet's columns)")
    st.dataframe(l3_summary(L3), width="stretch", hide_index=True, column_config={
        "score": st.column_config.NumberColumn("Score (0–10)", format="%.2f"),
        "confidence": st.column_config.NumberColumn("Confidence (0–1)", format="%.2f"),
        "evidence": st.column_config.TextColumn("Evidence count (items known)"),
        "recency": st.column_config.NumberColumn("Recency (0–1)", format="%.2f",
                                                 help="Weighted over the items with a date: ≤1 yr 1.0, ≤3 yrs 0.7, older 0.4"),
        "age multiplier": st.column_config.NumberColumn("Age of signal multiplier", format="%.2f"),
        "overall weight": st.column_config.NumberColumn("weight in Overall", format="%.2f"),
        "adds to overall": st.column_config.NumberColumn("adds to Overall", format="%.2f",
                                                         help="score × its weight spread over the known scores")})

    st.markdown("**Score breakdown**: each item × its weight; the 'adds' column sums to the score")
    dd = res["layer3_detail"]
    dd = dd[dd[rd.ID_COL] == pid]
    for tab_, name in zip(st.tabs(list(l3.SCORES)), l3.SCORES):
        with tab_:
            d_ = dd[dd["score"] == name].drop(columns=[rd.ID_COL, "score"])
            st.dataframe(d_[[c for c in ["item", "item score", "weight", "weight used", "adds", "confidence",
                                         "recency", "how"] if c in d_]], width="stretch", hide_index=True,
                         column_config={"item score": st.column_config.NumberColumn(format="%.2f"),
                                        "weight": st.column_config.NumberColumn("sheet weight", format="%.2f"),
                                        "weight used": st.column_config.NumberColumn(
                                            format="%.2f", help="Sheet weight spread over the items known for this person"),
                                        "adds": st.column_config.NumberColumn(
                                            "adds to score", format="%.2f", help="item score × weight used"),
                                        "confidence": st.column_config.NumberColumn(format="%.2f"),
                                        "recency": st.column_config.NumberColumn(format="%.2f"),
                                        "how": st.column_config.TextColumn(width="large")})
            tot = d_["adds"].sum(min_count=1) if "adds" in d_ else np.nan
            st.caption(("—" if pd.isna(L3[name]) else
                        f"Sum of 'adds' = {tot:.2f} → {name} = {L3[name]:.2f}") +
                       ("" if pd.notna(L3[name]) else " no item known for this person"))
    a1, a2 = st.columns(2)
    a1.download_button("Layer 3 scores, everyone (CSV)", res["layer3"].to_csv(index=False).encode(),
                       "layer3_scores.csv", "text/csv", key="dl_l3")
    a2.download_button("Layer 3 breakdown, everyone (CSV)", res["layer3_detail"].to_csv(index=False).encode(),
                       "layer3_breakdown.csv", "text/csv", key="dl_l3d")
    kp = rk.kind_pushes(p.to_frame().T).iloc[0]
    split = rk.group_split(p, res.get("group_of"))                   # group x (numbers, text, total)

    # ---- 1. where the score comes from: numbers vs text --------------------------------
    st.divider()
    st.subheader("Where the score comes from")
    m1, m2, m3 = st.columns(3)
    m1.metric("Score", f"{p.sum():+.2f}")
    m2.metric("From numbers (0–10 scores)", f"{kp.get(rk.KIND_NUMBERS, 0):+.2f}",
              help="The 0–10 scores. They read number columns AND amounts written inside text columns "
                   "(e.g. '₹12 crore stake sale' in a text field counts towards the wealth parts).")
    m3.metric("From text", f"{kp.get(rk.KIND_TEXT, 0) + kp.get(rk.KIND_TEXT_ALL, 0):+.2f}",
              help="What the text means to the text model: one part per group plus the overall text score.")
    st.caption("Numbers + text add up exactly to the score. Average person = 0; + raised the rank, − lowered it.")

    # ---- 2. score by group: one table, one chart ----------------------------------------
    st.subheader("Score by group")
    sc_df, sc_bd = res.get("scores"), res.get("breakdown")
    srow = sc_df[sc_df[rd.ID_COL] == pid].iloc[0] if sc_df is not None else None
    gtab = split.rename_axis("group").reset_index()
    gtab.insert(1, "score 0–10", [srow.get(f"group_{g[:3]}") if srow is not None else None for g in gtab["group"]])
    gtab = gtab.reindex(gtab["total"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    st.caption("0–10 score = the group's weighted average of its known parts. The pushes are what moved the rank: "
               "**numbers** = the group's 0–10 parts, **text** = the meaning of its text. "
               f"Groups add up exactly to the score ({split['total'].sum():+.2f}).")
    l1, r1 = st.columns([3, 2])
    l1.dataframe(gtab, width="stretch", hide_index=True, height=min(38 + 35 * len(gtab), 600), column_config={
        "score 0–10": st.column_config.NumberColumn(format="%.1f"),
        rk.KIND_NUMBERS: st.column_config.NumberColumn("numbers", format="%+.3f"),
        rk.KIND_TEXT: st.column_config.NumberColumn("text", format="%+.3f"),
        "total": st.column_config.NumberColumn("total push", format="%+.3f")})
    with r1:
        kind_bar(gtab[gtab["total"].abs() > 0.005].head(15), "group")

    # ---- 3. each group opened up: its top inputs and how its 0–10 score was reached ------
    st.markdown("**Each group in detail** — the inputs that moved the rank and how each 0–10 part was worked out.")
    bd = pd.DataFrame({"feature": res["X"].columns, "input": [rk.pretty(c) for c in res["X"].columns],
                       "kind": [rk.input_kind(c) for c in res["X"].columns],
                       "value": [rk._fmt(v) for v in row.iloc[0].tolist()], "push": p.to_numpy()})
    bd["group"] = [rk.group_of_feature(f, res.get("group_of")) for f in bd["feature"]]
    pbd_all = sc_bd[sc_bd[rd.ID_COL] == pid] if sc_bd is not None else None

    for _, gr in gtab.iterrows():
        g = gr["group"]
        s010 = f"{gr['score 0–10']:.1f}/10 · " if pd.notna(gr["score 0–10"]) else ""
        with st.expander(f"{g} — {s010}push {gr['total']:+.2f}  (numbers {gr[rk.KIND_NUMBERS]:+.2f} · "
                         f"text {gr[rk.KIND_TEXT]:+.2f})"):
            inner = bd[(bd["group"] == g) & (bd["push"].abs() > 0.0005)]
            st.dataframe(inner[["input", "kind", "value", "push"]].sort_values("push", key=abs, ascending=False),
                         width="stretch", hide_index=True,
                         column_config={"push": st.column_config.NumberColumn(format="%+.3f")})
            if pbd_all is None or g == rk.TEXT_OVERALL:
                continue
            part = pbd_all[pbd_all.dimension == g]
            gw = part[part.item == "GROUP SCORE"].weight
            lines = []
            for _, pr in part[part.item != "GROUP SCORE"].iterrows():
                if str(pr.points_or_score) == "unknown":
                    lines.append(f"- **{pr['item']}**: unknown (nothing written) → left out of the average")
                    continue
                f = str(pr.note).split("; ", 1)[-1].replace("instruction-set score: ", "")
                src = f"{pr.as_written}" if str(pr.as_written) not in ("", "nan") else ""
                conv = f" → {pr.converted}" if str(pr.converted) not in ("", "nan") else ""
                lines.append(f"- **{pr['item']} = {pr.points_or_score}**: {src}{conv} → {f} "
                             f"· adds {pr.adds_to_group} to the group"
                             + (f" (× weight {pr.weight:g} ÷ {gw.iloc[0]:g})" if len(gw) else ""))
            if lines:
                st.markdown("**0–10 parts**\n" + "\n".join(lines))
    if srow is not None:
        aff_d, aff_m = srow.get("score_iitm_affinity_display"), srow.get("comp_G16_iitm_affinity")
        if pd.notna(aff_d) and aff_d != aff_m:
            st.caption(f"G16 ★ IIT Madras affinity shown to the team includes past gifts to IITM ({aff_d:.0f}); "
                       f"the model only sees {aff_m:.0f}, without that item.")

    # ---- 4. proof that the pushes add up to the score ----
    with st.expander("Check: the pushes add up to the score"):
        contrib = res["model"].predict(row, pred_contrib=True)[0]
        base, pushes = float(contrib[-1]), contrib[:-1]
        raw = float(res["model"].predict(row)[0])
        st.markdown(f"Sum of all pushes: **{pushes.sum():+.3f}**  \n"
                    f"Model output − average ({base:.3f}): **{raw - base:+.3f}**  \n"
                    f"Score shown in the list (rounded to 2 decimals): **{r['score']:+.2f}**")
        if abs(pushes.sum() - (raw - base)) < 1e-6 and abs(pushes.sum() - r["score"]) <= 0.005 + 1e-9:
            st.success("All three match: the score is exactly the sum of the pushes.")
        else:
            st.warning("The numbers don't match: something is off in the calculation.")

    with st.expander("Profile data"):
        pr_ = res["people"][res["people"][rd.ID_COL] == pid].iloc[0]
        for col in res["people"].columns:
            v = pr_[col]
            if col != rd.ID_COL and not (isinstance(v, float) and np.isnan(v)) and v != "":
                st.markdown(f"**{col.removesuffix('_text').replace('_', ' ')}:** {v}")

# ---- TAB 4: model ---------------------------------------------------------
with tab4:
    st.subheader(f"How well does it rank? (held-out people, {rd.N_FOLDS}-fold CV)")
    st.dataframe(res["cv"], width="stretch", hide_index=True,
                 column_config={k: st.column_config.NumberColumn(format="%.3f")
                                for k in res["cv"].columns if k != "model"})

    drv, drg = res["drivers"], res["drivers_by_group"]
    P = res["pushes"]
    st.subheader("What drives the ranking, over everyone")
    st.caption("Each input's push (its SHAP value) for every person, the same as on the Person tab, averaged over all "
               f"{len(P):,} alumni.")
    K_all = drv.groupby("kind")["avg_size"].sum()
    tot = K_all.sum()
    k1, k2 = st.columns(2)
    k1.metric("Share from numbers (0–10 scores)", f"{K_all.get(rk.KIND_NUMBERS, 0) / tot:.0%}",
              help="Share of the average push from the scores (number columns + amounts read from text)")
    k2.metric("Share from text", f"{(K_all.get(rk.KIND_TEXT, 0) + K_all.get(rk.KIND_TEXT_ALL, 0)) / tot:.0%}",
              help="Group text parts + overall text score")

    q1, q2 = st.columns(2)
    with q1:
        st.markdown("**Which groups move the ranking** (average size of push)")
        kind_bar(drg.rename(columns={f"size {rk.KIND_NUMBERS}": rk.KIND_NUMBERS, f"size {rk.KIND_TEXT}": rk.KIND_TEXT})
                 .sort_values("size total", ascending=False), "group")
    with q2:
        st.markdown(f"**{TOP_NAME} vs everyone else**")
        by = st.radio("Compare", ["0–10 group score", "Layer 3 score"], horizontal=True,
                      label_visibility="collapsed")
        m = top5_mask(res)
        if by == "0–10 group score":
            sc_ = res["scores"].set_index(rd.ID_COL).reindex(res["ids"])
            gcols = [c for c in sc_.columns if re.fullmatch(r"group_G\d\d", c)]
            V = sc_[gcols].rename(columns=lambda c: next((g for g in res["group_pushes_all"].columns
                                                         if g.startswith(c[-3:])), c))
        else:
            V = res["layer3"].set_index(rd.ID_COL).reindex(res["ids"])[list(l3.SCORES) + [l3.OVERALL_NAME]]
        V = V.reset_index(drop=True)
        cmp_ = pd.DataFrame({TOP_NAME: V[m].mean(), "Everyone else": V[~m].mean()}).rename_axis("group")
        cmp_ = cmp_.assign(gap=cmp_[TOP_NAME] - cmp_["Everyone else"]).sort_values("gap", ascending=False)
        long = cmp_.reset_index().melt(id_vars=["group", "gap"], value_vars=[TOP_NAME, "Everyone else"],
                                       var_name="who", value_name="average")
        st.altair_chart(alt.Chart(long).mark_bar().encode(
            x=alt.X("average:Q", title=f"average {by}"),
            y=alt.Y("group:N", sort=list(cmp_.index), title=None, axis=alt.Axis(labelLimit=220)),
            yOffset=alt.YOffset("who:N", sort=[TOP_NAME, "Everyone else"]),
            color=alt.Color("who:N", scale=alt.Scale(domain=[TOP_NAME, "Everyone else"], range=["#257de0", "#b8c2cc"]),
                            legend=alt.Legend(title=None, orient="bottom")),
            tooltip=["group", "who", alt.Tooltip("average:Q", format=".2f"), alt.Tooltip("gap:Q", format="+.2f")])
            .properties(height=34 * len(cmp_) + 40), width="stretch")
    st.caption(f"Left: where the model looks (blue = numbers, orange = text). Right: the {TOP_NAME.lower()} of the list "
               f"({int(top5_mask(res).sum())} people) against everyone else, biggest gap first.")


# ---- TAB: features ---------------------------------------------------------
with tab_f:
    features_section(res)

# ---- TAB 5: settings ------------------------------------------------------
with tab5:
    settings_page()
