"""
Donor Intelligence — frontend (Streamlit)

  pip install streamlit lightgbm scikit-learn pandas numpy
  streamlit run app.py

Needs in the same folder: readers.py, scoring.py, scoring_config.yaml, text_model.py, ranker.py,
prepare_features.py, train_model.py and blockb_variable_types.csv (Block B column types).
"""

import io
import os
import sys

from streamlit.runtime import exists as _streamlit_running

if not _streamlit_running():
    print("\nThis is a Streamlit app. Start it with:\n\n    streamlit run app.py\n\n"
          "or, if 'streamlit' is not recognized:\n\n    python -m streamlit run app.py\n")
    sys.exit(0)

import numpy as np
import pandas as pd
import streamlit as st

import ranker as rk
import readers as rd
import scoring as sc
import text_model as tm
import train_model as trm

SPEC_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "blockb_variable_types.csv")

st.set_page_config(page_title="Donor Intelligence", page_icon="🎓", layout="wide")


# ============================================================================
# PIPELINE (cached: re-runs only when the input files or settings change)
# ============================================================================
_LOG = [lambda *a: None]          # set to the progress box while a build runs


@st.cache_resource(show_spinner=False)
def run_pipeline(people_bytes, projects_bytes, embedder, id_col="person_id", donation_col="total_donated"):
    """Stage 1 + stage 2, the same as the command-line scripts, cached by inputs + settings."""
    rd.ID_COL, rd.DONATION_COL, rk.USE_MONOTONE = id_col, donation_col, True
    people = pd.read_csv(io.BytesIO(people_bytes))
    projects = pd.read_csv(io.BytesIO(projects_bytes))
    r = trm.run(people.copy(), projects, SPEC_PATH, embedder, log=lambda *a: _LOG[0](*a))
    r.update(people=people, projects=projects)
    return r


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
    return res


def kind_bar(df, x):
    """Horizontal bars, numbers (blue) and text (orange) stacked, in the order of `df`."""
    data = df[[x, rk.KIND_NUMBERS, rk.KIND_TEXT]]
    try:
        st.bar_chart(data, x=x, y=[rk.KIND_NUMBERS, rk.KIND_TEXT], horizontal=True, stack=True, sort=False,
                     color=[rk.KIND_COLORS[rk.KIND_NUMBERS], rk.KIND_COLORS[rk.KIND_TEXT]], x_label="", y_label="push")
    except TypeError:                                                   # older Streamlit
        st.bar_chart(data.set_index(x), horizontal=True)


SEGMENTS = {"Everyone": None, "New prospects (never gave)": [0],
            "Upgrade candidates (lowest donor grade)": [1], "Strong donors (grade 2+)": [2, 3, 4]}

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

if "res" not in st.session_state:
    st.title("Donor Intelligence")
    st.info("Upload the **people** and **projects** CSVs and click "
            "**Build nurture list** in the sidebar.")
    st.markdown("""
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

tab1, tab2, tab3, tab4 = st.tabs(["📋 Nurture list", "🎯 Pitch a new project", "👤 Person", "📊 Model"])

# ---- TAB 1: nurture list --------------------------------------------------
with tab1:
    a, b, c = st.columns([2, 1, 1])
    seg = a.selectbox("Segment", list(SEGMENTS))
    n = b.number_input("Show top", 10, len(ranked), 50, step=10)
    q = c.text_input("Search person ID")
    view = ranked if SEGMENTS[seg] is None else ranked[ranked.label.isin(SEGMENTS[seg])]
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
                                    help="Sum of the pushes in 'Top reasons'. Average person = 0."),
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
    pool = a.slider("Consider top N of nurture list", 50, len(ranked), min(300, len(ranked)), step=50)
    w = b.slider("Weight on project fit", 0.0, 1.0, 0.5, 0.1,
                 help="0 = only likelihood to give, 1 = only fit to this project")
    top = c.number_input("People to pitch", 5, 100, 10)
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
    st.markdown("**Why ranked here:**")
    for part in str(r["why"]).split("; "):
        st.markdown(f"- {part}")

    i = res["ids"].index(pid)
    row = res["X"].iloc[[i]]
    p = res["pushes"].iloc[i]                                       # this person's push from every input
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
    st.subheader("How well does it rank? (held-out people, 5-fold CV)")
    st.dataframe(res["cv"], width="stretch", hide_index=True,
                 column_config={k: st.column_config.NumberColumn(format="%.3f")
                                for k in res["cv"].columns if k != "model"})

    drv, drg = res["drivers"], res["drivers_by_group"]
    P = res["pushes"]
    st.subheader("What drives the ranking, over everyone")
    st.caption("Each input's push for every person (the same pushes as on the Person tab), averaged over all "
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
        st.markdown("**What sets the top 5% apart** (their average push)")
        kind_bar(drg.rename(columns={f"top {rk.KIND_NUMBERS}": rk.KIND_NUMBERS, f"top {rk.KIND_TEXT}": rk.KIND_TEXT})
                 .sort_values("top total", ascending=False), "group")
    st.caption("Left: where the model looks. Right: what the people at the top of the list have going for them "
               "(average person = 0). Blue = numbers, orange = text.")

    st.markdown("**Top 15 inputs**")
    st.caption("*Higher value → push*: +1 = a higher value always pushes up, 0 = no clear pattern.")
    st.dataframe(drv.head(15)[["name", "group", "kind", "share", "avg_push_top", "direction"]],
                 width="stretch", hide_index=True, column_config={
                     "name": st.column_config.TextColumn("input", width="large"),
                     "share": st.column_config.ProgressColumn("share of influence", min_value=0,
                                                             max_value=float(drv["share"].max()), format="%.1f%%"),
                     "avg_push_top": st.column_config.NumberColumn("avg push, top 5%", format="%+.3f"),
                     "direction": st.column_config.NumberColumn("higher value → push", format="%+.2f")})
    st.download_button("Download all inputs (CSV)", drv.to_csv(index=False).encode(), "drivers.csv", "text/csv")

    if res.get("coverage") is not None:
        with st.expander("Where every input column goes"):
            st.dataframe(res["coverage"].drop(columns=["scored", "embedded"], errors="ignore"),
                         width="stretch", hide_index=True)
