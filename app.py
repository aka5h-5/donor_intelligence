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

res = st.session_state.res
ranked = res["ranked"]

# ============================================================================
# HEADER
# ============================================================================
st.title("Donor Intelligence")
st.caption("74 separate 0–10 scores + text, ranked by LightGBM LambdaRank")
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
           ["band", "percentile", "score", "why", "best_fit_project_themes", "fit_evidence"]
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

    # ---- 0–10 scores (Block B scoring instruction set) and how each was reached ----
    sc_df, sc_bd = res.get("scores"), res.get("breakdown")
    if sc_df is not None:
        srow = sc_df[sc_df[rd.ID_COL] == pid].iloc[0]
        gcols = [c for c in sc_df.columns if c.startswith("group_")]
        if gcols:
            st.markdown("**Scores (0–10)** — one per group of the 19-group table, each the weighted average of its known "
                        "parts. Open a group to see its parts (the model's inputs) and how each was worked out; "
                        "★ = from the scoring instruction set.")
            gt = pd.DataFrame({"group": [res["breakdown"].loc[res["breakdown"].dimension.str.startswith(c[6:]), "dimension"].iloc[0]
                                         if (res["breakdown"].dimension.str.startswith(c[6:])).any() else c[6:] for c in gcols],
                               "score 0–10": [srow[c] for c in gcols],
                               "confidence": [srow.get(f"conf_{c}") for c in gcols]})
            st.dataframe(gt, width="stretch", hide_index=True, height=38 + 35 * len(gt), column_config={
                "score 0–10": st.column_config.NumberColumn(format="%.1f"),
                "confidence": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})
            pbd_all = sc_bd[sc_bd[rd.ID_COL] == pid]
            prof = res.get("profile") if res.get("profile") is not None else res["people"]
            cfg_ = sc.route_text_numbers(sc.load_config(), list(prof.columns))
            reads = sc.parts_reading(cfg_)
            prow = prof[prof[rd.ID_COL] == pid].iloc[0]
            idx_ = sc.SourceIndex(prof.columns)
            cov = res.get("coverage")
            for g in gt["group"]:
                part = pbd_all[pbd_all.dimension == g].drop(columns=[rd.ID_COL, "dimension"])
                total = part[part.item == "GROUP SCORE"]["points_or_score"]
                with st.expander(f"{g} — {total.iloc[0] if len(total) else 'unknown'}"):
                    st.markdown("**Parts** — *adds to group* = weight × score ÷ total weight of the known parts; "
                                "these add up exactly to the group score")
                    order = ["item", "points_or_score", "how", "weight", "adds_to_group"]
                    st.dataframe(part[[c for c in order if c in part.columns]].rename(columns={"points_or_score": "score"}),
                                 width="stretch", hide_index=True,
                                 column_config={"how": st.column_config.TextColumn(width="large",
                                                help="value as written → what it was read as → formula = score")})
                    st.markdown("**How each part's score was worked out**")
                    lines = []
                    for _, pr in part[part.item != "GROUP SCORE"].iterrows():
                        if str(pr.points_or_score) == "unknown":
                            lines.append(f"- **{pr['item']}**: unknown (nothing written) → left out of the average")
                            continue
                        f = str(pr.note).split("; ", 1)[-1].replace("instruction-set score: ", "")
                        src = f"{pr.as_written}" if str(pr.as_written) not in ("", "nan") else ""
                        conv = f" → {pr.converted}" if str(pr.converted) not in ("", "nan") else ""
                        lines.append(f"- **{pr['item']} = {pr.points_or_score}**: {src}{conv} → {f} "
                                     f"· adds {pr.adds_to_group} to the group (× weight {pr.weight:g} ÷ {part[part.item == 'GROUP SCORE'].weight.iloc[0]:g})")
                    st.markdown("\n".join(lines))
                    for it in part.loc[part.item.str.startswith("★"), "item"]:       # full steps of ★ instruction-set parts
                        d = it[2:].replace(" ", "_")
                        steps = pbd_all[pbd_all.dimension == d].drop(columns=[rd.ID_COL, "dimension"])
                        steps = steps[[c for c in ["item", "as_written", "converted", "points_or_score", "note"] if c in steps.columns]]
                        if len(steps):
                            st.caption(f"Full steps for {it}: every column it checked, the one it used, and its confidence")
                            st.dataframe(steps, width="stretch", hide_index=True)
                    if cov is not None:
                        gc = cov[cov["group"] == g]
                        rows_ = []
                        for c, goes in zip(gc["column"], gc["goes_to"]):
                            v = prow.get(c)
                            entry = dict(column=c, value=sc._short(v, 90) if sc._filled(v) else "", read_as="", score_alone=None,
                                         part="", goes_to=goes)
                            gk = "G" + g[1:3]
                            hit = [(k, comp) for k, comp in reads.get(c, []) if k == gk]
                            if hit:
                                comp = hit[0][1]
                                entry["part"] = ("★ " if comp["method"] == "dimension" else "") + comp["name"]
                                entry["read_as"], entry["score_alone"] = sc.column_read_as(prow, c, comp, cfg_, idx_)
                            elif not entry["value"]:
                                entry["read_as"] = "empty"
                            rows_.append(entry)
                        cdf = pd.DataFrame(rows_)
                        if len(cdf):
                            used = (cdf["part"] != "") & (cdf["read_as"] != "empty")
                            st.markdown(f"**Every column in this group: {len(cdf)}** — {int(used.sum())} read by a part above, "
                                        f"{int(((cdf['part'] != '') & ~used).sum())} empty for this person, "
                                        f"{int((cdf['part'] == '').sum())} go only to text, confidence or 'not scored' (see *goes_to*)")
                            st.dataframe(cdf.sort_values(["part", "read_as"], key=lambda s: s.eq(""), kind="stable"),
                                         width="stretch", hide_index=True,
                                         column_config={"score_alone": st.column_config.NumberColumn(
                                             format="%.2f", help="This column's value scored on its own with its part's method")})
            aff_d, aff_m = srow.get("score_iitm_affinity_display"), srow.get("comp_G16_iitm_affinity")
            if pd.notna(aff_d) and aff_d != aff_m:
                st.caption(f"G16 ★ IIT Madras affinity shown to the team includes past gifts to IITM ({aff_d:.0f}); "
                           f"the model only sees {aff_m:.0f}, without that item.")

    # ---- full score breakdown: every feature's push, and proof it adds up ----
    st.markdown("**Full score breakdown**")
    i = res["ids"].index(pid)
    row = res["X"].iloc[[i]]
    contrib = res["model"].predict(row, pred_contrib=True)[0]       # one push per feature + base (last)
    base, pushes = float(contrib[-1]), contrib[:-1]
    bd = pd.DataFrame({"feature": res["X"].columns,
                       "input": [rk.pretty(c) for c in res["X"].columns],
                       "value": [rk._fmt(v) for v in row.iloc[0].tolist()],
                       "push": pushes})
    bd = bd.reindex(bd["push"].abs().sort_values(ascending=False).index)
    left, right = st.columns([3, 2])
    with left:
        st.dataframe(bd.drop(columns="feature"), width="stretch", hide_index=True, height=min(38 + 35 * len(bd), 460),
                     column_config={"push": st.column_config.NumberColumn(
                         format="%+.3f", help="How much this feature moved the score (average person = 0)")})
    with right:
        shown = bd[bd["push"].abs() > 0.005].head(12)                   # 12 biggest pushes
        try:                                                            # newer Streamlit: keep our order
            st.bar_chart(shown, x="input", y="push", horizontal=True, sort="-push")
        except TypeError:                                               # older Streamlit: no sort option
            st.bar_chart(shown.set_index("input")["push"], horizontal=True)
        raw = float(res["model"].predict(row)[0])
        st.markdown(
            f"Sum of all pushes: **{pushes.sum():+.3f}**  \n"
            f"Model output − average ({base:.3f}): **{raw - base:+.3f}**  \n"
            f"Score shown in the list (rounded to 2 decimals): **{r['score']:+.2f}**")
        if abs(pushes.sum() - (raw - base)) < 1e-6 and abs(pushes.sum() - r["score"]) <= 0.005 + 1e-9:   # list score is rounded
            st.success("All three match: the score is exactly the sum of the pushes.")
        else:
            st.warning("The numbers don't match: something is off in the calculation.")
        st.caption(f"{int((pushes > 0).sum())} features pushed up, {int((pushes < 0).sum())} pushed down, "
                   f"{int((pushes == 0).sum())} had no effect for this person.")

    # ---- score by group: the same pushes, added up per group ----
    bd["group"] = [rk.group_of_feature(f, res.get("group_of")) for f in bd["feature"]]
    gp = bd.groupby("group")["push"].sum()
    lai = rk.lai_pushes(gp.to_frame().T).iloc[0]
    st.markdown("**Score by group**")
    st.caption("The pushes above, added up per group. Groups add up exactly to the score "
               f"({gp.sum():+.2f}). + raised the rank, − lowered it.")
    cols_lai = st.columns(len(lai))
    for col, (name, v) in zip(cols_lai, lai.items()):
        col.metric(name, f"{v:+.2f}")
    gpd = gp.rename("push").rename_axis("group").reset_index()
    gpd = gpd.reindex(gpd["push"].abs().sort_values(ascending=False).index)
    l3, r3 = st.columns([2, 3])
    l3.dataframe(gpd, width="stretch", hide_index=True, height=min(38 + 35 * len(gpd), 460),
                 column_config={"push": st.column_config.NumberColumn(format="%+.3f")})
    try:
        r3.bar_chart(gpd, x="group", y="push", horizontal=True, sort="-push")
    except TypeError:
        r3.bar_chart(gpd.set_index("group")["push"], horizontal=True)
    st.caption("Open a group to see which of its inputs moved the rank (they add up to the group's push).")
    for g, gpush in zip(gpd["group"], gpd["push"]):
        inner = bd[bd["group"] == g]
        inner = inner[inner["push"].abs() > 1e-9]
        if not len(inner):
            continue
        with st.expander(f"{g}: {gpush:+.2f}  ({len(inner)} input{'s' if len(inner) > 1 else ''})"):
            show = inner.assign(input=inner["feature"].map(rk.pretty))[["input", "value", "push"]]
            st.dataframe(show, width="stretch", hide_index=True,
                         column_config={"push": st.column_config.NumberColumn(format="%+.3f")})
            st.caption(f"Sum: {inner['push'].sum():+.3f}")

    # ---- text_score split by group (which parts of the text raised or lowered it) ----
    tp = res.get("text_parts")
    if tp is not None and "text_score" in res["X"].columns:
        parts = tp.iloc[i].dropna().sort_values(key=abs, ascending=False)
        st.markdown(f"**Text score breakdown** (text_score = {rk._fmt(res['X'].iloc[i]['text_score'])})")
        if parts.empty:
            st.caption("No text for this person.")
        else:
            st.caption("One logistic regression reads all text groups side by side. Each group's part is how "
                       "much it raised (+) or lowered (−) the text score. Groups with no text are not shown.")
            tpd = parts.rename("part").rename_axis("text group").reset_index()
            tpd["text group"] = [rk.group_of_feature("text_part_" + g) for g in tpd["text group"]]   # same names as the charts
            l2, r2 = st.columns([3, 2])
            l2.dataframe(tpd, width="stretch", hide_index=True, height=min(38 + 35 * len(tpd), 360),
                         column_config={"part": st.column_config.NumberColumn(format="%+.3f")})
            try:
                r2.bar_chart(tpd.head(10), x="text group", y="part", horizontal=True, sort="-part")
            except TypeError:
                r2.bar_chart(tpd.head(10).set_index("text group")["part"], horizontal=True)

    prof = res["people"][res["people"][rd.ID_COL] == pid].iloc[0]
    with st.expander("Profile data"):
        for col in res["people"].columns:
            v = prof[col]
            if col != rd.ID_COL and not (isinstance(v, float) and np.isnan(v)) and v != "":
                st.markdown(f"**{col.removesuffix('_text').replace('_', ' ')}:** {v}")

# ---- TAB 4: model ---------------------------------------------------------
with tab4:
    st.subheader("How well does it rank? (held-out people, 5-fold CV)")
    st.dataframe(res["cv"], width="stretch", hide_index=True,
                 column_config={k: st.column_config.NumberColumn(format="%.3f")
                                for k in res["cv"].columns if k != "model"})
    st.subheader("What drives the ranking")
    st.bar_chart(res["importance"].head(15).rename(index=rk.pretty))
    if res.get("coverage") is not None:
        cv_ = res["coverage"].copy()
        st.subheader("Where every input column goes")
        route = cv_.apply(lambda r: "score + embeddings" if r.scored and r.embedded else "score only" if r.scored else
                          "embeddings only" if r.embedded else "not scored (reason given)" if str(r.goes_to).startswith("not scored")
                          else "confidence input", axis=1)
        cv_.insert(1, "route", route)
        st.caption(f"{len(cv_)} columns · " + " · ".join(f"{k}: {v}" for k, v in route.value_counts().items()) +
                   f" · unassigned: {int((cv_.goes_to == 'UNASSIGNED').sum())}")
        st.dataframe(pd.crosstab(cv_.group, cv_.route), width="stretch")
        st.dataframe(cv_.drop(columns=["scored", "embedded"]), width="stretch", hide_index=True)

