"""
STAGE 1 — PREPARE FEATURES  (no donation labels, no model)
=========================================================
Turns the Block B data into scores and text vectors ONCE, and writes them to a folder you can open and check.

  1. leak guard        gifts to IIT Madras are removed (they are what we predict)
  2. scores            74 separate 0–10 scores (the model's inputs) + 19 group averages with confidence (for reading)
  3. text              every text column (and categories with no better/worse) -> one vector per text group

Output folder:
  features.parquet              one row per person: every score the model can use
  features_preview.csv          the same for the first 200 people (open in Excel)
  scores.csv                    74 scores, 19 group averages + confidence, display-only IITM affinity
  scoring_breakdown.csv         HOW every score was reached: field, value as written, conversion, points, formula
  column_coverage.csv           where EVERY input column goes (score / embeddings / confidence / not scored + why)
  feature_usage.csv             the same, one row per column in plain columns: taken in as, which scores, which text part
  number_columns_with_text.csv  cells in number columns that held words: what was read, or "unknown"
  text_vectors.npz              text vectors per person per text group (stage 2 makes the text score from these)
  embed_extras/                 project vectors, encoder, text chunks (project fit and the Pitch tab)
  meta.json                     settings used

Run:
  python prepare_features.py --people people.csv --projects projects.csv --out prepared/
  options: --spec blockb_variable_types.csv  --embedder st
  python prepare_features.py --usage        how each of the 587 columns is taken in, from the data types and
                                            scoring_config.yaml only (no data needed) -> feature_usage.csv
Re-scoring after editing scoring_config.yaml = rerun this step (no LLM calls).
Then: python train_model.py --prepared prepared/ --labels people.csv --projects projects.csv
"""
import argparse
import json
import os
import pickle
import re
import time

import numpy as np
import pandas as pd

import ranker as rk
import readers as rd
import scoring as sc
import text_model as tm

SCORE_PREFIXES = ("group_", "comp_")                     # model-usable scores (no *_display, no confidence)


# ============================================================================ which columns are text
def text_columns(people, spec, cfg):
    """Columns read by the text model: Text / List types, long free-text categories, and the categories with no
    better or worse value listed in scoring_config.yaml (to_embeddings)."""
    out = []
    for c in people.columns:
        if c in (rd.ID_COL, rd.DONATION_COL) or c.endswith(rd.SKIP):
            continue
        t = spec.get(c)
        if t is None:                                    # not in the data-type list: long strings count as text
            v = people[c].dropna().astype(str)
            if len(v) and v.str.len().mean() >= 40:
                out.append(c)
            continue
        base = t.split("/")[0].lower()
        if base in ("text", "list") or (t == "Categorical" and rd._free_text(people[c])):
            out.append(c)
    out += [c for c in cfg.get("to_embeddings", []) if c in people.columns and c not in out]
    if not cfg.get("embed_scored_text", True):           # each column in one place only
        scored = sc.scored_columns(cfg)
        out = [c for c in out if c not in scored]
    return out


# ============================================================================ how each column is taken in
USE_ORDER = ["Score + embeddings", "Score only", "Embeddings only", "Confidence only", "Not used (reason given)",
             "Unassigned"]


def usage_table(cov):
    """sc.coverage() in plain columns, one row per input column:
    taken in as · 0–10 scores it feeds · text part its words go to (embeddings) · other use (confidence / why not)."""
    rows = []
    for r in cov.itertuples(index=False):
        dd = [] if r.goes_to == "UNASSIGNED" else str(r.goes_to).split(" | ")
        scores = [d.replace(" score: ", " ").removeprefix("score: ") for d in dd
                  if "score:" in d and not d.startswith("not")]
        other = [d for d in dd if not ("score:" in d and not d.startswith("not")) and not d.startswith("embeddings")]
        emb = any(d.startswith("embeddings") for d in dd)
        used = ("Score + embeddings" if scores and emb else "Score only" if scores else "Embeddings only" if emb
                else "Not used (reason given)" if any(d.startswith("not scored") for d in dd)
                else "Confidence only" if any("confidence" in d for d in dd) else "Unassigned")
        rows.append({"column": r.column, "group": r.group, "data_type": r.data_type, "taken_in_as": used,
                     "scores": " | ".join(scores),
                     "text_part": tm.section_of(r.column, "groups").replace("_", " ") if emb else "",
                     "other_use": " | ".join(other)})
    return pd.DataFrame(rows)


def feature_usage(spec_path=rd.SPEC_FILE, cfg=None):
    """How each column of the data-type list is taken in, with no data: decided by the data types and
    scoring_config.yaml (+ the app's settings). One difference with a real build: a 'Categorical' column that
    turns out to hold sentences is also embedded then."""
    spec = rd.load_spec(spec_path)
    cols = list(spec)
    cfg = sc.route_text_numbers(cfg or sc.load_config(), cols, spec)
    text_cols = text_columns(pd.DataFrame(columns=cols), spec, cfg)
    return usage_table(sc.coverage(cols, spec, cfg, text_cols))


# ============================================================================ stage 1
def prepare(people, projects, spec_path=rd.SPEC_FILE, embedder="tfidf", log=print):
    raw = people.reset_index(drop=True)
    people, n_masked = rk.mask_leaks(raw)
    log(f"  leak guard: removed {n_masked} mentions of gifts to IIT Madras")
    ids = people[rd.ID_COL].tolist()
    spec, cfg = rd.load_spec(spec_path), sc.load_config()
    cfg = sc.route_text_numbers(cfg, list(raw.columns), spec)   # Text/List columns no part names: scored by kind
    log(f"  text with numbers: {len(cfg.get('_routed') or {})} Text/List columns routed to scores by kind of amount")

    # 1) scores (the leak guard's removed gifts feed only the display-only "has donated to IIT Madras" item)
    log(f"  scoring {len(people):,} people: 74 scores each (about 1 min per 1,000 people)…")
    scores, breakdown = sc.score_all(people, raw, cfg)
    text_cols = text_columns(people, spec, cfg)
    cover = sc.coverage(list(raw.columns), spec, cfg, text_cols)
    log(f"  scores: {sum(c.startswith('comp_G') for c in scores.columns)} separate scores, "
        f"{sum(c.startswith('group_') for c in scores.columns)} group averages | coverage: {int(cover.scored.sum())} columns scored, "
        f"{int(cover.embedded.sum())} embedded, {int((cover.goes_to == 'UNASSIGNED').sum())} unassigned")

    # 2) text -> one vector per text group (the text score itself needs labels: stage 2)
    log(f"  turning {len(text_cols)} text columns into vectors ({'fast stand-in' if embedder == 'tfidf' else 'sentence-transformer, slow on CPU'})…")
    sec_vecs, proj_vecs, encoder = tm.embed_all(people[[rd.ID_COL] + text_cols], text_cols, projects, embedder, mode="groups")

    features = scores[[c for c in scores.columns if c.startswith(SCORE_PREFIXES) and not c.endswith("_display")]] \
        .astype(float).reset_index(drop=True)
    return dict(people=people, ids=ids, features=features, cats=[], sec_vecs=sec_vecs, proj_vecs=proj_vecs,
                encoder=encoder, scores=scores, breakdown=breakdown, coverage=cover, n_masked=n_masked, text_cols=text_cols)


# ============================================================================ check: words in number columns
UNIT_WORDS = r"(?i)\b(?:rs|inr|crores?|cr|lakhs?|lacs?|million|mn|billion|bn|thousand|k|x|times|approx\.?|about|around|~)\b"


def number_text_check(people, spec_path=rd.SPEC_FILE):
    """Cells in Numeric columns that hold words instead of a plain number, and what was read from them."""
    spec = rd.load_spec(spec_path)
    rows = []
    for c, t in spec.items():
        if c not in people.columns or not str(t).startswith("Numeric"):
            continue
        is_list = str(t) != "Numeric"                    # list items carry labels: flag only when no number at all
        for pid, v in zip(people[rd.ID_COL], people[c]):
            if not isinstance(v, str) or not v.strip():
                continue
            words = re.sub(r"(?i)\b(?:FY|CY|AY)\s*'?\d{2,4}(?:[-–/]\d{2,4})?", " ", v)
            words = re.sub(UNIT_WORDS, " ", re.sub(r"[\d.,₹$%()+\-–/:;•\s]", " ", words)).strip()
            if not re.search(r"[A-Za-z]{2,}", words):
                continue                                 # a plain number or amount
            x = rd.number(v)
            glued = rd.strip_names(v) != v               # a number inside a name was ignored
            if is_list and x == x and not glued:
                continue
            rows.append({rd.ID_COL: pid, "column": c, "data_type": t, "as_written": v[:200],
                         "read_as": "blank (unknown)" if x != x else x,
                         "note": ("digits inside a name ignored; " if glued else "") +
                                 ("no number written: left unknown" if x != x else "number read from text: check it")})
    return pd.DataFrame(rows)


# ============================================================================ save / load the folder
def save_prepared(prep, out):
    os.makedirs(os.path.join(out, "embed_extras"), exist_ok=True)
    f = prep["features"].copy()
    f.insert(0, rd.ID_COL, prep["ids"])
    f.to_parquet(os.path.join(out, "features.parquet"), index=False)
    f.head(200).to_csv(os.path.join(out, "features_preview.csv"), index=False)
    prep["scores"].to_csv(os.path.join(out, "scores.csv"), index=False)
    prep["breakdown"].to_csv(os.path.join(out, "scoring_breakdown.csv"), index=False)
    prep["coverage"].to_csv(os.path.join(out, "column_coverage.csv"), index=False)
    usage_table(prep["coverage"]).to_csv(os.path.join(out, "feature_usage.csv"), index=False)
    chk = number_text_check(prep["people"])
    chk.to_csv(os.path.join(out, "number_columns_with_text.csv"), index=False)
    print(f"  number columns with text instead of a number: {len(chk)} cells -> number_columns_with_text.csv")

    keep = [c for c in [rd.ID_COL, rd.DONATION_COL] + rk.WEALTH_COLS if c in prep["people"].columns]
    prep["people"][keep].astype({c: "string" for c in keep if c != rd.DONATION_COL}).to_parquet(
        os.path.join(out, "people_core.parquet"), index=False)

    keys = list(prep["sec_vecs"].keys())
    pids = sorted({k[0] for k in keys}, key=prep["ids"].index)
    secs = sorted({k[1] for k in keys})
    p_ix, s_ix = {p: i for i, p in enumerate(pids)}, {s: i for i, s in enumerate(secs)}
    np.savez_compressed(os.path.join(out, "text_vectors.npz"),
                        pid=np.array(pids, dtype=object), sec=np.array(secs, dtype=object),
                        p=np.array([p_ix[k[0]] for k in keys]), s=np.array([s_ix[k[1]] for k in keys]),
                        v=np.stack([prep["sec_vecs"][k] for k in keys]).astype(np.float32) if keys else np.zeros((0, 1)))

    enc = prep["encoder"]
    chunks, cvecs = getattr(enc, "chunks", None), getattr(enc, "chunk_vecs", None)
    enc.chunks, enc.chunk_vecs = None, None
    with open(os.path.join(out, "embed_extras", "encoder.pkl"), "wb") as fh:
        pickle.dump(enc, fh)
    enc.chunks, enc.chunk_vecs = chunks, cvecs
    np.save(os.path.join(out, "embed_extras", "project_vectors.npy"), prep["proj_vecs"].astype(np.float32))
    if chunks is not None:
        chunks.to_parquet(os.path.join(out, "embed_extras", "chunks.parquet"), index=False)
        np.save(os.path.join(out, "embed_extras", "chunk_vectors.npy"), cvecs.astype(np.float16))
    with open(os.path.join(out, "meta.json"), "w") as fh:
        json.dump(dict(n_people=len(prep["ids"]), n_masked=prep["n_masked"], embedder=enc.kind, text_cols=prep["text_cols"],
                       scoring_version=str(prep["scores"]["scoring_version"].iloc[0]),
                       created=time.strftime("%Y-%m-%d %H:%M")), fh, indent=1)


def load_prepared(out, labels=None):
    """Read a prepared folder back. labels: optional DataFrame with person_id + donation column, merged by person_id."""
    f = pd.read_parquet(os.path.join(out, "features.parquet"))
    ids = f.pop(rd.ID_COL).tolist()
    people = pd.read_parquet(os.path.join(out, "people_core.parquet"))
    if labels is not None:
        people = people.drop(columns=[rd.DONATION_COL], errors="ignore").merge(
            labels[[rd.ID_COL, rd.DONATION_COL]], on=rd.ID_COL, how="left")
    z = np.load(os.path.join(out, "text_vectors.npz"), allow_pickle=True)
    pid, sec = z["pid"], z["sec"]
    sec_vecs = {(pid[p], sec[s]): v.astype(np.float32) for p, s, v in zip(z["p"], z["s"], z["v"])}
    with open(os.path.join(out, "embed_extras", "encoder.pkl"), "rb") as fh:
        enc = pickle.load(fh)
    cp = os.path.join(out, "embed_extras", "chunks.parquet")
    if os.path.exists(cp):
        enc.chunks = pd.read_parquet(cp)
        enc.chunk_vecs = np.load(os.path.join(out, "embed_extras", "chunk_vectors.npy")).astype(np.float32)
    return dict(people=people, ids=ids, features=f, cats=[], sec_vecs=sec_vecs,
                proj_vecs=np.load(os.path.join(out, "embed_extras", "project_vectors.npy")), encoder=enc,
                scores=pd.read_csv(os.path.join(out, "scores.csv")),
                breakdown=pd.read_csv(os.path.join(out, "scoring_breakdown.csv")),
                coverage=pd.read_csv(os.path.join(out, "column_coverage.csv")),
                n_masked=json.load(open(os.path.join(out, "meta.json")))["n_masked"],
                text_cols=json.load(open(os.path.join(out, "meta.json"))).get("text_cols"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--people", help="people CSV: person_id + Block B variables (donation column optional)")
    ap.add_argument("--projects", default=None, help="projects CSV (title, description) — embedded in the same space")
    ap.add_argument("--spec", default=rd.SPEC_FILE)
    ap.add_argument("--embedder", choices=["tfidf", "st"], default="tfidf")
    ap.add_argument("--out", default="prepared")
    ap.add_argument("--usage", action="store_true", help="only write feature_usage.csv: how each column is taken in")
    a = ap.parse_args()
    if a.usage:
        u = feature_usage(a.spec)
        u.to_csv("feature_usage.csv", index=False)
        print(f"{len(u)} columns:\n" + u["taken_in_as"].value_counts().reindex(USE_ORDER).dropna().astype(int)
              .to_string() + "\nWrote feature_usage.csv")
        return
    if not a.people:
        ap.error("--people is required (or --usage)")
    t0 = time.time()
    people = pd.read_csv(a.people)
    projects = pd.read_csv(a.projects) if a.projects else pd.DataFrame(columns=["project_id", "title", "description", "donor_ids"])
    print(f"Preparing features for {len(people)} people")
    save_prepared(prepare(people, projects, a.spec, a.embedder), a.out)
    print(f"\nWrote {a.out}/ in {time.time() - t0:.0f}s:")
    for fn in sorted(os.listdir(a.out)):
        p = os.path.join(a.out, fn)
        if os.path.isfile(p):
            print(f"  {fn:30s} {os.path.getsize(p) / 1e6:7.1f} MB")


if __name__ == "__main__":
    main()
