"""
TEXT MODEL — text columns -> meaning
====================================
Embeddings (tf-idf stand-in or sentence-transformer), one vector per text group, the text score
(one logistic regression, out-of-fold, split into one part per group), and project fit
(best matching sentence between a project and a person).
"""
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import readers as rd
import ranker as rk

# ============================================================================
# 3. TEXT -> CHUNKS -> EMBEDDINGS -> SECTION VECTORS
# ============================================================================
CHUNK_CHARS = 1500    # TF-IDF stand-in: reads any length, chunks only group the text
CHUNK_TOKENS = 250    # sentence-transformer: all-MiniLM-L6-v2 reads at most 256 tokens (2 of them special) and
                      # silently DROPS the rest. Counted with its own tokenizer, because characters per token vary
                      # (about 570-800 characters fit, depending on names and numbers in the text).


def _char_sizes(texts):
    return [len(t) for t in texts]


def _token_sizes(texts):
    """Tokens each text takes in the sentence-transformer, without the 2 special tokens."""
    if not texts:                      # the tokenizer raises IndexError on an empty list
        return []
    return [len(ids) for ids in _st_model().tokenizer(list(texts), add_special_tokens=False)["input_ids"]]


def make_chunks(parts, limit=CHUNK_CHARS, size=_char_sizes):
    """Join parts with '. ' into chunks of at most `limit`, measured by `size` (characters or tokens).
    A part longer than `limit` on its own is cut at word boundaries, so nothing goes past the encoder's limit."""
    pieces = []
    for part, n in zip(parts, size(parts)):
        if n <= limit:
            pieces.append((part, n))
            continue
        words, cur, cur_n = part.split(), [], 0
        for w, m in zip(words, size(words)):
            if cur and cur_n + m + 1 > limit:
                pieces.append((" ".join(cur), cur_n))
                cur, cur_n = [], 0
            cur_n += m + (1 if cur else 0)
            cur.append(w)
        if cur:
            pieces.append((" ".join(cur), cur_n))
    chunks, cur, cur_n = [], "", 0
    for part, n in pieces:                      # ". " costs 2 characters or 1 token: count 2 to be safe
        if cur and cur_n + n + 2 > limit:
            chunks.append(cur)
            cur, cur_n = part, n
        else:
            cur, cur_n = (f"{cur}. {part}", cur_n + n + 2) if cur else (part, n)
    if cur:
        chunks.append(cur)
    return chunks


_ST = {}


def _st_model():
    """Load the sentence-transformer ONCE (it used to be reloaded for every call) and keep it out of the saved encoder."""
    if "m" not in _ST:
        from sentence_transformers import SentenceTransformer
        _ST["m"] = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _ST["m"]


class Encoder:
    """Turns text into normalized vectors. Saved after training so a NEW project
    description can be embedded later in exactly the same vector space."""
    def __init__(self, kind):
        self.kind, self.vec, self.svd = kind, None, None

    def fit(self, texts):
        if self.kind == "tfidf":                                     # stand-in, no download
            from sklearn.decomposition import TruncatedSVD
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
            X = self.vec.fit_transform(texts)
            self.svd = TruncatedSVD(n_components=min(96, X.shape[1] - 1), random_state=0).fit(X)
        return self

    def coverage(self, text):
        """Share of meaningful words in `text` that the stand-in encoder knows.
        The TF-IDF stand-in ignores unknown words; a real model (st) knows them all."""
        if self.kind == "st":
            return 1.0, []
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        words = [w for w in self.vec.build_analyzer()(text)
                 if " " not in w and w not in ENGLISH_STOP_WORDS]
        unknown = list(dict.fromkeys(w for w in words if w not in self.vec.vocabulary_))
        return (1 - len(unknown) / len(words) if words else 0.0), unknown

    def encode(self, texts):
        if self.kind == "st":
            return _st_model().encode(list(texts), normalize_embeddings=True, batch_size=64)
        v = self.svd.transform(self.vec.transform(texts))
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


# HOW TEXT BECOMES MODEL INPUT  (TEXT_MODE)
#   "groups"   (default) text columns are grouped by the first words of their name
#              (family_wealth_*, personal_giving_*, iitm_alumni_* ...). One vector per group,
#              the group vectors are put SIDE BY SIDE and ONE logistic regression turns them into
#              ONE text_score. The score splits back into one part per group (for the "why").
#   "combined" all of a person's text averaged into ONE vector -> one logistic regression -> text_score
#   "columns"  old behaviour: every text column is its own section with its own logistic regression
TEXT_MODE = "groups"


TEXT_GROUP_WORDS = 2       # group = first 2 words of the column name ("family_wealth_trust_names" -> "family_wealth")


TEXT_GROUPS = None         # or your own mapping {column: group}; columns not in it fall back to the rule above


TEXT_GROUPING = "g19"      # "g19": text grouped by the 19 groups of the IC&SR table (G01 ... G19), the same groups
                           #        as the scores, so each group has its scores + one text part
                           # "prefix": by the first TEXT_GROUP_WORDS words of the column name (47 groups)


                                # (text_part_family_wealth, ...). Tested on 1,000 Block B people, 4 splits:
                                # NDCG@20 0.716 vs 0.691 with text_score alone, 0.701 one-model-per-column.
TEXT_LR_C = {"groups": 0.3, "combined": 1.0, "columns": 1.0}   # logistic-regression strength (smaller = more cautious)


def section_of(col, mode=None):
    mode = mode or TEXT_MODE
    base = col[:-5] if col.endswith("_text") else col           # "career_history_text" -> "career_history"
    if mode == "columns":
        return base
    if TEXT_GROUPS and col in TEXT_GROUPS:
        return TEXT_GROUPS[col]
    if TEXT_GROUPING == "g19":
        g = rk.group_of_feature(col)                             # "G04 Personal wealth"
        if g.startswith("G"):
            return re.sub(r"\W+", "_", g).strip("_")              # "G04_Personal_wealth"
    return "_".join(base.split("_")[:TEXT_GROUP_WORDS])


def embed_all(people, text_cols, projects, kind, mode=None):
    """Embed person chunks AND project descriptions in one go (same vector space).
    Each section's text = its columns written as 'field name: value', so the embedding knows
    what each piece of text is about. One vector per (person, section) = average of its chunks."""
    mode = mode or TEXT_MODE
    secs = {c: section_of(c, mode) for c in text_cols}
    limit, size = (CHUNK_TOKENS, _token_sizes) if kind == "st" else (CHUNK_CHARS, _char_sizes)
    rows = []
    for pid, *texts in people[[rd.ID_COL] + text_cols].itertuples(index=False):
        parts = {}
        for col, text in zip(text_cols, texts):
            if isinstance(text, str) and text.strip():
                text = re.sub(r"\s*<br\s*/?>\s*", " ", text)
                pieces = [p.strip(" ;") for p in re.split(r"\s*•\s*|(?<=\.)\s+", text) if p.strip(" ;")]
                if mode != "columns":
                    pieces[0] = f"{rk._label(col, secs[col])}: {pieces[0]}"
                parts.setdefault(secs[col], []).extend(pieces)
        for sec, pcs in parts.items():
            rows += [(pid, sec, c) for c in make_chunks(pcs, limit, size)]
    chunks = pd.DataFrame(rows, columns=[rd.ID_COL, "section", "text"])
    proj_text = (projects["title"].fillna("") + ". " + projects["description"].fillna("")).tolist()
    all_text = chunks["text"].tolist() + proj_text
    encoder = Encoder(kind).fit(all_text)
    vecs = encoder.encode(all_text)
    chunk_vecs, proj_vecs = vecs[:len(chunks)], vecs[len(chunks):]

    sec_vecs = {}
    chunks["i"] = np.arange(len(chunks))
    for (pid, sec), g in chunks.groupby([rd.ID_COL, "section"]):
        v = chunk_vecs[g["i"].to_numpy()].mean(axis=0)
        sec_vecs[(pid, sec)] = v / (np.linalg.norm(v) + 1e-9)
    encoder.chunks = chunks[[rd.ID_COL, "section", "text"]].reset_index(drop=True)   # kept for project fit
    encoder.chunk_vecs = chunk_vecs                                                 # and evidence sentences
    print(f"  {len(text_cols)} text columns -> {len(set(secs.values()))} sections | "
          f"{len(chunks)} chunks -> {len(sec_vecs)} section vectors; "
          f"{len(proj_vecs)} project vectors ({vecs.shape[1]} numbers each)")
    return sec_vecs, proj_vecs, encoder


# ============================================================================
# 4. TEXT SCORES (logistic regression, out-of-fold)
# ============================================================================
def text_features(ids, sec_vecs, folds, target, mode=None):
    """Returns (features for LambdaRank, per-group parts of text_score for explanations or None)."""
    mode = mode or TEXT_MODE
    if not sec_vecs:
        return pd.DataFrame(index=range(len(ids))), None
    if mode == "columns":
        return section_scores(ids, sec_vecs, folds, target), None

    dim = next(iter(sec_vecs.values())).shape[0]
    sections = sorted({s for _, s in sec_vecs})
    pos = {pid: i for i, pid in enumerate(ids)}
    S = np.zeros((len(ids), len(sections), dim))             # person x section x vector
    for (pid, sec), v in sec_vecs.items():
        S[pos[pid], sections.index(sec)] = v
    filled = np.abs(S).sum(axis=2) > 0                         # person x section: has text there?
    has = filled.any(axis=1)

    if mode == "combined":
        prof = S.sum(axis=1)
        prof[has] /= np.linalg.norm(prof[has], axis=1, keepdims=True)
        X = prof
    else:                                                      # groups: side by side
        X = np.concatenate([S.reshape(len(ids), -1), filled.astype(float)], axis=1)

    score = np.full(len(ids), np.nan)
    parts = np.full((len(ids), len(sections)), np.nan)
    for k in range(rd.N_FOLDS):
        tr, te = has & (folds != k), has & (folds == k)
        if target[tr].sum() >= 5 and te.any():
            lr = LogisticRegression(C=TEXT_LR_C[mode], class_weight="balanced", max_iter=3000).fit(X[tr], target[tr])
            score[te] = lr.predict_proba(X[te])[:, 1]
            if mode == "groups":                              # logit = intercept + sum of group parts
                w = lr.coef_[0]
                wv = w[:len(sections) * dim].reshape(len(sections), dim)
                wf = w[len(sections) * dim:]
                parts[te] = np.einsum("nsd,sd->ns", S[te], wv) + filled[te] * wf
    out = pd.DataFrame({"text_score": score, "text_sections_filled": filled.sum(axis=1)})
    part_df = (pd.DataFrame(parts, columns=sections).where(filled) if mode == "groups" else None)
    return out, part_df


def section_scores(ids, sec_vecs, folds, target):
    """TEXT_MODE "columns": one logistic regression per section -> {section}_score + {section}_filled."""
    out = {}
    if not sec_vecs:                       # input has no text columns
        return pd.DataFrame(index=range(len(ids)))
    dim = next(iter(sec_vecs.values())).shape[0]
    for sec in sorted({s for _, s in sec_vecs}):
        has = np.array([(pid, sec) in sec_vecs for pid in ids])
        X = np.zeros((len(ids), dim))
        for i, pid in enumerate(ids):
            if has[i]:
                X[i] = sec_vecs[(pid, sec)]
        col = np.full(len(ids), np.nan)
        for k in range(rd.N_FOLDS):
            tr, te = has & (folds != k), has & (folds == k)
            if target[tr].sum() >= 5 and te.any():
                lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(X[tr], target[tr])
                col[te] = lr.predict_proba(X[te])[:, 1]
        out[f"{sec}_score"] = col
        out[f"{sec}_filled"] = has.astype(int)
    return pd.DataFrame(out)


# ============================================================================
# 5. PROJECT FIT (descriptions only -> no leakage)
# ============================================================================
# PROJECT FIT is measured on a person's individual text chunks, not their averaged profile, so one
# strong signal ("trustee of a health NGO") isn't diluted by 40 unrelated sections. Chunks from
# sections about causes, giving and ties count fully; others slightly less. The best-matching
# sentence is kept as EVIDENCE, so the team sees why a person fits a project.
FIT_STRONG_SECTIONS = ("personal_cause", "personal_family", "institutional", "nonprofit", "academic",
                       "iitm", "company_csr", "personal_speaking", "personal_social", "family_wealth",
                       # the same, with text grouped by the 19 groups: family wealth, university, institutional
                       # giving, visibility (speaking), IITM, causes, personal giving, social profiles
                       "G06", "G12", "G13", "G14", "G16", "G17", "G18", "G19")


FIT_OTHER_WEIGHT = 0.85      # weight for chunks from all other sections


def _chunk_weights(sections):
    return np.where(pd.Series(sections).str.startswith(FIT_STRONG_SECTIONS), 1.0, FIT_OTHER_WEIGHT)


def _best_sentence(encoder, chunk_text, target_vec):
    """The sentence of a chunk that matches the target best (shortened for display)."""
    pieces = [p.strip() for p in re.split(r"(?<=\.)\s+|\s*;\s*", chunk_text) if len(p.strip()) > 15][:25]
    if not pieces:
        return chunk_text[:200]
    best = pieces[int(np.argmax(encoder.encode(pieces) @ target_vec))]
    return best if len(best) <= 200 else best[:197] + "…"


def explain_fit(encoder, row, text_cols, target_vec, k=3, min_sim=0.05):
    """Why one person fits a project: their `k` profile items closest in meaning to the project, each from a
    DIFFERENT field, labelled with its group and field. Items are the bullets of their text fields.
    Returns a list of dicts: group, field, text, sim (best first)."""
    items = []
    for c in text_cols:
        v = row.get(c)
        if not isinstance(v, str) or not v.strip():
            continue
        v = re.sub(r"\s*<br\s*/?>\s*", " ", v)
        for piece in re.split(r"\s*•\s*", v):
            piece = piece.strip(" ;")
            if len(piece) > 12:
                items.append((c, piece))
    if not items:
        return []
    sims = encoder.encode([p for _, p in items]) @ target_vec
    order = [j for j in np.argsort(-sims) if sims[j] >= min_sim]
    key = lambda s: re.sub(r"[^a-z ]", "", s.lower())[:60]         # the same fact repeated in another field
    out, groups, fields, seen = [], set(), set(), set()
    for diverse in (True, False):                                 # first one item per group, then fill
        for j in order:
            c, piece = items[j]
            g = rk.group_of_feature(c)
            if c in fields or key(piece) in seen or (diverse and g in groups):
                continue
            groups.add(g); fields.add(c); seen.add(key(piece))
            out.append(dict(group=g, field=c.replace("_", " "),
                            text=piece if len(piece) <= 220 else piece[:217] + "…", sim=float(sims[j])))
            if len(out) == k:
                return sorted(out, key=lambda m: -m["sim"])
    return sorted(out, key=lambda m: -m["sim"])


def match_text(encoder, pids, target_vec, evidence_for=None):
    """Fit of each person in `pids` to one text (a new project): best weighted chunk similarity,
    plus the matching sentence. The sentence (slower) is only worked out for people in `evidence_for`
    (all of `pids` if None). Returns (fit array with NaN for people without text, evidence list)."""
    ch = encoder.chunks
    sims = (encoder.chunk_vecs @ target_vec) * _chunk_weights(ch["section"])
    df = pd.DataFrame({"pid": ch[rd.ID_COL], "sim": sims, "i": np.arange(len(ch))})
    best = df.loc[df.groupby("pid")["sim"].idxmax()].set_index("pid")
    want = set(pids) if evidence_for is None else set(evidence_for)
    fit, ev = [], []
    for p in pids:
        if p in best.index:
            fit.append(best.at[p, "sim"])
            ev.append(_best_sentence(encoder, ch.at[int(best.at[p, "i"]), "text"], target_vec) if p in want else "")
        else:
            fit.append(np.nan)
            ev.append("")
    return np.array(fit, dtype=float), ev


def project_fit(ids, sec_vecs, proj_vecs, projects, top_n=3, encoder=None):
    """For every person and project: fit = best similarity between the project description and one of
    the person's text chunks (weighted by section). Returns
      feats    : project_fit_max, project_fit_top5_mean (not used for ranking by default)
      best     : top projects, e.g. "Medical devices lab 2019 (P042) 0.61; ..."  (one per theme)
      profiles : averaged profile vectors (kept for compatibility)
      has      : who has any text
      evidence : the sentence from the person's profile that matched their best project
    Falls back to averaged profiles if no chunk vectors are available."""
    dim = proj_vecs.shape[1]
    prof = np.zeros((len(ids), dim))
    pos = {p: i for i, p in enumerate(ids)}
    for (pid, _), v in sec_vecs.items():
        prof[pos[pid]] += v
    has = np.linalg.norm(prof, axis=1) > 0
    prof[has] /= np.linalg.norm(prof[has], axis=1, keepdims=True)

    best_chunk = None
    if encoder is not None and getattr(encoder, "chunk_vecs", None) is not None and len(encoder.chunks):
        ch = encoder.chunks
        sims_c = (encoder.chunk_vecs @ proj_vecs.T) * _chunk_weights(ch["section"])[:, None]   # chunks x projects
        rows = ch[rd.ID_COL].map(pos).to_numpy()
        sims = np.full((len(ids), len(projects)), -np.inf)
        best_chunk = np.full((len(ids), len(projects)), -1)
        order = np.argsort(rows, kind="stable")
        r_sorted, s_sorted = rows[order], sims_c[order]
        starts = np.r_[0, np.flatnonzero(np.diff(r_sorted)) + 1]
        for st, en in zip(starts, np.r_[starts[1:], len(r_sorted)]):
            block = s_sorted[st:en]
            arg = block.argmax(axis=0)
            sims[r_sorted[st]] = block[arg, np.arange(block.shape[1])]
            best_chunk[r_sorted[st]] = order[st:en][arg]
        sims[~has] = np.nan
    else:
        sims = prof @ proj_vecs.T

    s0 = np.nan_to_num(sims, nan=-1.0)
    top5 = np.sort(s0, axis=1)[:, -5:]
    feats = pd.DataFrame({"project_fit_max": s0.max(axis=1), "project_fit_top5_mean": top5.mean(axis=1)})
    feats.loc[~has, :] = np.nan

    titles = projects["title"].fillna("").to_numpy()
    theme = pd.Series(titles).str.replace(r"\s+\d{4}$", "", regex=True).to_numpy()   # one project per theme
    pid_col = projects["project_id"].astype(str).to_numpy() if "project_id" in projects else np.arange(len(projects)).astype(str)
    best, evidence = [], []
    for i, ok in enumerate(has):
        if not ok:
            best.append("")
            evidence.append("")
            continue
        seen, picks = set(), []
        for j in np.argsort(-s0[i]):
            if theme[j] not in seen:
                seen.add(theme[j])
                picks.append(j)
            if len(picks) == top_n:
                break
        best.append("; ".join(f"{titles[j]} ({pid_col[j]}) {s0[i, j]:.2f}" for j in picks))
        if best_chunk is not None and best_chunk[i, picks[0]] >= 0:
            evidence.append(_best_sentence(encoder, encoder.chunks.at[int(best_chunk[i, picks[0]]), "text"],
                                           proj_vecs[picks[0]]))
        else:
            evidence.append("")
    return feats, best, prof, has, evidence


if __name__ == "__main__":
    print(__doc__.strip().splitlines()[0] if __doc__ else __name__)
    print("\nThis file is a library used by the others; it has nothing to run on its own.\n"
          "To get results run one of:\n"
          "  python train_model.py                 (whole pipeline on the test data, prints the results)\n"
          "  streamlit run app.py                  (the web page)\n"
          "  python test_scoring.py                (checks)")
