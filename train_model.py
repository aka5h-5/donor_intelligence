"""
STAGE 2 — TRAIN THE MODEL  (needs the donation labels)
=====================================================
Reads the stage 1 folder (or runs stage 1 first) and:

  1. labels        donation grade 0–4 from total_donated
  2. text score    one logistic regression on the text vectors, out-of-fold -> text_score + one part per text group
  3. model inputs  74 separate scores (from numbers AND amounts read from text) + 21 text inputs
                   (text_score, groups with text, one text part per group of the 19)
  4. LambdaRank    LightGBM, 5 seeds, scores can never lower the rank (monotone)
  5. test table    Random order / Wealth list / Our method (5-fold, NDCG)
  6. output        ranked nurture list with band, percentile, score, why, score from numbers / from text,
                   score by group, best-fit projects; drivers.csv = what moves the ranking over everyone

Run:
  python train_model.py --prepared prepared/ --labels people.csv --projects projects.csv
  python train_model.py --people people.csv --projects projects.csv            (stage 1 + 2 in one go)
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import prepare_features as pf
import layer3 as l3
import settings
import ranker as rk
import readers as rd
import text_model as tm

INPUTS = "parts"
INPUT_SETS = {
    "parts": "74 separate scores + text",
    "components": "74 scores + 19 group averages + text",
    "groups": "19 group averages + text",
}


def select_inputs(F, inputs):
    """Which prepared score columns the model sees."""
    pick = {"parts": ("comp_G",), "components": ("group_", "comp_G"), "groups": ("group_",)}
    return [c for c in F.columns if c.startswith(pick[inputs])]


def train(prep, projects, inputs=None, log=print):
    inputs = inputs or INPUTS
    settings.apply(settings.load_config())      # grades, bands and Layer 3 numbers from scoring_config.yaml (+ app changes)
    people, ids = prep["people"], prep["ids"]
    n_backed, total, y, basis = rk.make_labels(people, projects)
    log(f"  labels from {basis}: grades {{{', '.join(f'{int(k)}: {int(v)}' for k, v in pd.Series(y).value_counts().sort_index().items())}}}")
    folds = np.zeros(len(y), dtype=int)
    for k, (_, te) in enumerate(StratifiedKFold(rd.N_FOLDS, shuffle=True, random_state=0).split(y, y)):
        folds[te] = k

    # text score (out-of-fold) + project fit
    T, parts = tm.text_features(ids, prep["sec_vecs"], folds, (y >= 1).astype(int), mode="groups")
    T = pd.concat([T, parts.add_prefix("text_part_")], axis=1)
    _, best_fit, profiles, has_profile, fit_evidence = tm.project_fit(ids, prep["sec_vecs"], prep["proj_vecs"], projects,
                                                                      encoder=prep["encoder"])
    use = select_inputs(prep["features"], inputs)
    X = pd.concat([prep["features"][use].reset_index(drop=True), T.reset_index(drop=True)], axis=1)
    log(f"  model inputs: {INPUT_SETS[inputs]} -> {X.shape[1]} columns = {len(use)} scores + {T.shape[1]} text")

    # test: random order / wealth list (no model) / our method
    log(f"  testing: {rd.N_FOLDS} folds × {rk.N_SEEDS} models…")
    rows = rk.baseline_rows(people, y, folds)
    r = rk.evaluate(f"Our method: {INPUT_SETS[inputs]}", y, rk.cv_lambdarank(X, y, folds), folds)
    rows.append(r)
    log(f"  our method: {rk.ndcg_col(pd.DataFrame([r]))} {r[rk.ndcg_col(pd.DataFrame([r]))]:.3f}")
    cv = pd.DataFrame(rows)
    cv.insert(1, "model settings", cv.pop("model settings").fillna(f"default; {rk.N_SEEDS}-seed average"))

    # final model + readable output
    log("  training the final model and writing the reasons…")
    final = rk.fit_ensemble(X, y)
    score, pct, band, base = rk.friendly_scores(final, X)
    P = rk.push_table(final, X)                                       # every input's push for every person
    G = rk.group_pushes(final, X, {}, P=P).round(3)                   # score by group (adds up to the score)
    K = rk.kind_pushes(P).reindex(columns=[rk.KIND_NUMBERS, rk.KIND_TEXT, rk.KIND_TEXT_ALL], fill_value=0.0)   # score from numbers / text (adds up too)
    ranked = pd.concat([pd.DataFrame({rd.ID_COL: ids, "projects_backed": n_backed, "total_donated": total, "label": y,
                                      "band": band, "percentile": pct, "score": np.round(score, 2),
                                      "from_numbers": K[rk.KIND_NUMBERS].round(2).to_numpy(),
                                      "from_text": (K[rk.KIND_TEXT] + K[rk.KIND_TEXT_ALL]).round(2).to_numpy(),
                                      "top_group": G.idxmax(axis=1).to_numpy(),
                                      "why": rk.reasons(final, X, text_parts=parts),
                                      "best_fit_project_themes": best_fit, "fit_evidence": fit_evidence}), G], axis=1)
    ranked = ranked.sort_values("score", ascending=False).reset_index(drop=True)
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    imp = pd.Series(final.feature_importance(), index=X.columns).sort_values(ascending=False)
    by_input, by_group = rk.drivers(P, X)
    # Layer 3 cross-block scores (display only, never model inputs: they use the donation grade)
    L3, L3_detail = l3.compute(prep["scores"], prep["people"], ranked, prep["breakdown"])
    ranked = ranked.merge(L3[[rd.ID_COL, l3.OVERALL_NAME]], on=rd.ID_COL, how="left")
    return dict(layer3=L3, layer3_detail=L3_detail, ranked=ranked, cv=cv, X=X, model=final, text_parts=parts, group_pushes=G, group_of={},
                importance=imp, pushes=P, drivers=by_input, drivers_by_group=by_group, encoder=prep["encoder"], base=base, ids=ids, profiles=profiles, has_profile=has_profile,
                label_basis=basis, scores=prep["scores"], breakdown=prep["breakdown"], coverage=prep["coverage"], inputs=inputs,
                profile=prep["people"] if prep["people"].shape[1] > 10 else None,        # after the leak guard
                text_cols=prep.get("text_cols"))


def run(people, projects, spec_path=rd.SPEC_FILE, embedder="tfidf", inputs=None, log=print):
    """Stage 1 + stage 2 in one go (used by the app)."""
    return train(pf.prepare(people, projects, spec_path, embedder, log=log), projects, inputs=inputs, log=log)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepared", default=None, help="folder from prepare_features.py (stage 2 only)")
    ap.add_argument("--people", default=None, help="people CSV (runs stage 1 + 2)")
    ap.add_argument("--labels", default=None, help="CSV with person_id + donation column (with --prepared)")
    ap.add_argument("--projects", default=None, help="projects CSV (title, description, donor_ids)")
    ap.add_argument("--embedder", choices=["tfidf", "st"], default="tfidf")
    ap.add_argument("--inputs", choices=list(INPUT_SETS), default=INPUTS, help="which scores the model sees")
    ap.add_argument("--out", default="model_outputs")
    a = ap.parse_args()
    if (a.prepared or a.people) and not a.projects:
        ap.error("--projects is required with --prepared / --people")
    projects = pd.read_csv(a.projects) if a.projects else None
    if a.prepared:
        prep = pf.load_prepared(a.prepared, pd.read_csv(a.labels) if a.labels else None)
        print(f"Training from {a.prepared}: {len(prep['ids'])} people, {len(projects)} projects")
        res = train(prep, projects, a.inputs)
    elif a.people:
        people = pd.read_csv(a.people)
        print(f"Stage 1 + 2: {len(people)} people, {len(projects)} projects")
        res = run(people, projects, embedder=a.embedder, inputs=a.inputs)
    else:
        here = os.path.dirname(os.path.abspath(__file__))
        demo_p, demo_j = os.path.join(here, "blockb_v2", "people.csv"), os.path.join(here, "blockb_v2", "projects.csv")
        if not os.path.exists(demo_p):
            ap.error("give --prepared (stage 2 only) or --people (stage 1 + 2)")
        print("No --people / --prepared given: running stage 1 + 2 on the test data in blockb_v2/ (about 2–3 min)")
        people, projects = pd.read_csv(demo_p), pd.read_csv(demo_j)
        res = run(people, projects, embedder=a.embedder, inputs=a.inputs)
    os.makedirs(a.out, exist_ok=True)
    res["ranked"].to_csv(f"{a.out}/nurture_list.csv", index=False)
    res["cv"].to_csv(f"{a.out}/test_results.csv", index=False)
    res["X"].assign(**{rd.ID_COL: res["ids"]}).to_csv(f"{a.out}/model_table.csv", index=False)
    res["scores"].to_csv(f"{a.out}/scores.csv", index=False)
    res["breakdown"].to_csv(f"{a.out}/scoring_breakdown.csv", index=False)
    res["coverage"].to_csv(f"{a.out}/column_coverage.csv", index=False)
    res["drivers"].to_csv(f"{a.out}/drivers.csv", index=False)
    res["drivers_by_group"].to_csv(f"{a.out}/drivers_by_group.csv", index=False)
    res["layer3"].to_csv(f"{a.out}/layer3_scores.csv", index=False)
    res["layer3_detail"].to_csv(f"{a.out}/layer3_breakdown.csv", index=False)
    print("\n" + res["cv"].to_string(index=False))
    print("\nTop 5:\n" + res["ranked"].head(5)[["rank", rd.ID_COL, "total_donated", "band", "score", "why"]].to_string(index=False))
    print(f"\nWrote {os.path.abspath(a.out)}/nurture_list.csv, test_results.csv, model_table.csv, scores.csv, scoring_breakdown.csv, column_coverage.csv, drivers.csv, drivers_by_group.csv, layer3_scores.csv, layer3_breakdown.csv")


if __name__ == "__main__":
    main()
