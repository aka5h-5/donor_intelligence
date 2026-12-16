# Donor Intelligence → ICSR (Linkam): what we did, and what the "3. LLM scoring" slot can become

As of 2026-12-16. Companion to `ICSR_INTEGRATION_HANDOFF.md` (that file covers the fetch and extraction
pipeline; this one covers the model and the scoring step). Nothing below has been committed, and nothing
has been written to Mongo: every database query in this work only read data.

---

## 1. The short version

- The Donor Intelligence model ranks alumni by how likely they are to give, using their Block B data.
- **Its 587 input columns are exactly ICSR's Block B variable names.** The fabricated CSV is written in the same
  cell format ICSR's Block B Markdown report uses. So ICSR's extracted data can feed the model with no
  renaming and no LLM in between.
- We copied the model into the backend (`Linkam_backend/app/models/donor_intelligence/`) and added a read-only
  bridge that turns `v2__profiles` + `v2__projects` into the model's two input tables. Every new extraction
  becomes one more row automatically.
- It trains and ranks fine inside the backend on the fabricated 1,000 people. On the two real extracted profiles
  (D-002392, D-044098), the scoring step (stage 1) runs and gives sensible scores. Training (stage 2) has to
  wait for about 50+ extracted alumni.
- The "3. LLM scoring: Not connected yet" slot in the Alumni Constellation's Schedulers panel is where this goes.
  Section 6 proposes exactly what to put there.

---

## 2. What the Donor Intelligence repo is

`D:\donor intelligence\donor_intelligence\` (git, 2 commits, last `9ac7a4a` "Switch donation labels to 5
grades (0-4) by amount").

### Data
| File | What |
|---|---|
| `blockb_v2/people.csv` | 1,000 fabricated alumni × 589 columns: `person_id` + 587 Block B variables + `total_donated`. About 36% of cells are filled; 28% of people have given. |
| `blockb_v2/projects.csv` | 150 fabricated projects: `project_id, title, description, theme, donor_ids` (`;`-separated) |
| `blockb_variable_types.csv` | The data type of each of the 587 columns (List/Object, Date/List, Text/List, Numeric, ...) |

Cells look like the ICSR report: `₹2.06 crore`, `₹34.9 lakh – ₹53.1 lakh`,
`• Tribit Infra Ltd (filed; 2021-03-16) <br> • Cyrpath Robotics (announced; 2025-03-06)`.

### Stage 1: `prepare_features.py` (no donation data needed, no LLM)
1. **Leak guard** (`ranker.mask_leaks`): deletes bullets that mention gifts to IIT Madras, because those
   gifts are what the model predicts. They only feed a display-only "IITM affinity" number.
2. **Reading cells** (`readers.py`): turns text into values: crore/lakh/million amounts, %, dates (latest
   year), list counts, plus guards against reading digits inside company names or treating years as numbers.
3. **Scoring** (`scoring.py` + `scoring_config.yaml`, 1,082 lines of anchors, points, word lists and
   weights): **74 separate 0–10 scores** ("components", e.g. `comp_G04_networth`) using 8 methods (log scale
   for money, counts, recency, keyword tiers, ...). Each score has a **confidence** (source trust tier, number of
   sites, agreement, recency, estimated vs reported). The scores are averaged into **19 group scores** (G01–G19):

   | | | | |
   |---|---|---|---|
   | G01 Compensation | G02 Company financial strength | G03 Company growth | G04 Personal wealth |
   | G05 Ownership and control | G06 Family wealth network | G07 Investments | G08 Business network |
   | G09 Leadership | G10 Board roles | G11 Industry associations | G12 University relationships |
   | G13 Institutional giving | G14 Public visibility | G15 Wealth and timing events | G16 IIT Madras engagement |
   | G17 Cause positions | G18 Personal giving | G19 Social profiles | |

   It also writes `scoring_breakdown.csv`, which shows *how* each score was reached (field, value as written,
   conversion, points, formula), and `column_coverage.csv` (where every input column goes).
4. **Text** (`text_model.py`): Text/List columns are cut into chunks and embedded (TF-IDF+SVD by default,
   sentence-transformers optional), giving one vector per text group. Project descriptions are embedded in the
   same space, which gives **project fit** ("best-fit projects" + the sentence that matched).

Changing `scoring_config.yaml` and rerunning stage 1 re-scores everyone with no LLM calls.

### Stage 2: `train_model.py` (needs donation labels)
1. **Labels**: grade 0–4 from total donated: ₹0 → 0, < ₹10 L → 1, ₹10 L–1 Cr → 2, ₹1–10 Cr → 3, ≥ ₹10 Cr → 4.
2. **Text score**: an out-of-fold logistic regression on the text vectors (whether the person has given).
3. **LambdaRank** (LightGBM, 5 seeds, monotone: a higher score can never lower a rank) on 74 scores + 49 text inputs.
4. **Test table** (5-fold NDCG) comparing **random order** with a **wealth list** (sort by net worth) and **our method**.
5. **Output**: the nurture list, with rank, band (Very high…), percentile, score, "why" (top reasons), the
   score by group (adds up to the score), best-fit project themes, and fit evidence.

`app.py` is a Streamlit page wrapping both stages. `parse_report.py` turns one ICSR Block B Markdown report
into one CSV row.

### So is it "LLM scoring"?
No. The scoring is **rule-based** (transparent, editable points) and the ranking is **learned** (LightGBM). The only
LLM in the chain is ICSR's extraction step before it. That's good news for the scheduler: scoring costs
nothing and takes seconds.

---

## 3. Column check: model vs ICSR

Checked by loading ICSR's taxonomy (`app/api/v1/deepsearch/block_b_queries/*.yaml`, 19 groups, 54 queries)
against `blockb_variable_types.csv`:

| | |
|---|---|
| ICSR Block B variables | 588 |
| Model columns | 587 |
| In both | **587 (all of the model's columns)** |
| Only in ICSR | `institutional_endowments` (group 13, `entity_list`). Added to the model's type list in the ICSR copy |
| Type agreement | consistent everywhere: `entity_list` ↔ List/Object, Date/List, Numeric/List; `inr` ↔ Numeric; `text_list` ↔ Text/List, List, Categorical/List; `year` ↔ Year; `date` ↔ Date |

The model's cell format comes from ICSR's own `scripts/export_block_b_report.py` (`fmt_value`, `entity`,
`inr`). The bridge reuses that function, so the real data looks exactly like what the model was built on.
Checked on the two real profiles: no raw dicts or JSON leak into cells.

One difference that doesn't matter: in real data the `*_source` columns hold page titles, while the fabricated data
has URLs there. The model skips `_source`, `_sources`, `_evidence_date` and `_url` columns for scoring anyway.

---

## 4. Mongo → model mapping (what the bridge does)

`Linkam_backend/app/models/donor_intelligence/mongo_inputs.py`, read-only.

| Model input | Mongo source |
|---|---|
| which people | `v2__profiles` where `block_b.llm_extracted: true` |
| `person_id` | `donor_id` |
| 587 (+1) variables | `block_b.groups.<group>.queries.<query>.variables.<key>`, only `status: "found"`, `value` formatted by `fmt_value`; groups with `status: "error"` skipped |
| `total_donated` (label) | sum of `monday_data[].amount` where `paid: true` and currency INR (all live rows are INR) |
| project `project_id` | `v2__projects.cause_id` |
| `title` | `cause_name` |
| `description` | `objective + summary` (with `[cite: 1]` markers removed) |
| `theme` | `category` |
| `donor_ids` | keys of the `donor_ids` map, joined with `;` |

**Label caution found on the real data:** D-002392 has a ₹4 crore naming-rights gift in `monday_data` that is
**not yet paid**, so the label is ₹0. Before the first real training we must decide whether to count
pledges (e.g. weight by `probability`/`stage`) or only paid money.

---

## 5. What was added to ICSR (all uncommitted, backend only)

```
Linkam_backend/
  app/models/donor_intelligence/
    __init__.py, README.md          what it is + the mapping
    readers.py, scoring.py, scoring_config.yaml, ranker.py, text_model.py,
    prepare_features.py, train_model.py, test_scoring.py, parse_report.py,
    blockb_variable_types.csv       copied from 9ac7a4a; only imports made package-relative (+1 type row)
    mongo_inputs.py                 NEW: Mongo -> people / projects tables (read-only)
  scripts/export_donor_intelligence_inputs.py   NEW: writes people.csv/projects.csv; --run trains and writes nurture_list.csv
  tests/test_donor_intelligence_inputs.py       NEW: 4 tests (column match, cell format, label sum, project table)
```

Not copied: `app.py` (Streamlit) and the fabricated `blockb_v2/` data (20 MB).
Not added: `pyarrow`. It's only needed to save the stage-1 folder as parquet; in-memory runs don't need it.

### Verification
| Check | Result |
|---|---|
| New tests | 4/4 pass |
| The model's own scoring checks (`test_scoring.py`) | 23/23 pass |
| Full stage 1 + 2 on fabricated 1,000 people, inside the backend venv | runs; 363 s. NDCG@20: random 0.23, wealth list 0.70, **our method 0.81** |
| Export script on the live DB | 2 extracted alumni read, ~313 of 588 variables filled; refuses to train (needs ≥ 50 people, ≥ 5 donors) |

---

## 6. The two real extracted profiles (stage 1 only, read-only)

| | D-002392 | D-044098 |
|---|---|---|
| Role (Block B classification) | CMD, TAFE | CMD, Newgen Software |
| Extracted | 2026-12-16 09:36, status ok | 2026-12-16 09:47, status ok |
| Variables filled | 288 | 339 |
| Paid gifts (label) | ₹0 (₹4 Cr naming pledge, unpaid) | ₹2 L (2 gifts) |
| VALS recommended ask | ₹400–1,100 Cr | ₹150–450 Cr |
| IITM affinity (display only) | 7 | 1 |

Group scores (0–10):

| Group | D-002392 | D-044098 |
|---|---|---|
| G01 Compensation | 6.9 | 6.2 |
| G02 Company financial strength | 9.1 | 5.8 |
| G03 Company growth | 5.0 | 4.3 |
| G04 Personal wealth | 9.3 | 9.0 |
| G05 Ownership and control | 6.4 | 8.7 |
| G06 Family wealth network | 5.0 | 7.3 |
| G07 Investments | 10.0 | 8.0 |
| G08 Business network | 6.1 | 7.7 |
| G09 Leadership | 9.6 | 10.0 |
| G10 Board roles | 8.0 | 5.3 |
| G11 Industry associations | 6.7 | 6.5 |
| G12 University relationships | 8.6 | 4.7 |
| G13 Institutional giving | 10.0 | 9.1 |
| G14 Public visibility | 9.3 | 7.8 |
| G15 Wealth and timing events | 5.9 | 7.0 |
| G16 IIT Madras engagement | 5.3 | 1.0 (no evidence) |
| G17 Cause positions | 9.3 | 7.3 |
| G18 Personal giving | 8.0 | 6.0 |
| G19 Social profiles | 7.5 | 6.5 |

Every number traces back to a breakdown row, e.g. D-002392 net worth: "₹2,564 crore → log scale
5 + 5 × log10(2,564 ÷ 10) ÷ log10(10,000) = 9.01", confidence 0.79 from 6 sites in the 360 ONE wealth lists.
The leak guard removed 2 IIT Madras gift mentions across the two profiles before scoring.

This is exactly what a scheduler could show per profile **today**, with no training.

---

## 7. The "3. LLM scoring" slot: what we can add

Where it is: `Linkam_frontend/src/features/dashboard/components/ResearchScheduleSheet.tsx`, section
"3. LLM scoring" (a dashed "Not connected yet" box). Its hint says it's reserved for **Akash's scoring
scheduler**, so agree with Akash before building, since this model may be what Akash plugs in, or sit beside it.

Suggested name: **"3. Scoring"** (or "Donor scoring"), because no LLM is involved.

The model has two parts that run on different rhythms, so the slot should hold **two lanes**:

### Lane A: Profile scoring (per alumnus, right after extraction). Can run now.
- **What runs:** stage 1 only (leak guard → 74 scores → 19 group scores + confidence + top breakdown rows).
  No training, no API cost, ~0.1–0.5 s per profile.
- **Which profiles:** `block_b.llm_extracted: true` and (`donor_intelligence.scored_at` missing, or older than
  `block_b.extracted_at`, or `scoring_version` ≠ current). The current version comes from `scoring_config.yaml`, so
  editing the config makes everyone due again.
- **How:** a small loop in the backend like `block_b_extraction_scheduler.tick`: every few minutes, score a
  batch of due profiles. Or simply call it at the end of `save_extraction`/`classify_and_save` (one more
  step after classification).
- **Writes (proposed, needs your OK; it's a write to the production DB):** `v2__profiles.donor_intelligence`
  ```json
  {
    "scoring_version": "...", "scored_at": "date", "extracted_at": "date (the block_b it scored)",
    "groups": {"G01": {"name": "Compensation", "score": 6.9, "confidence": 0.61}, "...": {}},
    "components": {"comp_G04_networth": 9.01, "...": 0},
    "iitm_affinity_display": 7,
    "top_reasons": [{"item": "personal_wealth_reported_networth", "as_written": "₹2,564 crore",
                     "points": 9.01, "how": "log scale ..."}],
    "leak_guard_removed": 1
  }
  ```
  Small (a few KB), unlike the 1 MB evidence. The full breakdown can stay out of Mongo or go in a separate
  collection if wanted. Previous versions could be archived the same way as `v2__block_b_history`.
- **Panel card:** On/Off switch · counts *Extracted N · Scored M · Waiting K* · scoring version · last run +
  status chip · a "Rescore all" button (after a config change) · an "i" hint explaining that the scores are rule-based.

### Lane B: Ranking (batch, learns from donations). Switch on when there's enough data.
- **What runs:** stage 2 over all scored profiles: text score, LambdaRank, the test table, the nurture list.
  ~6 min per 1,000 people, so a nightly or weekly batch, never per profile.
- **Gate:** only trains when there are ≥ 50 extracted alumni and ≥ 5 donors among them (already enforced in
  the script). Until then the card reads "Waiting for data: 2 / 50 extracted alumni".
- **Quality gate:** show the test table (Random / Wealth list / Our method). Only publish the ranks if
  "Our method" beats the wealth list; otherwise keep the previous model and show a warning.
- **Writes (proposed):** per profile `donor_intelligence.rank {band, percentile, score, why, best_fit_projects,
  fit_evidence, model_version, ranked_at}`; per run a `v2__donor_intelligence_runs` doc (date, people, donors,
  test table, feature importance, label basis). The trained model file could be kept on disk or in GridFS.
- **Panel card:** Schedule (nightly / weekly / manual "Train now") · last trained, people and donors used ·
  NDCG vs wealth list · "View nurture list" link.

### Where it shows up beyond the panel (later, optional)
- **Profile sheet:** a "Donor score" block with band + percentile, a 19-group bar or radar with confidence,
  and the top 3 reasons with the source text behind each.
- **Alumni Constellation:** colour or filter by band. The opportunity score is VALS-only today
  (`(ask_mid − paid) / ask_mid × VALS confidence`), and DI could replace or blend it once Lane B passes its
  quality gate.
- **Proposals/projects:** "best-fit alumni for this project" from project fit (the same embeddings).

### Backend pieces this would need
| Piece | Notes |
|---|---|
| `app/services/donor_intelligence_scheduler.py` | lane A tick + lane B nightly job, settings in `v2__research_schedule` `_id:"settings"` → `donor_intelligence {enabled, rank_enabled, rank_schedule}` |
| `app/services/donor_intelligence_store.py` | `save_scores`, `save_ranks`, archive old ones |
| routes in `dashboard/block_b_schedule_routes.py` or the schedule overview | counts + settings + "rescore all" / "train now" |
| `mongo_inputs.py` | already done (reads) |
| deps | `lightgbm` and `scikit-learn` are already in the venv; `pyarrow` only if the stage-1 folder is saved |

---

## 8. Open decisions

1. **Write to Mongo?** Lane A's `donor_intelligence` field on `v2__profiles` is the first real write. It needs a
   DB backup first, as always.
2. **Akash:** is this the scoring Akash was going to plug in, or does it sit beside it?
3. **Labels:** paid only (now), or also count pledges / pipeline (`stage`, `probability`), like D-002392's
   ₹4 Cr naming pledge?
4. **Panel name:** keep "LLM scoring" or rename it to "Scoring" (it isn't an LLM).
5. **Lane B timing:** extraction is at 2 profiles now (daily cap 300), so 50+ is a few days away and a
   meaningful number of donors is further off. Lane A can go live first.

---

## 9. Run it yourself

```bash
cd D:\icsr\Linkam_backend
.venv/Scripts/python.exe -m unittest tests.test_donor_intelligence_inputs
.venv/Scripts/python.exe scripts/export_donor_intelligence_inputs.py --out di_inputs          # CSVs from Mongo (read-only)
.venv/Scripts/python.exe scripts/export_donor_intelligence_inputs.py --out di_inputs --run    # + train once there is data
```
Remember: the laptop `.env` points at the production database. These commands only read from it.
