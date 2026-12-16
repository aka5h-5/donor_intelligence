# Handoff: integrating Donor Intelligence into ICSR (Linkam)

As of 2026-12-16. Repos: `D:\icsr\Linkam_backend` (FastAPI + Motor), `D:\icsr\Linkam_frontend` (React/TS),
`D:\icsr\Linkam_deploy` (docker-compose + GitHub Actions deploy). The new model lives in
`D:\donor intelligence\donor_intelligence\` (Streamlit app, `prepare_features.py` -> `train_model.py`, reads
Block B as a CSV with 587 columns, see `blockb_variable_types.csv`).

## House rules (from the user)
- Never commit or push unless the user asks; when asked, **no `Co-Authored-By: Claude` line**. Work on `main`, no branches.
- The laptop `.env` points at the **production** Mongo (`alumni` DB via PuTTY tunnel on 27018). Treat every
  script as prod. Back up before any data change; never drop volumes / `docker compose down -v`.
- Never print API keys. Free / US or Indian models only, never Chinese ones (DeepSeek fallback exists in code
  but is not used by the `provider="nvidia"` lanes).
- Real alumni reports stay on IITM systems (also stated in the model's README).

## Pipeline today: Block B in two steps

### Step 1: Web fetch (Parallel; 29 searches per alumnus, costs credit)
| What | Where |
|---|---|
| Search + evidence gathering | `app/api/v1/deepsearch/services.py`: `gather_person_evidence(id, on_progress, research)` -> `_research_by_search` (semaphore 10) or `_research_by_task` |
| Fetch-only entry point | `services.py`: `search_block_b(id, ..., search_only=True, claim_token=...)` |
| Writes the fetch | `app/services/block_b_store.py`: `save_fetch(profile_filter, evidence_sources, evidence, now)` |
| Worker 1 (in backend container) | `app/services/block_b_scheduler.py`: `scheduler_loop`, `claim_next_profile(owner, priority_ids)`, `_run_single_profile`; `GAP_SECONDS=30` between profiles |
| Worker 2 (own container `block-b-worker-2`) | `scripts/run_block_b_worker.py`: `worker_loop` |
| Key pool (rotates on 402/401, waits on 429) | `app/services/parallel_key_service.py`: `get_active_parallel_api_key`, `handle_key_failure`, `add_keys`, `list_pool` |
| Admin API | `app/api/v1/dashboard/block_b_schedule_routes.py` (`/dashboard/admin/block-b/status|pause|resume|priority|parallel-keys`) |
| Search definitions (19 groups, 54 queries, 588 variables) | `app/api/v1/deepsearch/block_b_queries/*.yaml`, loaded by `block_b_taxonomy.py` (`GROUPS`, `BLOCKS`, `TAXONOMY_VERSION = "excel_2026_11_11_14calls"`) |

Throughput now is about 180 alumni/hour with both workers (on 1 shared key, no rate limiting seen).

### Step 2: LLM extraction (free NVIDIA Nemotron models)
| What | Where |
|---|---|
| Lane (runs all day, daily cap, IST day) | `app/services/block_b_extraction_scheduler.py`: `tick`, `_extract`, `due_query`, `build_bundle`, `person_identity`; needs env `BLOCK_B_EXTRACTION_ENABLED=true` (on since deploy `b49a9a6`) plus panel switch |
| Extraction | `app/api/v1/deepsearch/block_b_extraction.py`: `extract_block_b` (14 LLM calls = `BLOCKS`), `extract_block_b_combined` (A without reasoning + B with reasoning, 28 calls, then `reconcile_block_b_outputs` -> `_reconcile_with_llm` -> `_reconcile_with_nvidia`), `build_block_b_document` |
| Writes the extraction | `block_b_store.py`: `save_extraction(profile_id, doc, trigger, expect_fetched_at)` (fenced on `fetched_at`; old doc archived) |
| Sector + designation (new) | `app/services/block_b_classification.py`: `classify_and_save` (1 call after each saved extraction) |
| Settings | `v2__research_schedule` `_id:"settings"` -> `block_b_extraction {enabled, mode: "combined"|"single", nightly_cap}` (cap is per **day** despite the name) |

Per profile: ~30 LLM calls in combined mode (14+14+1 reconcile+1 classify), up to 40-55 with retries; 5-8 min.

## Mongo collections and fields (DB `alumni`)

**`v2__profiles`** (74k alumni). Key `_id` (ObjectId), `donor_id` ("D-xxxxxx").
- `source_info.*` (Salesforce: `current_name`, `batch`, `company`, ...), `linkedin_info.*`, `linkedin_profile.*`
- `block_b_evidence`: `{block_b_queries, block_b_evidence: {<group>: [{title,url,summary,published,source,trust_score,quality_score}]}, block_b_findings, block_b_failed_blocks, block_b_task_runs}` (~1 MB/profile)
- `block_b`: fetch flags + extraction document (see shape below). Flags: `parallel_fetched`, `fetched_at`,
  `llm_extracted`, `extracted_at`, `extraction_trigger`, `status` (`parallel_fetched` -> `ok`/`partial`),
  `evidence_sources`, `framework_version`, `claim {worker_id, token, expires_at}`
- `scheduled_block_b`: extraction-lane bookkeeping (`last_status`, `last_attempt_at`, ...)
- `block_b_classification`: `{role, company, business_sector, designation_category, raw_*, classified_at, source:"block_b", last_error?}`
- `vals_framework`: the older one-call VALS research. Includes `business_sector` (list of 1), `designation_category`,
  `role`, `company`, `estimated_financial_capacity {net_worth_*, recommended_ask_inr, parsed_recommended_ask {low,high}, confidence (0-100)}`,
  `cause_affinity_score`, `best_outreach_strategy`, ... (25.5k profiles have it)
- `monday_data`: list of payments = **the donation labels** (`payment_id, project, amount, currency, date, paid, cause_id, stage, probability, ...`); 12.4k profiles
- `research_locked`, `last_modified_date/by/source` (`app/utils/modified.py`; background lanes don't stamp it)

**`v2__projects`** (647): `cause_id, cause_name, donor_ids, total_amount, category, sub_category, objective, summary, remarks`.
Others: `v2__block_b_history` (replaced extractions), `v2__block_b_schedule` (`block_b_runner`, `block_b_worker_2`;
`priority_queue` = admin "fetch these first"), `v2__parallel_key_pool`, `v2__research_schedule(_runs)`,
`v2__ai_research_history`, `v2__project_cache`, `v2__frequent_donors`, `v2__proposals`.

Live counts at handoff: 1,878 fetched, 2 extracted (lane just switched on); 0/74,198 had `designation_category`
before Block B; stored sectors mostly use an **old uppercase list**, new writes use the new list.

## Extraction output (`v2__profiles.block_b`)
```json
{
  "framework_version": "excel_2026_11_11_14calls",
  "populated_at": "date", "status": "ok|partial", "search_provider": "parallel_search",
  "extraction_models": ["nvidia/..."], "evidence_sources": 123, "combined_mode": {...},
  "groups": {
    "<group_key e.g. financial_compensation>": {
      "status": "ok|error", "evidence_count": 7, "latest_signal_date": "date",
      "queries": {
        "<query_key>": {
          "purpose": "...", "query_text": "...", "sources": [{"url": "...", "title": "..."}],
          "variables": {
            "<variable_key e.g. financial_compensation_current_role_annual_amount_inr>": {
              "value": "...", "raw": "...", "signal_date": "...", "date_basis": "...",
              "sources": [...], "confidence": "...", "status": "found|not_found|invalid|error", "weight": null
            }}}}}},
  "parallel_fetched": true, "llm_extracted": true, "extracted_at": "date", "fetched_at": "date"
}
```
Variable keys = the 587/588 column names in `blockb_variable_types.csv` (types `inr`, numeric, year, text, list...).
To feed the model: flatten `groups.*.queries.*.variables.<key>.value` into one row per `donor_id`
(the model's `parse_report.py` does the same from markdown reports).

## Scoring today
- **No Block B scoring is connected.** The panel shows "3. LLM scoring: Not connected yet". That slot is where
  Donor Intelligence should plug in (after step 2, per profile or as a batch over `llm_extracted: true`).
- **Alumni Constellation opportunity score** (`app/api/v1/dashboard/routes.py`, aggregation near the
  `ask_mid` / `confidence_ratio` stages): `(ask_mid - sum(monday_data.amount)) / ask_mid * vals confidence/100`,
  where `ask_mid` = midpoint of `vals_framework.estimated_financial_capacity.parsed_recommended_ask`. VALS-only.
- **Existing project->donor recommenders**: `/api/donor-prediction` (`app/api/v1/donorprediction/`),
  `/api/v2/donor-prediction`, `/api/v3/donor-prediction`, and `app/models/recsys_v2/` (`DonorRecommendationEngine`,
  retrieval + two heads). Check which the frontend calls before replacing anything.
- Labels = `monday_data` (donations). Keep training leak-safe (model's `ranker.py` has a leak guard).

## Uncommitted / in progress
- Backend: only `proposal_search_diag.log` (locked log, never commit) and `.gitattributes` (user said not to commit).
  Deploy repo: user's own `.env.example` edit (not ours). Frontend: clean.
- Pushed today: BE `6ad4c3f`, `6695ff1`, `14d8281`, `9034f9a`; FE `cbc904f`, `44835f6`, `d043673`; deploy `b459f56`, `b49a9a6`.
- Kept for safety: git stash `local-before-durga-pull-2026-12-16` and `D:\icsr\backup_local_changes\backend_2026-12-16`.
- Local-only doc: `Linkam_backend/docs/parallel-key-pool.md` (`docs/` is gitignored).

## Known bugs and open items
- **Reconciliation gets cut off** on big profiles: all disagreeing variables go in one call; reply exceeds
  `MAX_OUTPUT_TOKENS=16384`, JSON truncated, falls back to deterministic merge. Fix proposed: batch ~20 items per
  call (+~2 calls). Not built. (The earlier crash, missing model + prompt, is fixed in `9034f9a`.)
- **Fetch outruns extraction**: ~180/h fetched vs daily cap (user raising it, 300 now). Options discussed: higher
  cap, parallel extractions, or `mode: single` (~15 calls, no second opinion).
- Worker speed: `GAP_SECONDS=30` pause in worker 1; cutting to ~5 s was proposed, user deciding.
- ~40 backend tests (Block B taxonomy/extraction etc.) were already failing before today; the full suite (612)
  has no new failures. Run with `.venv/Scripts/python.exe -m unittest discover -s tests -t .` (no pytest).
- A real Parallel key is in old git history (old `config.py` comment); user told to revoke it.
- Sector view mixes old uppercase sector names with the new list until VALS is rerun.

## Decisions already made
- Block B sector + designation **replace** VALS values (user: existing sectors inaccurate); "Other / Diversified"
  never overwrites a real sector; unrecognised answers are not written. Only for alumni Block B reaches; no hurry.
- Extraction runs all day; deploys rebuild worker 2 only when its files or compose change (or `[worker]` in a commit).
- Both workers share one key pool; used-up keys are thrown out (secret unset); balance display not wanted.
- Scheduler UI is provider-neutral ("Web search", "API keys"); explanations live behind "i" hover hints.
- Every extraction overwrite archives the previous `block_b` in `v2__block_b_history`; fetches never wipe an extraction.
