DONOR INTELLIGENCE
==================
Ranks alumni by how likely they are to donate, from their Block B profile data.
Every input is a traceable 0–10 score (74 of them, in the 19 groups) or the meaning of their text.

pip install pandas numpy lightgbm scikit-learn streamlit pyyaml pyarrow   (+ sentence-transformers, optional)

APP        streamlit run app.py          upload people + projects CSVs -> Build nurture list

STAGE 1    python prepare_features.py --people blockb_v2/people.csv --projects blockb_v2/projects.csv --out prepared
           no donation data needed; writes scores, how each score was reached, where every column goes, text vectors
STAGE 2    python train_model.py --prepared prepared --labels blockb_v2/people.csv --projects blockb_v2/projects.csv
           text score + LambdaRank + test table (Random / Wealth list / Our method) + nurture list
           + drivers.csv / drivers_by_group.csv: what moves the ranking over everyone, numbers vs text
           (or: python train_model.py --people blockb_v2/people.csv --projects blockb_v2/projects.csv  for both)

FILES
  readers.py            turns a cell into a value: money, numbers, %, dates, lists, unknown words; guards for years and names
  scoring.py            all 0–10 scores (8 methods), group averages, confidence, column coverage
  scoring_config.yaml   every anchor, point, word list, weight and score part — edit and rerun stage 1
  text_model.py         embeddings, text score (+ one part per text group), project fit
  ranker.py             leak guard, labels, LambdaRank, test table, explanations, the 19 groups
  prepare_features.py   stage 1
  train_model.py        stage 2
  app.py                the web page
  test_scoring.py       checks: python test_scoring.py
  parse_report.py       one Block B markdown report -> one CSV row
  blockb_variable_types.csv  data type of each of the 587 columns
  blockb_v2/            fabricated test data (1,000 people, 150 projects)

Keep real reports and outputs on IITM systems only.
