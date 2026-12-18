"""Part G1: every worked example of the Block B scoring instruction set as a unit test.
Run: python -m pytest test_scoring.py -q    (or: python test_scoring.py)"""
import math
import re

import pandas as pd

import scoring as sc
import readers as rd

CFG = sc.load_config()


def close(a, b, tol=0.01):
    assert abs(a - b) <= tol, f"{a} != {b}"


def test_log_scale_examples():
    close(sc.log_score(41325, 10, 10000), 10.0)
    close(sc.log_score(55.44, 1, 100), 9.36)            # compensation ₹55.44 crore
    close(sc.log_score(228, 0.1, 100), 10.0)            # single gift ₹228 crore → capped
    close(sc.log_score(2317.39, 100, 100000), 7.27)     # turnover ₹2,317.39 crore
    close(sc.log_score(math.sqrt(50 * 80), 1, 1000), 8.0)   # range $50M–$80M, dollar anchors ($1M = 5, $1B = 10)
    assert sc.log_score(0, 10, 10000) == 0.0


def test_geometric_middle():
    close(rd.parse_amount("₹50 crore – ₹80 crore") / 1e7, math.sqrt(50 * 80))


def test_units():                                       # G5
    close(rd.parse_amount("₹1 lakh"), 1e5, 1)
    close(rd.parse_amount("₹1 crore"), 1e7, 1)
    close(rd.parse_amount("₹1 million"), 1e6, 1)
    close(rd.parse_amount("₹1 billion"), 1e9, 1)
    close(rd.parse_amount("₹369.6m"), 3.696e8, 1)
    close(rd.parse_amount("Rs. 228 Crore"), 2.28e9, 1)


def test_one_money_parser_everywhere():
    """Every money reader gives the same answer for the same text (one unit table, one pattern)."""
    import math, numpy as np
    want = {"₹5 crore": 5e7, "₹5 cr": 5e7, "₹5Cr": 5e7, "Rs 5 crore": 5e7, "Rs. 228 Crore": 2.28e9, "INR 5 crore": 5e7,
            "₹5 lakh": 5e5, "₹5 lakhs": 5e5, "₹5 lacs": 5e5, "₹5L": 5e5, "₹1,50,000": 1.5e5, "₹5m": 5e6, "₹5M": 5e6,
            "₹5 mn": 5e6, "₹5 million": 5e6, "₹500k": 5e5, "₹500K": 5e5, "₹2bn": 2e9, "₹2 billion": 2e9, "$5m": 5e6,
            "$1.2B": 1.2e9, "5 crore": 5e7, "₹5–10 crore": math.sqrt(5e7 * 1e8), "₹500k–1m": math.sqrt(5e5 * 1e6),
            "₹5 crore to ₹10 crore": math.sqrt(5e7 * 1e8)}
    for v, w in want.items():
        for f in (rd.parse_amount, rd.money, rd.number, rd.number_cell, sc._money):
            close(f(v), w, w * 0.001)
        assert len(rd.amounts(v)) == 1, v
        close(rd.amounts(v)[0], w, w * 0.001)
    for t in ["1.2 crore shares", "5 lakh users", "5L water tank", "Series B round", "5k followers", "3M India"]:
        assert rd.amounts(t) == [], t          # counts and names are not money
    assert rd.amounts("Funded ₹72 lakh and granted ₹20.5 lakh (2023)") == [7.2e6, 2.05e6]


def test_count_curve():
    assert [sc.count_score(n, CFG["count_curve"]) for n in range(8)] == [0, 4, 6, 8, 9, 10, 10, 10]


def test_timing_example():                              # IPO July 2026, 0.42 years old, half-life 2
    w = sc.age_weight(0.42, 2)
    close(w, 0.87)
    close(5 + 2 * w, 6.73)


def test_confidence_example():                          # BSE filing + Moneycontrol, 2 months old, narrow range
    c, _ = sc.confidence(["https://www.bseindia.com/x", "https://www.moneycontrol.com/y"], 2026.8, 1.6, False, CFG["confidence"], now=2026.95)
    close(c, 0.93, 0.005)


def test_unknown_stays_unknown():                       # A4
    import pandas as pd
    row = pd.Series({rd.ID_COL: "X"})
    s, _ = sc.score_person(row, row, CFG, sc.SourceIndex(row.index))
    assert s["score_networth"] is None and s["score_timing"] is None and s["score_iitm_affinity"] is None


def test_rating_move():
    t = CFG["timing"]
    assert sc.rating_move("Lumsys Labs (revised from A+ to A by ICRA; 2016-01-16)", t)[1] == -1
    assert sc.rating_move("Tribit (upgraded from AA to A by CARE)", t)[1] == -1      # grades win over the word
    assert sc.rating_move("Prabit (upgraded from A to AA by ICRA)", t)[1] == 1
    assert sc.rating_move("rating reaffirmed at AA", t) is None


def test_every_column_has_a_destination():
    """Every Block B variable in the spec goes somewhere: a score part, embeddings, confidence, or 'not scored' + reason."""
    import pandas as pd
    spec = rd.load_spec(rd.SPEC_FILE)
    text = [c for c, t in spec.items() if str(t).startswith(("Text", "List"))] + CFG.get("to_embeddings", [])
    cov = sc.coverage(list(spec), spec, CFG, text)
    left = cov[cov.goes_to == "UNASSIGNED"].column.tolist()
    assert not left, f"columns with no destination: {left}"


def test_group_is_weighted_average_of_known_parts():
    import pandas as pd
    row = pd.Series({rd.ID_COL: "X", "executive_career_seniority": "C-suite", "executive_career_years_of_experience": "40"})
    g, _ = sc.score_groups(row, CFG, sc.SourceIndex(row.index), {})
    close(g["group_G09"], (2 * 10 + 1 * 10) / 3)          # seniority (w2) = 10, experience (w1) = 10, advisory roles unknown
    assert g["group_G01"] is None


def test_text_in_number_columns():
    """A number column holding text: read the number if one is written, otherwise unknown — never a year as a quantity."""
    import pandas as pd
    comp = {"name": "x", "method": "log", "columns": ["c"], "unit": "number", "anchor_5": 10, "anchor_10": 40, "weight": 1}
    def s(v):
        row = pd.Series({rd.ID_COL: "X", "c": v})
        return sc.score_component(comp, row, CFG, sc.SourceIndex(row.index), {})[0]
    assert s("Since 2003") is None and s("2012–present") is None and s("over twenty years") is None
    assert s("insufficient_data") is None and s("not disclosed") is None
    close(s("21 years at Infosys"), s("21"))
    for name in ["Infosys Ltd", "3M India", "Network18 Media", "Zee5", "1mg Technologies", "24/7.ai"]:
        assert s(name) is None, name                    # a company name in a number column -> unknown
    assert rd.number("₹2.5 crore") == 2.5e7 and rd.number("$5m") == 5e6 and rd.number("21yrs") == 21 and rd.number("4.2x") == 4.2


def test_every_model_input_has_a_group():
    """Score names map to their group, so 'Score by group' adds up per group, not under 'Other'."""
    import ranker as rk
    assert rk.group_of_feature("comp_G04_networth").startswith("G04")
    assert rk.group_of_feature("group_G13").startswith("G13")
    assert rk.group_of_feature("col_G06_Family_foundation").startswith("G06")
    assert rk.group_of_feature("col_executive_career_seniority").startswith("G09")
    assert rk.group_of_feature("text_part_iitm_alumni").startswith("G16")
    assert rk.group_of_feature("text_score") == rk.TEXT_OVERALL
    labels = [rk.group_of_feature(c[1]) for c in sc.load_config() and
              [(g, f"comp_{g}_x") for g in sc.load_config()["groups"]]]
    assert "Other" not in labels
    spec = rd.load_spec(rd.SPEC_FILE)
    lost = [c for c in spec if not c.endswith(rd.SKIP) and rk.group_of_feature(c) == "Other"]
    assert not lost, f"columns in no group: {lost}"


def test_one_name_per_group_everywhere():
    """Every input's display name starts with its group's name, and the config's group names match the charts."""
    import ranker as rk
    for k in range(1, 20):
        assert rk.group_label(k) == f"G{k:02d} {CFG['groups'][f'G{k:02d}']['name']}"
    for n in ["comp_G04_networth", "group_G13", "text_part_G16_IIT_Madras_engagement", "col_executive_career_seniority"]:
        assert rk.pretty(n).startswith(rk.group_of_feature(n)), n


def test_parts_add_up_to_group_and_every_column_has_a_group():
    """For a real profile: each group's parts add up exactly to the group score, and the group label used by the
    coverage table matches the breakdown, so a group can list every one of its columns."""
    import os, pandas as pd, ranker as rk
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "blockb_v2", "people.csv")
    if not os.path.exists(p):
        return
    people = pd.read_csv(p, nrows=5)
    masked, _ = rk.mask_leaks(people)
    s, bd = sc.score_all(masked, people)
    for (pid, g), rows in bd[bd.dimension.str.match(r"^G\d\d ")].groupby(["person_id", "dimension"]):
        tot = rows[rows.item == "GROUP SCORE"].adds_to_group.iloc[0]
        parts = pd.to_numeric(rows[rows.item != "GROUP SCORE"].adds_to_group, errors="coerce").sum()
        if tot != "":
            close(parts, float(tot), 0.02)
    spec = rd.load_spec(rd.SPEC_FILE)
    cov = sc.coverage(list(people.columns), spec, CFG, [])
    assert set(cov.group) - set(bd.dimension) <= {"Other", rk.TEXT_OVERALL}, set(cov.group) - set(bd.dimension)


# ---------------------------------------------------------------- numbers written inside text
def _vals(cell, unit, comp=None):
    return sc._values(pd.Series({"c": cell}), ["c"], unit,
                      re.compile(comp["skip_amounts_after"], re.I) if comp and comp.get("skip_amounts_after") else None)


def test_compound_units_and_between_ranges():             # Part A unit table / Part C ranges
    close(rd.money("₹1.2 lakh crore") / 1e7, 120000)
    close(rd.money("₹50 thousand crore") / 1e7, 50000)
    close(rd.money("between ₹5 crore and ₹10 crore") / 1e7, math.sqrt(50))
    close(sc.log_score(rd.money("₹1 lakh crore") / 1e7, 100, 100000), 10.0)        # turnover top anchor


def test_debts_and_losses_count_against():
    assert _vals("Net loss of ₹12 crore (FY2023)", "crore") == [-12.0]
    assert _vals("• Home loan – London (₹1.7 crore) <br> • Listed equity (₹12.6 crore)", "crore") == [-1.7, 12.6]
    comp = {"method": "log", "unit": "crore", "agg": "total", "anchor_5": 10, "anchor_10": 10000, "columns": ["c"]}
    s, *_ = sc.score_component(comp, pd.Series({"c": "Net loss of ₹12 crore"}), CFG, None, {})
    assert s == 0.0                                        # known and bad, not unknown (A4) and not a profit


def test_old_values_and_changes_use_the_value_now():
    assert _vals("₹500 crore (FY2024), up from ₹350 crore (FY2023)", "crore") == [500.0]
    assert _vals("stake reduced from 45% to 30%", "percent") == [30.0]
    assert _vals("26% (diluted to 18% in 2023)", "percent") == [18.0]
    assert _vals("Raised ₹200 crore to fund expansion", "crore") == [200.0]   # 'raised ... to' is not a change


def test_counts_written_in_words():
    close(_vals("employees: 2.3 lakh", "number")[0], 230000, 1)
    assert _vals("1.5k employees", "number") == [1500.0]
    assert _vals("Joined 2019-04-01; 21 years in industry", "number") == [21.0]
    close(_vals("3-4x", "number")[0], math.sqrt(12))


def test_part_skip_words_and_cross_column_dedupe():
    comp = next(c for g in CFG["groups"].values() for c in g["components"] if c["name"] == "funding raised")
    assert _vals("Raised ₹200 crore at a valuation of ₹2,000 crore", "crore", comp) == [200.0]
    row = pd.Series({"a": "• X (₹5 crore; 2021)", "b": "• X (₹5 crore; 2021) <br> • Y (₹3 crore; 2022)"})
    assert sc._values(row, ["a", "b"], "crore", dedupe=True) == [5.0, 3.0]


def test_evidence_order_does_not_change_money_parts():    # G3 for the money reader
    a = "• Listed equity (₹12.6 crore) <br> • Home loan (₹1.7 crore) <br> • Flat (₹3 crore)"
    b = "• Flat (₹3 crore) <br> • Home loan (₹1.7 crore) <br> • Listed equity (₹12.6 crore)"
    assert sorted(_vals(a, "crore")) == sorted(_vals(b, "crore"))



def test_amount_kind_from_the_words_around_it():          # Part B: decide by the kind of value
    nw = "Founder of Tribit Infra (revenue ₹1,200 crore); his personal net worth is estimated at ₹85 crore."
    close(sc._money(nw, ["networth"]) / 1e7, 85)
    close(max(sc._amounts("Donated ₹5 crore to IIT Bombay in 2019, while his company reported a profit of ₹300 crore.",
                          ["gift"])) / 1e7, 5)
    close(sc._money("₹1,200 crore revenue and ₹100 crore profit", ["profit"]) / 1e7, 100)
    close(sc._money("₹118 crore direct stake; Forbes ₹41,325 crore", ["networth"]) / 1e7, 118)   # Part F: first figure
    close(sc._money("• ₹77.3 lakh (2025) <br> • ₹5.4 crore (2016)", ["gift"]) / 1e7, 5.4)       # no kind word: kept


def test_text_list_columns_routed_by_kind():              # Part B for Text/List columns no part names
    cols = ["person_id", "personal_wealth_financial_assets", "executive_career_history",
            "company_funding_pe_investments", "opportunity_timing_retirement_events"]
    spec = {c: "List/Object" for c in cols[1:]}
    cfg = sc.route_text_numbers(CFG, cols, spec)
    assert cfg is not CFG and "_routed" not in CFG                                  # the loaded config is untouched
    assert cfg == sc.route_text_numbers(cfg, cols, spec)                            # routing once is enough
    assert "opportunity_timing_retirement_events" in cfg["timing"]["columns"]       # Part E: events
    parts = {c["name"]: c for g in cfg["groups"].values() for c in g["components"]}
    row = pd.Series({"personal_wealth_financial_assets": "• Mutual funds (₹4 crore)",          # column kind: assets
                     "executive_career_history": "• CEO at X (salary ₹3 crore; revenue ₹900 crore)",  # no column kind
                     "company_funding_pe_investments": "• Series A in Y of ₹20 crore; 2022"})
    sc.set_text_rules(cfg)
    s_, *_ = sc.score_component(parts["other assets"], row, cfg, None, {})
    close(s_, sc.log_score(4, 1, 1000))                                           # assets -> other assets
    s_, *_ = sc.score_component(parts["funding raised"], row, cfg, None, {})
    close(s_, sc.log_score(20, 10, 10000))                                        # raised -> funding raised
    s_, *_ = sc.score_component(parts["employer profit and net worth"], row, cfg, None, {})
    assert s_ is None                                                             # revenue is not profit: unknown
    dims, _ = sc.score_person(row, row, cfg, sc.SourceIndex(row.index))
    close(dims["score_compensation"], sc.log_score(3, 1, 100))                    # 'salary ₹3 crore' -> compensation
    close(dims["score_company_turnover"], sc.log_score(900, 100, 100000))        # 'revenue ₹900 crore' -> turnover
    cols2 = ["person_id", "company_csr_programmes_and_activities", "family_wealth_philanthropic_activities"]
    cfg2 = sc.route_text_numbers(CFG, cols2, {c: "List/Object" for c in cols2[1:]})
    sc.set_text_rules(cfg2)
    row2 = pd.Series({"company_csr_programmes_and_activities": "• Funded ₹40 crore for rural schools (CSR)",
                      "family_wealth_philanthropic_activities": "• Family trust donated ₹2 crore to a hospital"})
    d2, _ = sc.score_person(row2, row2, cfg2, sc.SourceIndex(row2.index))
    assert d2["score_largest_gift"] is None                    # company CSR / family trust are not the person's gift
    p2 = {c["name"]: c for g in cfg2["groups"].values() for c in g["components"]}
    close(sc.score_component(p2["family donations"], row2, cfg2, None, {})[0], sc.log_score(2, *[p2["family donations"][k] for k in ("anchor_5", "anchor_10")]))
    assert sc.score_component(p2["employer CSR money"], row2, cfg2, None, {})[0] is not None
    sc.set_text_rules(CFG)


def test_investment_round_words_stay_investment():        # "Series B round" in an angel investment is not fundraising
    cols = ["person_id", "personal_investment_angel_investments"]
    cfg = sc.route_text_numbers(CFG, cols, {cols[1]: "List/Object"})
    sc.set_text_rules(cfg)
    parts = {c["name"]: c for g in cfg["groups"].values() for c in g["components"]}
    row = pd.Series({cols[1]: "• Acme (Series B in Acme of ₹3 crore; 2016) <br> • Beta (sold stake for ₹8 crore; 2021)"})
    inv = parts["amount invested"]
    close(sc.score_component(inv, row, cfg, None, {})[0], sc.log_score(3, inv["anchor_5"], inv["anchor_10"]))
    assert sc.score_component(parts["funding raised"], row, cfg, None, {})[0] is None      # not the company's raise
    cash = parts["cash in hand"]                                                           # 'sold' is still a sale
    close(sc.score_component(cash, row, cfg, None, {})[0], sc.log_score(8, cash["anchor_5"], cash["anchor_10"]))
    sc.set_text_rules(CFG)


def test_same_asset_in_two_columns_without_year_counted_once():
    cols = ["personal_wealth_other_high_value_assets", "personal_wealth_asset_breakdown"]
    row = pd.Series({cols[0]: "• Residential property – Pune (₹90 lakh) <br> • Villa – Goa (₹2 crore)",
                     cols[1]: "• Residential property – Pune (₹90 lakh) <br> • Residential property – Delhi (₹90 lakh)"})
    notes = []
    v = sc._values(row, cols, "crore", None, notes, dedupe=True)
    close(sum(v), 0.9 + 2 + 0.9)                     # Pune once (same amount + same description), Delhi kept
    assert any("already counted" in n for n in notes)
    same_col = pd.Series({cols[0]: "• Flat – Pune (₹1 crore) <br> • Flat – Pune (₹1 crore)"})
    close(sum(sc._values(same_col, cols[:1], "crore", dedupe=True)), 2.0)                # one column: two flats
    no_dedupe = sc._values(row, cols, "crore")
    close(sum(no_dedupe), 0.9 + 2 + 0.9 + 0.9)

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok ", name)
