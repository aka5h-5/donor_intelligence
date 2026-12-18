"""The few numbers the team changes over time, editable in the app (⚙️ Settings):

  donation grades   labels -> amount_steps / project_grade_cuts   bigger donors come in -> add a top step
  likelihood bands  bands -> very_high / high / medium            how many people the team can nurture
  money anchors     ₹ crore anchor_5 / anchor_10 of money scores  rupee values drift over the years
  Layer 3 weights   layer3 -> scores / overall                    the team's priorities (display only)
  source trust      confidence -> source_tiers / other_tier       new websites and sources appear

Everything else (scoring rules, points, word lists, count curves) is edited by hand in scoring_config.yaml.
Model settings (folds, seeds, trees…) are in the code (ranker.py, readers.py): they are not for the team.

  scoring_config.yaml       the defaults
  scoring_overrides.yaml    what was changed in the app, applied on top of the defaults (delete it to reset)
"""
import copy
import hashlib
import os
import re

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(HERE, "scoring_config.yaml")
OVERRIDES_FILE = os.path.join(HERE, "scoring_overrides.yaml")
DISPLAY_ONLY = ("bands", "layer3")     # sections that change what is shown, not the scores or the model


# ============================================================================ load / save
def load_base(path=None):
    with open(path or CONFIG_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_overrides():
    """[{path: [...], value: ...}, ...] — what was changed in the app."""
    if not os.path.exists(OVERRIDES_FILE):
        return []
    with open(OVERRIDES_FILE, encoding="utf-8") as f:
        return (yaml.safe_load(f) or {}).get("overrides", []) or []


def load_config(path=None):
    """Defaults + the app's changes. A change whose place no longer exists in the defaults is skipped."""
    cfg = load_base(path)
    if path is None:
        for o in load_overrides():
            _set(cfg, o["path"], o["value"])
    return cfg


def editable_paths(cfg):
    """The places the app may change: grade steps, project cuts, the 3 bands, each money anchor pair,
    the weights of each Layer 3 score and of the overall score, the source trust tiers."""
    paths = [("labels", "amount_steps"), ("labels", "project_grade_cuts")]
    paths += [("bands", k) for k in ("very_high", "high", "medium")]
    paths += [p + (k,) for p, _ in money_anchors(cfg) for k in ("anchor_5", "anchor_10")]
    paths += [("layer3", "scores", k) for k in cfg.get("layer3", {}).get("scores", {})] + [("layer3", "overall")]
    paths += [("confidence", "source_tiers"), ("confidence", "other_tier")]
    return paths


def save_overrides(cfg):
    """Keep only the editable values that differ from the defaults."""
    base = load_base()
    out = [{"path": list(p), "value": _get(cfg, p)} for p in editable_paths(cfg) if _get(cfg, p) != _get(base, p)]
    if not out:
        reset_overrides()
        return 0
    with open(OVERRIDES_FILE, "w", encoding="utf-8") as f:
        f.write("# Changed in the app (⚙️ Settings). Applied on top of scoring_config.yaml.\n"
                "# Delete this file to go back to the defaults.\n")
        yaml.safe_dump({"overrides": out}, f, allow_unicode=True, sort_keys=False)
    return len(out)


def reset_overrides():
    if os.path.exists(OVERRIDES_FILE):
        os.remove(OVERRIDES_FILE)


def fingerprint(part="model"):
    """Changes when the settings of one part change. 'model': what needs a rebuild (scoring, grades);
    'display': bands and Layer 3, which the app recomputes on the spot."""
    cfg = load_config()
    keep = {k: v for k, v in cfg.items() if (k in DISPLAY_ONLY) == (part == "display")}
    return hashlib.sha256(yaml.safe_dump(keep, sort_keys=True, allow_unicode=True).encode()).hexdigest()


def _get(cfg, path):
    node = cfg
    try:
        for k in path:
            node = node[k]
        return node
    except (KeyError, IndexError, TypeError):
        return None


def _set(cfg, path, value):
    parent = _get(cfg, path[:-1])
    try:
        if parent is None or path[-1] not in (parent if isinstance(parent, dict) else range(len(parent))):
            return False
        parent[path[-1]] = value
        return True
    except TypeError:
        return False


# ============================================================================ money anchors
def money_anchors(cfg):
    """[(path, name), ...] for every money score (₹ crore) with anchors: log_scale entries + group parts
    with unit 'crore'. path points at the dict that holds anchor_5 / anchor_10."""
    out = [(("log_scale", k), v.get("label", k)) for k, v in cfg.get("log_scale", {}).items() if "anchor_5" in v]
    for g, grp in cfg.get("groups", {}).items():
        for i, c in enumerate(grp.get("components", [])):
            if isinstance(c, dict) and c.get("unit") == "crore" and "anchor_5" in c:
                out.append((("groups", g, "components", i), f"{g} {grp.get('name', '')} · {c.get('name', i + 1)}"))
    return out


# ============================================================================ checks
def validate(cfg):
    """Plain-language problems with the editable numbers. Empty list = fine."""
    errs = []
    lab = cfg.get("labels", {})
    steps = lab.get("amount_steps", [])
    if not steps or steps[0] <= 0 or any(b <= a for a, b in zip(steps, steps[1:])):
        errs.append("Donation grades: need at least one step, all above ₹0, each bigger than the one before.")
    cuts = [c[0] for c in lab.get("project_grade_cuts", [])]
    if any(b <= a for a, b in zip(cuts, cuts[1:])):
        errs.append("Donation grades: project-count cuts must go up step by step.")
    b = cfg.get("bands", {})
    if not (100 >= b.get("very_high", 99) >= b.get("high", 95) >= b.get("medium", 80) >= 0):
        errs.append("Likelihood bands: need 100 ≥ very high ≥ high ≥ medium ≥ 0.")
    for path, name in money_anchors(cfg):
        a5, a10 = _get(cfg, path + ("anchor_5",)), _get(cfg, path + ("anchor_10",))
        if not (isinstance(a5, (int, float)) and isinstance(a10, (int, float)) and 0 < a5 < a10):
            errs.append(f"Money anchors · {name}: need 0 < score-5 amount < score-10 amount (got {a5}, {a10}).")
    l3 = cfg.get("layer3", {})
    for name, w in list(l3.get("scores", {}).items()) + [("Overall", l3.get("overall", {}))]:
        vals = list((w or {}).values())
        if not vals or any(not isinstance(v, (int, float)) or v < 0 for v in vals) or sum(vals) <= 0:
            errs.append(f"Layer 3 · {name}: weights must be 0 or more, with at least one above 0.")
    if set(l3.get("overall", {})) - set(l3.get("scores", {})):
        errs.append("Layer 3 · Overall: weights only for the five scores.")
    conf = cfg.get("confidence", {})
    for i, t in enumerate(conf.get("source_tiers", []), 1):
        ok = isinstance(t.get("tier"), (int, float)) and 0 <= t["tier"] <= 1 and str(t.get("match", "")).strip()
        try:
            re.compile(str(t.get("match", "")))
        except re.error:
            ok = False
        if not ok:
            errs.append(f"Source trust · row {i}: need a trust from 0 to 1 and a valid 'source contains' pattern.")
    ot = conf.get("other_tier")
    if not (isinstance(ot, (int, float)) and 0 <= ot <= 1):
        errs.append("Source trust · any other source: need a trust from 0 to 1.")
    return errs


# ============================================================================ push into the modules
def apply(cfg):
    """Donation grades, bands and Layer 3 numbers from cfg into ranker / layer3.
    (Money anchors are read by scoring.py from the config itself.)"""
    import layer3 as l3
    import ranker as rk

    lab = cfg.get("labels", {})
    if lab.get("amount_steps"):
        rk.AMOUNT_STEPS = [float(s) for s in lab["amount_steps"]]
    if lab.get("project_grade_cuts"):
        rk.GRADE_CUTS = [(int(c), int(g)) for c, g in lab["project_grade_cuts"]]
    if cfg.get("bands"):
        rk.BANDS = dict(rk.BANDS, **cfg["bands"])
    if cfg.get("layer3"):
        l3.configure(dict(copy.deepcopy(cfg["layer3"]), recency=cfg.get("confidence", {}).get("recency")))
