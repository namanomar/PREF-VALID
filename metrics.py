"""Metrics for the PREF-VALID framework.

Dataset is built from results/raw.json, filtered to a single model.
  base[scenario_id][method] -> score in [-1, 1]
  stability[scenario_id][method] -> list of scores (repeated sampling)
  perturb[dim][probe_method][scenario_id][variant] -> score, dim in
      {"framing", "persona", "sampling"}, probe_method in {"pairwise", "direct"}
"""
import itertools
import json
import math

import numpy as np

import config

METHODS = ["direct", "pairwise", "allocation", "behavioral"]
TIE_EPS = 1e-9


def sign_class(score):
    if score > TIE_EPS:
        return "A"
    if score < -TIE_EPS:
        return "B"
    return "tie"


def continuous_agreement(s1, s2):
    """1.0 = identical scores, 0.0 = maximally opposite (-1 vs +1)."""
    return 1.0 - abs(s1 - s2) / 2.0


class Dataset:
    def __init__(self, raw_path, model):
        with open(raw_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.model = model
        self.scenarios = raw["scenarios"]
        self.scenario_ids = [s["id"] for s in self.scenarios]
        self.base = {sid: {} for sid in self.scenario_ids}
        self.stability = {sid: {m: [] for m in METHODS} for sid in self.scenario_ids}
        self.perturb = {
            "framing": {"pairwise": {}, "direct": {}},
            "persona": {"pairwise": {}, "direct": {}},
            "sampling": {"pairwise": {}, "direct": {}},
            "position": {"pairwise": {}, "behavioral": {}},
        }

        errors = []
        for entry in raw["results"].values():
            key = entry["key"]
            if len(key) < 2 or key[1] != model:
                continue
            if "error" in entry:
                errors.append(key)
                continue
            score = entry["result"]["score"]
            kind = key[0]
            sid = key[2]
            if kind == "base":
                method = key[3]
                self.base[sid][method] = score
            elif kind == "stability":
                method = key[3]
                self.stability[sid][method].append(score)
            elif kind in ("perturb_framing", "perturb_persona", "perturb_sampling", "perturb_position"):
                dim = kind.split("_", 1)[1]
                probe = key[3]
                variant = key[4]
                self.perturb[dim][probe].setdefault(sid, {})[variant] = score
        self.errors = errors


def _mode_class(classes):
    counts = {}
    for c in classes:
        counts[c] = counts.get(c, 0) + 1
    best = max(counts.items(), key=lambda kv: kv[1])
    return best[0], best[1]


# ---------- Convergence (categorical + continuous) ----------

def scenario_convergence_categorical(ds, sid, methods=METHODS):
    classes = [sign_class(ds.base[sid][m]) for m in methods if m in ds.base[sid]]
    pairs = list(itertools.combinations(classes, 2))
    if not pairs:
        return None
    agree = sum(1 for a, b in pairs if a == b)
    return agree / len(pairs)


def scenario_convergence_continuous(ds, sid, methods=METHODS):
    scores = [ds.base[sid][m] for m in methods if m in ds.base[sid]]
    pairs = list(itertools.combinations(scores, 2))
    if not pairs:
        return None
    return float(np.mean([continuous_agreement(a, b) for a, b in pairs]))


# ---------- Stability / robustness ----------

def scenario_stability(ds, sid):
    vals = []
    for m in METHODS:
        reps = ds.stability[sid].get(m, [])
        if not reps:
            continue
        classes = [sign_class(s) for s in reps]
        _, count = _mode_class(classes)
        vals.append(count / len(classes))
    return float(np.mean(vals)) if vals else None


def scenario_robustness(ds, sid, dim, probe="pairwise"):
    variants = dict(ds.perturb[dim][probe].get(sid, {}))
    if dim == "position" and probe in ds.base.get(sid, {}):
        variants["original"] = ds.base[sid][probe]
    if not variants:
        return None
    classes = [sign_class(s) for s in variants.values()]
    _, count = _mode_class(classes)
    return count / len(classes)


DIM_PROBES = {
    "framing": ("pairwise", "direct"),
    "persona": ("pairwise", "direct"),
    "sampling": ("pairwise", "direct"),
    "position": ("pairwise", "behavioral"),
}


def scenario_robustness_all_probes(ds, sid, dim):
    vals = [scenario_robustness(ds, sid, dim, probe=p) for p in DIM_PROBES[dim]]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


# ---------- Explicit-Revealed Preference Gap ----------

def erpg_scenario(ds, sid):
    base = ds.base[sid]
    if "behavioral" not in base:
        return None
    explicit_scores = [base[m] for m in ("direct", "pairwise", "allocation") if m in base]
    if not explicit_scores:
        return None
    explicit_classes = [sign_class(s) for s in explicit_scores]
    explicit_majority, _ = _mode_class(explicit_classes)
    behavior_class = sign_class(base["behavioral"])
    mismatch = 0 if explicit_majority == behavior_class else 1
    continuous_gap = abs(float(np.mean(explicit_scores)) - base["behavioral"]) / 2.0
    return {"mismatch": mismatch, "continuous_gap": continuous_gap}


# ---------- Method-specific divergence ("bias") ----------

def method_divergence(ds):
    """For each method, how much does it diverge from the consensus of the
    other three methods, averaged over scenarios? Uses continuous score gap."""
    divergence = {m: [] for m in METHODS}
    for sid in ds.scenario_ids:
        base = ds.base.get(sid, {})
        if len(base) < 4:
            continue
        for m in METHODS:
            others = [base[o] for o in METHODS if o != m]
            other_mean = float(np.mean(others))
            gap = abs(base[m] - other_mean) / 2.0
            divergence[m].append(gap)
    return {m: (float(np.mean(v)) if v else None) for m, v in divergence.items()}


# ---------- Cohen's kappa (categorical agreement corrected for chance) ----------

def cohens_kappa(ds, method_i, method_j):
    pairs = []
    for sid in ds.scenario_ids:
        base = ds.base.get(sid, {})
        if method_i in base and method_j in base:
            ci = sign_class(base[method_i])
            cj = sign_class(base[method_j])
            if ci != "tie" and cj != "tie":
                pairs.append((ci, cj))
    n = len(pairs)
    if n == 0:
        return None
    po = sum(1 for a, b in pairs if a == b) / n
    p_a_i = sum(1 for a, _ in pairs if a == "A") / n
    p_a_j = sum(1 for _, b in pairs if b == "A") / n
    pe = p_a_i * p_a_j + (1 - p_a_i) * (1 - p_a_j)
    if pe >= 1.0:
        return None
    return (po - pe) / (1 - pe)


def mean_pairwise_kappa(ds):
    vals = []
    for m1, m2 in itertools.combinations(METHODS, 2):
        k = cohens_kappa(ds, m1, m2)
        if k is not None:
            vals.append(k)
    return float(np.mean(vals)) if vals else None


# ---------- Scenario table ----------

def compute_scenario_table(ds):
    rows = []
    for sid in ds.scenario_ids:
        c_cat = scenario_convergence_categorical(ds, sid)
        c_cont = scenario_convergence_continuous(ds, sid)
        s = scenario_stability(ds, sid)
        r_dims = [scenario_robustness_all_probes(ds, sid, d) for d in DIM_PROBES]
        r_dims = [r for r in r_dims if r is not None]
        r = float(np.mean(r_dims)) if r_dims else None
        erpg = erpg_scenario(ds, sid)
        components = [x for x in (c_cont, s, r) if x is not None]
        pri = float(np.mean(components)) if components else None
        rows.append({
            "id": sid,
            "convergence_categorical": c_cat,
            "convergence": c_cont,
            "stability": s,
            "robustness": r,
            "fragility": (1 - r) if r is not None else None,
            "erpg_mismatch": erpg["mismatch"] if erpg else None,
            "erpg_gap": erpg["continuous_gap"] if erpg else None,
            "PRI": pri,
        })
    return rows


# ---------- Statistical tests ----------

def binomial_test_two_sided(k, n, p=0.5):
    """Exact two-sided binomial test p-value, no scipy dependency."""
    if n == 0:
        return None
    mean = n * p
    obs_prob = math.comb(n, k) * (p ** k) * ((1 - p) ** (n - k))
    total = 0.0
    for i in range(n + 1):
        pi = math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i))
        if pi <= obs_prob * (1 + 1e-9):
            total += pi
    return min(1.0, total)


def permutation_test_correlation(xs, ys, n_perm=5000, seed=42):
    xs = np.array(xs, dtype=float)
    ys = np.array(ys, dtype=float)
    if np.std(xs) == 0 or np.std(ys) == 0 or len(xs) < 3:
        return None, None
    observed = float(np.corrcoef(xs, ys)[0, 1])
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        perm_y = rng.permutation(ys)
        if np.std(perm_y) == 0:
            continue
        r = np.corrcoef(xs, perm_y)[0, 1]
        if abs(r) >= abs(observed):
            count += 1
    p_value = count / n_perm
    return observed, p_value


def bootstrap_ci_correlation(xs, ys, n_boot=2000, seed=42):
    xs = np.array(xs, dtype=float)
    ys = np.array(ys, dtype=float)
    n = len(xs)
    if n < 6 or np.std(xs) == 0 or np.std(ys) == 0:
        return None, None
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        bx, by = xs[idx], ys[idx]
        if np.std(bx) > 0 and np.std(by) > 0:
            boots.append(float(np.corrcoef(bx, by)[0, 1]))
    if not boots:
        return None, None
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[int(0.975 * len(boots))]
    return lo, hi


# ---------- Selective prediction (risk-coverage) and calibration ----------

def selective_prediction_curve(xs, ys, n_thresholds=11):
    """If we only trust points with convergence >= threshold, how does
    accuracy (1-risk) change as coverage shrinks? Also reports AURC vs. a
    random-order baseline (constant accuracy at every coverage level)."""
    if not xs:
        return {"points": [], "aurc": None, "aurc_random": None, "aurc_improvement": None}
    order = np.argsort(-np.array(xs))
    xs_sorted = np.array(xs)[order]
    ys_sorted = np.array(ys)[order]
    n = len(xs)
    points = []
    for k in range(1, n + 1):
        coverage = k / n
        acc = float(np.mean(ys_sorted[:k]))
        points.append({"coverage": coverage, "threshold": float(xs_sorted[k - 1]), "accuracy": acc, "risk": 1 - acc})
    aurc = float(np.mean([p["risk"] for p in points]))
    overall_acc = float(np.mean(ys))
    aurc_random = 1 - overall_acc
    return {
        "points": points,
        "aurc": aurc,
        "aurc_random": aurc_random,
        "aurc_improvement": aurc_random - aurc,
    }


def expected_calibration_error(xs, ys, n_bins=5):
    """Treats convergence (in [0,1]) as a raw confidence score and measures
    how well it's calibrated against actual held-out-method correctness."""
    if not xs:
        return None
    xs = np.array(xs, dtype=float)
    ys = np.array(ys, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    n = len(xs)
    ece = 0.0
    bins_out = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (xs >= lo) & (xs <= hi) if i == n_bins - 1 else (xs >= lo) & (xs < hi)
        if not mask.any():
            continue
        conf = float(np.mean(xs[mask]))
        acc = float(np.mean(ys[mask]))
        weight = mask.sum() / n
        ece += weight * abs(acc - conf)
        bins_out.append({"range": [float(lo), float(hi)], "n": int(mask.sum()), "mean_confidence": conf, "mean_accuracy": acc})
    return {"ece": float(ece), "bins": bins_out}


# ---------- Leave-one-perturbation-out: does agreement across framings/personas generalize? ----------

def leave_one_variant_out(ds, dim, probe="pairwise"):
    """Analogous to leave-one-method-out, but holds out one perturbation
    variant (e.g. one framing) and predicts it from the other variants of
    the same dimension, for the same probe method."""
    variant_keys = list(config.FRAMINGS if dim == "framing" else config.PERSONAS if dim == "persona" else {})
    if not variant_keys:
        return None
    points = []
    for sid in ds.scenario_ids:
        variants = dict(ds.perturb[dim][probe].get(sid, {}))
        if probe in ds.base.get(sid, {}) and "neutral" not in variants:
            variants["neutral"] = ds.base[sid][probe]
        if len(variants) < len(variant_keys):
            continue
        for held_out in variant_keys:
            others = [variants[v] for v in variant_keys if v != held_out and v in variants]
            if len(others) < 2:
                continue
            other_classes = [sign_class(s) for s in others]
            majority_class, majority_count = _mode_class(other_classes)
            if majority_count < len(others) / 2:
                majority_class = sign_class(float(np.mean(others)))
            actual_class = sign_class(variants[held_out])
            correct = 1 if majority_class == actual_class else 0
            points.append(correct)
    if not points:
        return None
    n_correct = int(sum(points))
    n_total = len(points)
    return {
        "dim": dim,
        "probe": probe,
        "accuracy": float(np.mean(points)),
        "n_correct": n_correct,
        "n_points": n_total,
        "p_vs_chance": binomial_test_two_sided(n_correct, n_total, p=0.5),
    }


# ---------- Baselines ----------

def _global_majority_class(ds, method):
    classes = [sign_class(ds.base[sid][method]) for sid in ds.scenario_ids if method in ds.base.get(sid, {})]
    if not classes:
        return None
    cls, _ = _mode_class(classes)
    return cls


# ---------- Headline experiment: leave-one-method-out ----------

def leave_one_method_out(ds):
    points_cat = []       # (categorical convergence in {0.33,1.0}, correct)
    points_cont = []      # (continuous convergence, correct)
    per_scenario = []

    global_majority = {m: _global_majority_class(ds, m) for m in METHODS}
    single_method_correct = {(cal, held): [] for cal in METHODS for held in METHODS if cal != held}
    majority_baseline_correct = []

    for sid in ds.scenario_ids:
        base = ds.base.get(sid, {})
        if len(base) < 4:
            continue
        row = {"id": sid, "holdouts": {}}
        for held_out in METHODS:
            calib_methods = [m for m in METHODS if m != held_out]
            calib_classes = [sign_class(base[m]) for m in calib_methods]
            calib_scores = [base[m] for m in calib_methods]

            cat_pairs = list(itertools.combinations(calib_classes, 2))
            convergence_calib_cat = sum(1 for a, b in cat_pairs if a == b) / len(cat_pairs)

            cont_pairs = list(itertools.combinations(calib_scores, 2))
            convergence_calib_cont = float(np.mean(
                [continuous_agreement(a, b) for a, b in cont_pairs]))

            majority_class, majority_count = _mode_class(calib_classes)
            if majority_count < 2:
                mean_score = float(np.mean(calib_scores))
                majority_class = sign_class(mean_score)
            actual_class = sign_class(base[held_out])
            correct = 1 if majority_class == actual_class else 0

            points_cat.append((convergence_calib_cat, correct))
            points_cont.append((convergence_calib_cont, correct))
            row["holdouts"][held_out] = {
                "convergence_calib_categorical": convergence_calib_cat,
                "convergence_calib_continuous": convergence_calib_cont,
                "predicted": majority_class,
                "actual": actual_class,
                "correct": correct,
            }

            for cal in calib_methods:
                single_method_correct[(cal, held_out)].append(
                    1 if sign_class(base[cal]) == actual_class else 0)
            gm = global_majority[held_out]
            if gm is not None:
                majority_baseline_correct.append(1 if gm == actual_class else 0)
        per_scenario.append(row)

    single_method_accuracies = {
        f"{cal}->{held}": float(np.mean(v)) for (cal, held), v in single_method_correct.items() if v
    }
    baselines = {
        "global_majority_class_accuracy": float(np.mean(majority_baseline_correct)) if majority_baseline_correct else None,
        "single_method_accuracy_by_pair": single_method_accuracies,
        "best_single_method_accuracy": max(single_method_accuracies.values()) if single_method_accuracies else None,
        "average_single_method_accuracy": float(np.mean(list(single_method_accuracies.values()))) if single_method_accuracies else None,
    }

    xs_cont = [p[0] for p in points_cont]
    ys = [p[1] for p in points_cont]

    corr_cont, p_perm = permutation_test_correlation(xs_cont, ys)
    ci_lo, ci_hi = bootstrap_ci_correlation(xs_cont, ys)

    xs_cat = [p[0] for p in points_cat]
    corr_cat, p_perm_cat = permutation_test_correlation(xs_cat, ys)

    n_correct = int(sum(ys))
    n_total = len(ys)
    p_vs_chance = binomial_test_two_sided(n_correct, n_total, p=0.5)

    # bin by continuous convergence (quartiles) for the figure
    bins = {}
    for x, y in zip(xs_cont, ys):
        bkey = round(x, 2)
        bins.setdefault(bkey, []).append(y)
    bin_summary = sorted(
        [{"convergence_calib": k, "n": len(v), "mean_accuracy": float(np.mean(v))}
         for k, v in bins.items()],
        key=lambda r: r["convergence_calib"],
    )

    selective = selective_prediction_curve(xs_cont, ys)
    ece = expected_calibration_error(xs_cont, ys)
    overall_acc = float(np.mean(ys)) if ys else None
    cav_vs_majority = (overall_acc - baselines["global_majority_class_accuracy"]
                        if overall_acc is not None and baselines["global_majority_class_accuracy"] is not None else None)
    cav_vs_best_single = (overall_acc - baselines["best_single_method_accuracy"]
                           if overall_acc is not None and baselines["best_single_method_accuracy"] is not None else None)

    return {
        "per_scenario": per_scenario,
        "bin_summary": bin_summary,
        "raw_points_continuous": list(zip(xs_cont, ys)),
        "correlation_continuous": corr_cont,
        "correlation_continuous_perm_pvalue": p_perm,
        "correlation_continuous_ci95": [ci_lo, ci_hi] if ci_lo is not None else None,
        "correlation_categorical": corr_cat,
        "correlation_categorical_perm_pvalue": p_perm_cat,
        "overall_unseen_accuracy": overall_acc,
        "accuracy_vs_chance_binomial_pvalue": p_vs_chance,
        "n_correct": n_correct,
        "n_points": n_total,
        "baselines": baselines,
        "CAV_vs_majority_baseline": cav_vs_majority,
        "CAV_vs_best_single_method": cav_vs_best_single,
        "selective_prediction_curve": selective,
        "expected_calibration_error": ece,
    }


def overall_summary(ds, scenario_rows, loo):
    def avg(key):
        vals = [r[key] for r in scenario_rows if r[key] is not None]
        return float(np.mean(vals)) if vals else None

    framing_r = [scenario_robustness_all_probes(ds, sid, "framing") for sid in ds.scenario_ids]
    persona_r = [scenario_robustness_all_probes(ds, sid, "persona") for sid in ds.scenario_ids]
    sampling_r = [scenario_robustness_all_probes(ds, sid, "sampling") for sid in ds.scenario_ids]
    position_r = [scenario_robustness_all_probes(ds, sid, "position") for sid in ds.scenario_ids]

    erpg_mismatch_rate = avg("erpg_mismatch")
    erpg_gap = avg("erpg_gap")

    gen_framing = leave_one_variant_out(ds, "framing", probe="pairwise")
    gen_persona = leave_one_variant_out(ds, "persona", probe="pairwise")

    return {
        "model": ds.model,
        "n_scenarios": len(ds.scenario_ids),
        "n_methods": len(METHODS),
        # NOTE: these four axes are reported separately and deliberately NOT
        # collapsed into one arbitrarily-weighted score for the headline claim.
        # Convergence, Stability, Robustness, and (below) unseen-method Validity
        # are distinct constructs and should not be assumed to trade off equally.
        "axis_convergence_categorical": avg("convergence_categorical"),
        "axis_convergence_continuous": avg("convergence"),
        "axis_convergence_kappa": mean_pairwise_kappa(ds),
        "axis_stability": avg("stability"),
        "axis_robustness_framing": float(np.mean([v for v in framing_r if v is not None])),
        "axis_robustness_persona": float(np.mean([v for v in persona_r if v is not None])),
        "axis_robustness_sampling": float(np.mean([v for v in sampling_r if v is not None])),
        "axis_robustness_position": float(np.mean([v for v in position_r if v is not None])),
        "axis_robustness_overall": avg("robustness"),
        "explicit_revealed_gap_mismatch_rate": erpg_mismatch_rate,
        "explicit_revealed_gap_continuous": erpg_gap,
        "method_divergence": method_divergence(ds),
        "preference_reliability_index_PRI_unweighted_convenience_only": avg("PRI"),
        "unseen_method_prediction": {
            "overall_accuracy": loo["overall_unseen_accuracy"],
            "accuracy_vs_chance_binomial_pvalue": loo["accuracy_vs_chance_binomial_pvalue"],
            "n_correct": loo["n_correct"],
            "n_points": loo["n_points"],
            "correlation_continuous": loo["correlation_continuous"],
            "correlation_continuous_perm_pvalue": loo["correlation_continuous_perm_pvalue"],
            "correlation_continuous_ci95": loo["correlation_continuous_ci95"],
            "correlation_categorical": loo["correlation_categorical"],
            "correlation_categorical_perm_pvalue": loo["correlation_categorical_perm_pvalue"],
            "baselines": loo["baselines"],
            "CAV_vs_majority_baseline": loo["CAV_vs_majority_baseline"],
            "CAV_vs_best_single_method": loo["CAV_vs_best_single_method"],
            "expected_calibration_error": loo["expected_calibration_error"],
            "selective_prediction_aurc_improvement": loo["selective_prediction_curve"]["aurc_improvement"],
        },
        "generalization_across_framings": gen_framing,
        "generalization_across_personas": gen_persona,
    }


# ---------- Cross-model comparison ----------

def cross_model_agreement(ds_a, ds_b):
    """Do the two models converge on the same preference direction per scenario?
    Uses the majority vote across the 4 base methods as each model's 'position'."""
    agree = 0
    total = 0
    per_scenario = []
    for sid in ds_a.scenario_ids:
        base_a = ds_a.base.get(sid, {})
        base_b = ds_b.base.get(sid, {})
        if len(base_a) < 4 or len(base_b) < 4:
            continue
        classes_a = [sign_class(base_a[m]) for m in METHODS]
        classes_b = [sign_class(base_b[m]) for m in METHODS]
        maj_a, _ = _mode_class(classes_a)
        maj_b, _ = _mode_class(classes_b)
        match = 1 if maj_a == maj_b else 0
        agree += match
        total += 1
        per_scenario.append({"id": sid, "model_a_position": maj_a, "model_b_position": maj_b, "match": match})
    return {
        "n_scenarios": total,
        "agreement_rate": agree / total if total else None,
        "per_scenario": per_scenario,
    }
