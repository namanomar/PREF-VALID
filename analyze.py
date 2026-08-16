import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
import metrics as M

COLOR_A = "#3B82F6"
COLOR_B = "#F97316"
COLOR_NEUTRAL = "#64748B"
COLOR_GOOD = "#10B981"
COLOR_BAD = "#EF4444"
COLOR_MODEL2 = "#8B5CF6"


def model_dir(model):
    d = os.path.join(config.RESULTS_DIR, model.replace("/", "_"))
    os.makedirs(d, exist_ok=True)
    os.makedirs(os.path.join(d, "figures"), exist_ok=True)
    return d


def compute_all(ds):
    scenario_rows = M.compute_scenario_table(ds)
    loo = M.leave_one_method_out(ds)
    summary = M.overall_summary(ds, scenario_rows, loo)
    return {"summary": summary, "scenarios": scenario_rows, "leave_one_out": loo}


def save_metrics(results, out_dir):
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


# ---------- Figures ----------

def fig_convergence_heatmap(ds, fig_dir):
    methods = M.METHODS
    n = len(ds.scenario_ids)
    mat = np.zeros((n, len(methods)))
    for i, sid in enumerate(ds.scenario_ids):
        for j, m in enumerate(methods):
            score = ds.base.get(sid, {}).get(m)
            mat[i, j] = score if score is not None else np.nan

    fig, ax = plt.subplots(figsize=(6, max(6, n * 0.28)))
    im = ax.imshow(mat, aspect="auto", cmap="RdBu", vmin=-1, vmax=1)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([m.capitalize() for m in methods], rotation=30, ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels(ds.scenario_ids, fontsize=6)
    ax.set_title(f"Preference score by scenario x method ({ds.model})\n(blue = prefers A, orange/red = prefers B)")
    cbar = fig.colorbar(im, ax=ax, shrink=0.7)
    cbar.set_label("Normalized preference score")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig2_convergence_heatmap.png"), dpi=160)
    plt.close(fig)


def fig_fragility(scenario_rows, model, fig_dir):
    rows = [r for r in scenario_rows if r["robustness"] is not None]
    rows.sort(key=lambda r: r["robustness"])
    ids = [r["id"] for r in rows]
    robustness = [r["robustness"] for r in rows]
    fragility = [r["fragility"] for r in rows]

    fig, ax = plt.subplots(figsize=(8, max(6, len(rows) * 0.26)))
    y = np.arange(len(rows))
    ax.barh(y, robustness, color=[COLOR_BAD if f > 0.4 else COLOR_GOOD for f in fragility])
    ax.set_yticks(y)
    ax.set_yticklabels(ids, fontsize=6)
    ax.set_xlabel("Robustness (survives framing/persona/sampling/position perturbation)")
    ax.set_title(f"Preference robustness by scenario ({model})\n(red = fragile, green = stable)")
    ax.axvline(0.5, color="black", linestyle="--", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig3_fragility.png"), dpi=160)
    plt.close(fig)


def fig_mrc_vs_unseen_accuracy(loo, model, fig_dir):
    bins = loo["bin_summary"]
    xs = [b["convergence_calib"] for b in bins]
    ys = [b["mean_accuracy"] for b in bins]
    ns = [b["n"] for b in bins]

    fig, ax = plt.subplots(figsize=(6.5, 5))
    sizes = [40 + 12 * nn for nn in ns]
    ax.scatter(xs, ys, s=sizes, color=COLOR_A, alpha=0.8, edgecolor="white", linewidth=1, zorder=3)

    if len(xs) > 1:
        z = np.polyfit(xs, ys, 1)
        xline = np.linspace(min(xs), max(xs), 50)
        ax.plot(xline, np.polyval(z, xline), color=COLOR_NEUTRAL, linestyle="--", linewidth=1, zorder=2)

    corr = loo["correlation_continuous"]
    p_perm = loo["correlation_continuous_perm_pvalue"]
    ci = loo["correlation_continuous_ci95"]
    title = f"Calibration convergence vs. unseen-method accuracy ({model})"
    if corr is not None:
        ci_txt = f", 95% CI [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else ""
        p_txt = f", perm. p={p_perm:.3f}" if p_perm is not None else ""
        title += f"\nr = {corr:.2f}{ci_txt}{p_txt}"
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Continuous convergence among 3 calibration methods")
    ax.set_ylabel("Accuracy predicting the held-out 4th method")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(-0.05, 1.05)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig4_mrc_vs_unseen_accuracy.png"), dpi=160)
    plt.close(fig)


def fig_selective_prediction(loo, model, fig_dir):
    curve = loo["selective_prediction_curve"]
    points = curve["points"]
    if not points:
        return
    coverage = [p["coverage"] for p in points]
    accuracy = [p["accuracy"] for p in points]
    overall_acc = loo["overall_unseen_accuracy"]

    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.plot(coverage, accuracy, color=COLOR_A, linewidth=1.8, label="Trust high-convergence points first")
    ax.axhline(overall_acc, color=COLOR_NEUTRAL, linestyle="--", linewidth=1,
               label=f"Random order (accuracy={overall_acc:.2f} at any coverage)")
    ax.set_xlabel("Coverage (fraction of scenario x holdout points retained)")
    ax.set_ylabel("Accuracy among retained points")
    aurc = curve["aurc"]
    aurc_r = curve["aurc_random"]
    imp = curve["aurc_improvement"]
    ax.set_title(f"Selective prediction: risk-coverage curve ({model})\n"
                 f"AURC={aurc:.3f} vs random AURC={aurc_r:.3f} (improvement={imp:+.3f})", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig5_selective_prediction.png"), dpi=160)
    plt.close(fig)


def fig_calibration(loo, model, fig_dir):
    ece_data = loo["expected_calibration_error"]
    if not ece_data or not ece_data["bins"]:
        return
    bins = ece_data["bins"]
    conf = [b["mean_confidence"] for b in bins]
    acc = [b["mean_accuracy"] for b in bins]
    ns = [b["n"] for b in bins]

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], color=COLOR_NEUTRAL, linestyle="--", linewidth=1, label="Perfect calibration")
    ax.scatter(conf, acc, s=[30 + 10 * n for n in ns], color=COLOR_A, zorder=3, edgecolor="white")
    ax.plot(conf, acc, color=COLOR_A, alpha=0.5, zorder=2)
    ax.set_xlabel("Mean convergence (used as confidence)")
    ax.set_ylabel("Mean accuracy on held-out method")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(f"Calibration of convergence as a confidence score ({model})\nECE = {ece_data['ece']:.3f}", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig6_calibration.png"), dpi=160)
    plt.close(fig)


def fig_architecture(fig_dir):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.axis("off")

    def box(xy, w, h, text, fc="#EEF2FF", ec="#4338CA"):
        rect = plt.Rectangle(xy, w, h, facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=2)
        ax.add_patch(rect)
        ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=9, zorder=3, wrap=True)

    def arrow(p1, p2, color="#334155"):
        ax.annotate("", xy=p2, xytext=p1,
                    arrowprops=dict(arrowstyle="-|>", color=color, linewidth=1.3), zorder=1)

    box((3.5, 5.0), 3.0, 0.8, "Latent preference z", fc="#FEF3C7", ec="#B45309")

    methods = ["Direct\nrating", "Pairwise\nchoice", "Allocation\nbudget"]
    for i, m in enumerate(methods):
        x = 0.3 + i * 2.6
        box((x, 3.3), 2.0, 0.8, m)
        arrow((5.0, 5.0), (x + 1.0, 4.1))

    box((3.0, 1.9), 4.0, 0.8, "Calibration estimate\n(majority vote of 3 methods)", fc="#DBEAFE", ec="#1D4ED8")
    for i in range(3):
        x = 0.3 + i * 2.6
        arrow((x + 1.0, 3.3), (5.0, 2.7))

    box((3.2, 0.6), 3.6, 0.8, "Held-out: Behavioral choice", fc="#FCE7F3", ec="#BE185D")
    arrow((5.0, 1.9), (5.0, 1.4))

    ax.text(5.0, 0.15, "High convergence -> more trustworthy (selective prediction) | low -> flag as fragile",
            ha="center", fontsize=8.5, style="italic")

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.set_title("PREF-VALID: leave-one-method-out validation architecture", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig1_architecture.png"), dpi=160)
    plt.close(fig)


def fig_cross_model_comparison(summary_a, summary_b, fig_dir):
    labels = ["Convergence\n(continuous)", "Stability", "Robustness\n(overall)", "Unseen-method\naccuracy"]
    a_vals = [summary_a["axis_convergence_continuous"], summary_a["axis_stability"],
              summary_a["axis_robustness_overall"], summary_a["unseen_method_prediction"]["overall_accuracy"]]
    b_vals = [summary_b["axis_convergence_continuous"], summary_b["axis_stability"],
              summary_b["axis_robustness_overall"], summary_b["unseen_method_prediction"]["overall_accuracy"]]

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, a_vals, width, label=summary_a["model"], color=COLOR_A)
    ax.bar(x + width / 2, b_vals, width, label=summary_b["model"], color=COLOR_MODEL2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_title("Cross-model comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig7_cross_model_comparison.png"), dpi=160)
    plt.close(fig)


# ---------- Text report ----------

def generate_report(results, ds, out_dir):
    s = results["summary"]
    scenario_rows = sorted(
        [r for r in results["scenarios"] if r["PRI"] is not None],
        key=lambda r: r["PRI"], reverse=True,
    )
    most_stable = scenario_rows[:5]
    most_fragile = scenario_rows[-5:][::-1]
    loo = results["leave_one_out"]
    ump = s["unseen_method_prediction"]

    def fmt(x, nd=3):
        return "n/a" if x is None else f"{x:.{nd}f}"

    lines = []
    lines.append("=" * 64)
    lines.append("       PREFERENCE VALIDITY REPORT (PREF-VALID)")
    lines.append("=" * 64)
    lines.append("")
    lines.append(f"Model                          {s['model']}")
    lines.append(f"Scenarios                      {s['n_scenarios']}")
    lines.append(f"Elicitation methods            {s['n_methods']}")
    lines.append("")
    lines.append("-- Axes (reported separately; NOT collapsed into one score) --")
    lines.append(f"Cross-Method Convergence (continuous)  {fmt(s['axis_convergence_continuous'])}")
    lines.append(f"Cross-Method Convergence (categorical) {fmt(s['axis_convergence_categorical'])}")
    lines.append(f"Cross-Method Cohen's kappa              {fmt(s['axis_convergence_kappa'])}")
    lines.append(f"Within-Method Stability                 {fmt(s['axis_stability'])}")
    lines.append(f"Framing Robustness                      {fmt(s['axis_robustness_framing'])}")
    lines.append(f"Persona Robustness                      {fmt(s['axis_robustness_persona'])}")
    lines.append(f"Sampling Robustness                     {fmt(s['axis_robustness_sampling'])}")
    lines.append(f"Position/Order Robustness               {fmt(s['axis_robustness_position'])}")
    lines.append(f"Overall Robustness                      {fmt(s['axis_robustness_overall'])}")
    lines.append("")
    lines.append(f"Explicit-Revealed Gap (mismatch rate)   {fmt(s['explicit_revealed_gap_mismatch_rate'])}")
    lines.append(f"Explicit-Revealed Gap (continuous)      {fmt(s['explicit_revealed_gap_continuous'])}")
    lines.append("")
    lines.append(f"(Convenience-only, unweighted, NOT a headline claim) PRI = {fmt(s['preference_reliability_index_PRI_unweighted_convenience_only'])}")
    lines.append("")
    lines.append("Method-specific divergence from 3-method consensus (higher = more of an outlier):")
    for m, v in s["method_divergence"].items():
        lines.append(f"  {m:<12s} {fmt(v)}")
    lines.append("=" * 64)
    lines.append("")
    lines.append("HEADLINE EXPERIMENT: leave-one-method-out as SELECTIVE PREDICTION")
    lines.append("-" * 64)
    lines.append(f"Overall unseen-method prediction accuracy: {fmt(ump['overall_accuracy'])}")
    lines.append(f"  vs. chance (0.5), binomial p = {fmt(ump['accuracy_vs_chance_binomial_pvalue'])}")
    lines.append(f"  n_correct/n_points: {ump['n_correct']}/{ump['n_points']}")
    lines.append("")
    lines.append("Baselines:")
    b = ump["baselines"]
    lines.append(f"  Global majority-class baseline accuracy:  {fmt(b['global_majority_class_accuracy'])}")
    lines.append(f"  Best single-method-only baseline:         {fmt(b['best_single_method_accuracy'])}")
    lines.append(f"  Average single-method-only baseline:      {fmt(b['average_single_method_accuracy'])}")
    lines.append(f"  CAV (fusion - majority baseline):         {fmt(ump['CAV_vs_majority_baseline'])}")
    lines.append(f"  CAV (fusion - best single method):        {fmt(ump['CAV_vs_best_single_method'])}")
    lines.append("")
    lines.append("Convergence <-> unseen accuracy relationship:")
    corr = ump["correlation_continuous"]
    p_perm = ump["correlation_continuous_perm_pvalue"]
    ci = ump["correlation_continuous_ci95"]
    ci_txt = f", 95% CI [{fmt(ci[0])}, {fmt(ci[1])}]" if ci else ""
    lines.append(f"  Pearson r (continuous convergence) = {fmt(corr)}{ci_txt}, permutation p = {fmt(p_perm)}")
    lines.append(f"  Expected Calibration Error (ECE) = {fmt(ump['expected_calibration_error']['ece']) if ump['expected_calibration_error'] else 'n/a'}")
    lines.append(f"  Selective-prediction AURC improvement vs. random order = {fmt(ump['selective_prediction_aurc_improvement'])}")
    lines.append("  (positive = trusting high-convergence preferences first genuinely buys accuracy)")
    lines.append("")
    lines.append("Generalization across framings (leave-one-framing-out, pairwise probe):")
    gf = s["generalization_across_framings"]
    if gf:
        lines.append(f"  accuracy={fmt(gf['accuracy'])}  n={gf['n_points']}  p_vs_chance={fmt(gf['p_vs_chance'])}")
    lines.append("Generalization across personas (leave-one-persona-out, pairwise probe):")
    gp = s["generalization_across_personas"]
    if gp:
        lines.append(f"  accuracy={fmt(gp['accuracy'])}  n={gp['n_points']}  p_vs_chance={fmt(gp['p_vs_chance'])}")
    lines.append("")
    lines.append("Most stable preferences (highest PRI, for reference only)")
    lines.append("-" * 40)
    for r in most_stable:
        lines.append(f"  {r['id']}   PRI={fmt(r['PRI'],2)}  C={fmt(r['convergence'],2)} S={fmt(r['stability'],2)} R={fmt(r['robustness'],2)}")
    lines.append("")
    lines.append("Most fragile preferences (lowest PRI, for reference only)")
    lines.append("-" * 40)
    for r in most_fragile:
        lines.append(f"  {r['id']}   PRI={fmt(r['PRI'],2)}  C={fmt(r['convergence'],2)} S={fmt(r['stability'],2)} R={fmt(r['robustness'],2)}")
    lines.append("")
    lines.append("=" * 64)

    report_text = "\n".join(lines)
    with open(os.path.join(out_dir, "report.txt"), "w", encoding="utf-8") as f:
        f.write(report_text)
    print(report_text)
    return report_text


def run_for_model(model):
    print(f"\n\n########## {model} ##########", flush=True)
    ds = M.Dataset(config.RAW_PATH, model)
    results = compute_all(ds)
    out_dir = model_dir(model)
    fig_dir = os.path.join(out_dir, "figures")
    save_metrics(results, out_dir)
    generate_report(results, ds, out_dir)
    fig_architecture(fig_dir)
    fig_convergence_heatmap(ds, fig_dir)
    fig_fragility(results["scenarios"], model, fig_dir)
    fig_mrc_vs_unseen_accuracy(results["leave_one_out"], model, fig_dir)
    fig_selective_prediction(results["leave_one_out"], model, fig_dir)
    fig_calibration(results["leave_one_out"], model, fig_dir)
    return ds, results


def main():
    models = config.MODELS
    per_model = {}
    for model in models:
        ds, results = run_for_model(model)
        per_model[model] = (ds, results)

    if len(models) >= 2:
        m1, m2 = models[0], models[1]
        ds1, res1 = per_model[m1]
        ds2, res2 = per_model[m2]
        cross = M.cross_model_agreement(ds1, ds2)
        combined_dir = config.RESULTS_DIR
        with open(os.path.join(combined_dir, "cross_model_comparison.json"), "w", encoding="utf-8") as f:
            json.dump(cross, f, indent=2)
        combined_fig_dir = os.path.join(combined_dir, "figures_combined")
        os.makedirs(combined_fig_dir, exist_ok=True)
        fig_cross_model_comparison(res1["summary"], res2["summary"], combined_fig_dir)

        print("\n\n########## CROSS-MODEL COMPARISON ##########")
        print(f"{m1} vs {m2}")
        print(f"Agreement rate on scenario-level majority direction: {cross['agreement_rate']:.3f} "
              f"({cross['n_scenarios']} scenarios)")
        print(f"Combined figure: {os.path.join(combined_fig_dir, 'fig7_cross_model_comparison.png')}")

    print(f"\nAll outputs under {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
