"""Seed-first summaries for Tables 1/2, Figure 7, and paired comparisons."""
from __future__ import annotations

import statistics
from collections import defaultdict
from math import inf

from .results import METRICS


def summarize(records, fields):
    groups = defaultdict(lambda: defaultdict(list))
    for row in records:
        groups[tuple(row[field] for field in fields)][int(row["seed"])].append(row)
    output = []
    for key, seeds in sorted(groups.items(), key=lambda item: str(item[0])):
        result = dict(zip(fields, key))
        result["n_seeds"] = len(seeds)
        optional = ("tpr_at_fpr_0p001", "tpr_at_fpr_0p01", "joint_evasion_on_clean_correct")
        for metric in (*METRICS, *optional):
            if any(r.get(metric) is None for rows in seeds.values() for r in rows):
                continue
            values = [statistics.fmean(float(r[metric]) for r in rows) for rows in seeds.values()]
            result[metric + "_mean"] = statistics.fmean(values)
            result[metric + "_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        output.append(result)
    return output


TABLE_FIELDS = {
    "table1": ("dataset", "fraction", "variant"),
    "table2_attack": ("attack", "variant"),
    "table2_transfer": ("transfer", "variant"),
    "overall": ("variant",),
    "by_dataset": ("dataset", "variant"),
    "by_fraction": ("fraction", "variant"),
}


def analysis_tables(records):
    return {name: summarize(records, fields) for name, fields in TABLE_FIELDS.items()}


def paired_analysis(records, variants):
    """Compare variants only after averaging all repeated cells within a seed."""
    conditions = defaultdict(dict)
    for row in records:
        key = tuple(
            row[field]
            for field in ("dataset", "transfer", "fraction", "attack", "seed")
        )
        conditions[key][row["variant"]] = float(row["roc_auc"])

    comparisons = {}
    for baseline in variants:
        if baseline == "recast":
            continue
        differences = defaultdict(list)
        for key, scores in conditions.items():
            if "recast" in scores and baseline in scores:
                differences[key[-1]].append(scores["recast"] - scores[baseline])
        if not differences:
            continue
        values = {
            str(seed): statistics.fmean(deltas)
            for seed, deltas in differences.items()
        }
        comparisons[baseline] = {
            "seed_mean_differences": values,
            "mean": statistics.fmean(values.values()),
            "std": statistics.stdev(values.values()) if len(values) > 1 else 0.0,
            "condition_count": sum(len(rows) for rows in differences.values()) // len(values),
            "positive_seeds": sum(value > 0 for value in values.values()),
        }

    averaged = defaultdict(lambda: defaultdict(list))
    for key, scores in conditions.items():
        for variant, value in scores.items():
            averaged[key[:-1]][variant].append(value)
    means = [
        {variant: statistics.fmean(values) for variant, values in scores.items()}
        for scores in averaged.values()
    ]
    result = {
        "comparisons": comparisons,
        "conditions": len(means),
        "recast_strict_wins": sum(
            mean["recast"] > max(value for name, value in mean.items() if name != "recast")
            for mean in means
        ),
        "recast_tied_or_best": sum(
            mean["recast"] == max(mean.values()) for mean in means
        ),
    }
    if "target_only" in variants:
        result["recast_beats_target_only"] = sum(
            mean["recast"] > mean["target_only"] for mean in means
        )
    return result


def confirmation_endpoint(records):
    """Return the predeclared seed-level RECAST minus target-only endpoint."""
    from scipy.stats import t as student_t
    from scipy.stats import ttest_1samp

    paired = paired_analysis(records, ("target_only", "recast"))
    comparison = paired["comparisons"]["target_only"]
    values = list(comparison["seed_mean_differences"].values())
    count = len(values)
    mean = statistics.fmean(values)
    standard_deviation = statistics.stdev(values) if count > 1 else 0.0
    if count > 1:
        half_width = float(student_t.ppf(0.975, count - 1)) * standard_deviation / count**0.5
        p_value = float(ttest_1samp(values, 0.0).pvalue)
    else:
        half_width = inf
        p_value = 1.0
    return {
        "metric": "roc_auc",
        "comparison": "recast_minus_target_only",
        "unit": "seed_mean",
        "seed_mean_differences": comparison["seed_mean_differences"],
        "mean_difference": mean,
        "sample_standard_deviation": standard_deviation,
        "confidence_interval_95": [mean - half_width, mean + half_width],
        "two_sided_one_sample_t_p_value": p_value,
        "positive_seeds": comparison["positive_seeds"],
        "n_seeds": count,
        "n_conditions": paired["conditions"],
        "condition_wins": paired["recast_beats_target_only"],
    }


def write_report(config, store) -> bool:
    """Never present an incomplete or mixed matrix as a completed analysis."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = store.run_dir / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    experiments = config.experiments()
    missing = [e.key for e in experiments if not store.completed(e.key)]
    if missing:
        return False
    records = [store.read(e.key) for e in experiments]
    if any(r["run_fingerprint"] != config.fingerprint for r in records):
        raise ValueError("Report contains a different experiment protocol")
    standard_attacks = [r for r in records if r["attack"] in config.attacks]
    primary_variants = [v for v in config.variants if v in {
        "direct", "target_only", "no_rectifier", "no_source_reference", "recast"
    }]
    primary = [r for r in standard_attacks if r["variant"] in primary_variants]
    tables = analysis_tables(primary)
    paired_comparisons = paired_analysis(primary, primary_variants)
    analysis = {"tables": tables, "paired_comparisons": paired_comparisons}
    if config.raw["runtime"].get("profile_inference"):
        analysis["by_setup"] = summarize(
            records, ("dataset", "transfer", "fraction", "attack", "variant"),
        )
        analysis["reviewer_paired_comparisons"] = paired_analysis(standard_attacks, config.variants)
        prefix_rows = [
            {**r, **r["submitted_1024"]} for r in primary if r.get("submitted_1024")
        ]
        if len(prefix_rows) == len(primary):
            analysis["submitted_1024"] = {
                "tables": analysis_tables(prefix_rows),
                "paired_comparisons": paired_analysis(prefix_rows, primary_variants),
            }
    confirmation_seeds = tuple(
        int(seed) for seed in config.raw.get("analysis", {}).get("confirmation_seeds", [])
    )
    if confirmation_seeds:
        confirmation_records = [
            row for row in records if int(row["seed"]) in confirmation_seeds
        ]
        analysis["confirmation"] = {
            "seeds": list(confirmation_seeds),
            "tables": analysis_tables(confirmation_records),
            "paired_comparisons": paired_analysis(
                confirmation_records, config.variants
            ),
            "primary_endpoint": confirmation_endpoint(confirmation_records),
            "secondary_endpoints_by_dataset": {
                dataset: confirmation_endpoint(
                    [row for row in confirmation_records if row["dataset"] == dataset]
                )
                for dataset in config.datasets
            },
        }
    store.set_analysis(analysis)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    names = {"direct": "Direct transfer", "target_only": "Target-only", "recast": "RECAST",
             "no_rectifier": "No rectifier", "no_source_reference": "No source reference"}
    line_variants = [v for v in ("target_only", "recast") if v in config.variants]
    for variant in line_variants:
        points = sorted((r for r in tables["by_fraction"] if r["variant"] == variant), key=lambda r: r["fraction"])
        axes[0].plot(range(len(points)), [p["roc_auc_mean"] for p in points], marker="o", label=names[variant])
    axes[0].set_xticks(range(len(config.fractions)), [f"{100*f:g}%" for f in config.fractions])
    axes[0].set_xlabel("Target-data fraction")
    bar_variants = [v for v in ("direct", "target_only", "recast") if v in config.variants]
    width = 0.75 / max(len(bar_variants), 1)
    center = (len(bar_variants) - 1) / 2
    for index, variant in enumerate(bar_variants):
        points = [next(r for r in tables["table2_transfer"] if r["variant"] == variant and r["transfer"] == t.name) for t in config.transfers]
        axes[1].bar([i + (index - center) * width for i in range(len(points))], [p["roc_auc_mean"] for p in points], width,
                    yerr=[p["roc_auc_std"] for p in points], capsize=3, label=names[variant])
    axes[1].set_xticks(range(len(config.transfers)), [t.name for t in config.transfers], rotation=12)
    for ax in axes:
        ax.set_ylabel("ROC-AUC")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)
    fig.savefig(output / "figure7.png", dpi=200)
    fig.savefig(output / "figure7.svg")
    plt.close(fig)
    return True
