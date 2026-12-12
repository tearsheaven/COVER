from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from scipy.stats import binom


def value(summary: dict, branch: str, key: str) -> str:
    return f"{100 * float(summary[branch][key]):.2f}"


def familywise_lower(mean: float, clusters: int, alpha: float) -> float:
    if clusters < 1:
        raise ValueError("at least one independent cluster is required")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    return mean - math.sqrt(math.log(1 / alpha) / (2 * clusters))


def log_interpolated_binomial_survival(
    total: float,
    clusters: int,
    probability: float,
) -> float:
    """Bentkus' log-linear binomial survival at a fractional total."""
    if clusters < 1:
        raise ValueError("at least one independent cluster is required")
    if not 0 <= total <= clusters:
        raise ValueError("total must lie in [0, clusters]")
    if not 0 < probability < 1:
        raise ValueError("probability must lie in (0, 1)")

    lower = math.floor(total)
    fraction = total - lower
    log_lower = float(binom.logsf(lower - 1, clusters, probability))
    if fraction <= 1e-12 or lower >= clusters:
        return log_lower
    log_upper = float(binom.logsf(lower, clusters, probability))
    return (1.0 - fraction) * log_lower + fraction * log_upper


def bentkus_pvalue(
    mean: float,
    clusters: int,
    *,
    null_mean: float = 0.5,
) -> float:
    """Finite-sample upper-tail p-value bound for independent [0,1] values."""
    if not 0 <= mean <= 1:
        raise ValueError("mean must lie in [0, 1]")
    log_tail = log_interpolated_binomial_survival(
        clusters * mean,
        clusters,
        null_mean,
    )
    return min(1.0, math.exp(1.0 + log_tail))


def holm_adjusted_pvalues(pvalues: dict[str, float]) -> dict[str, float]:
    """Return Holm step-down FWER-adjusted p-values."""
    ordered = sorted(pvalues.items(), key=lambda item: (item[1], item[0]))
    adjusted: dict[str, float] = {}
    running = 0.0
    family_size = len(ordered)
    for rank, (name, pvalue) in enumerate(ordered):
        running = max(running, (family_size - rank) * pvalue)
        adjusted[name] = min(1.0, running)
    return adjusted


def format_pvalue(result: float) -> str:
    if result < 0.0001:
        exponent = math.floor(math.log10(result))
        mantissa = result / (10 ** exponent)
        return rf"{mantissa:.2f}\times10^{{{exponent}}}"
    return f"{result:.5f}"


def report_statistics(path: Path) -> dict[str, float | int | dict]:
    summary = json.loads(path.read_text(encoding="utf-8"))["summary"]
    clusters = int(summary["active_independent_clusters"])
    necessity_mean = float(summary["necessity"]["mean_exact_midrank"])
    sufficiency_mean = float(summary["sufficiency"]["mean_exact_midrank"])
    necessity_p = bentkus_pvalue(necessity_mean, clusters)
    sufficiency_p = bentkus_pvalue(sufficiency_mean, clusters)
    return {
        "summary": summary,
        "clusters": clusters,
        "necessity_mean": necessity_mean,
        "sufficiency_mean": sufficiency_mean,
        "necessity_p": necessity_p,
        "sufficiency_p": sufficiency_p,
        "dataset_p": max(necessity_p, sufficiency_p),
    }


def report_macros(
    prefix: str,
    statistics: dict | Path,
    *,
    per_claim_alpha: float,
    single_alpha: float = 0.05,
) -> list[tuple[str, str]]:
    if isinstance(statistics, Path):
        statistics = report_statistics(statistics)
    summary = statistics["summary"]
    clusters = int(statistics["clusters"])
    necessity_mean = float(statistics["necessity_mean"])
    sufficiency_mean = float(statistics["sufficiency_mean"])
    necessity_p = float(statistics["necessity_p"])
    sufficiency_p = float(statistics["sufficiency_p"])
    dataset_p = float(statistics["dataset_p"])
    necessity_lower = familywise_lower(necessity_mean, clusters, per_claim_alpha)
    sufficiency_lower = familywise_lower(sufficiency_mean, clusters, per_claim_alpha)
    necessity_single = familywise_lower(necessity_mean, clusters, single_alpha)
    sufficiency_single = familywise_lower(sufficiency_mean, clusters, single_alpha)
    deletion_flip = float(
        summary["necessity"].get("selected_view_flip_rate_on_originally_correct", 0.0)
    )
    insertion_retention = float(
        summary["sufficiency"].get(
            "selected_view_accuracy_on_originally_correct", 0.0
        )
    )
    return [
        (f"{prefix}Clusters", str(clusters)),
        (f"{prefix}Accuracy", f"{100 * float(summary['original_accuracy']):.2f}"),
        (f"{prefix}NRank", value(summary, "necessity", "mean_exact_midrank")),
        (f"{prefix}NLower", f"{100 * necessity_lower:.2f}"),
        (f"{prefix}NSingleLower", f"{100 * necessity_single:.2f}"),
        (f"{prefix}URank", value(summary, "sufficiency", "mean_exact_midrank")),
        (f"{prefix}ULower", f"{100 * sufficiency_lower:.2f}"),
        (f"{prefix}USingleLower", f"{100 * sufficiency_single:.2f}"),
        (f"{prefix}NP", format_pvalue(necessity_p)),
        (f"{prefix}UP", format_pvalue(sufficiency_p)),
        (f"{prefix}DatasetP", format_pvalue(dataset_p)),
        (f"{prefix}DeletionFlip", f"{100 * deletion_flip:.2f}"),
        (f"{prefix}InsertionRetention", f"{100 * insertion_retention:.2f}"),
        (
            f"{prefix}Pass",
            "yes" if necessity_lower > 0.5 and sufficiency_lower > 0.5 else "no",
        ),
        (
            f"{prefix}SinglePass",
            "yes" if dataset_p <= single_alpha else "no",
        ),
    ]


def parse_report_spec(specification: str) -> tuple[str, Path]:
    if "=" not in specification:
        raise ValueError("report must have the form PREFIX=PATH")
    prefix, path = specification.split("=", 1)
    if not prefix or not path:
        raise ValueError("report prefix and path must be non-empty")
    return prefix, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report",
        action="append",
        required=True,
        help="Repeatable PREFIX=PATH report specification.",
    )
    parser.add_argument(
        "--primary-prefix",
        action="append",
        required=True,
        help="Repeat for every report in the family-wise confirmatory set.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--family-alpha",
        type=float,
        default=0.05,
        help="Family-wise alpha for Holm correction over primary report rows.",
    )
    args = parser.parse_args()
    reports = [parse_report_spec(specification) for specification in args.report]
    prefixes = [prefix for prefix, _ in reports]
    if len(set(prefixes)) != len(prefixes):
        raise ValueError("report prefixes must be unique")
    primary = set(args.primary_prefix)
    if not primary <= set(prefixes):
        raise ValueError("every primary prefix must identify a supplied report")
    per_claim_alpha = args.family_alpha / len(primary)
    rows = [
        (
            "",
            "% Generated from common-view reports. Hoeffding lower bounds are retained "
            "as sensitivity; confirmatory decisions use Bentkus endpoint p-values, "
            "an intersection-union dataset p-value, and Holm FWER correction.",
        ),
        ("CoverFamilyAlpha", f"{100 * args.family_alpha:.2f}"),
        ("CoverPerClaimAlpha", f"{100 * per_claim_alpha:.2f}"),
        ("CoverPrimaryRows", str(len(primary))),
    ]
    statistics = {prefix: report_statistics(path) for prefix, path in reports}
    holm = holm_adjusted_pvalues(
        {
            prefix: float(statistics[prefix]["dataset_p"])
            for prefix in primary
        }
    )
    for prefix, _ in reports:
        row_alpha = per_claim_alpha if prefix in primary else 0.05
        rows += report_macros(
            prefix,
            statistics[prefix],
            per_claim_alpha=row_alpha,
        )
        dataset_p = float(statistics[prefix]["dataset_p"])
        adjusted = holm.get(prefix)
        rows += [
            (
                f"{prefix}HolmP",
                format_pvalue(adjusted) if adjusted is not None else r"\textemdash",
            ),
            (
                f"{prefix}HolmPass",
                "yes"
                if (
                    adjusted <= args.family_alpha
                    if adjusted is not None
                    else dataset_p <= 0.05
                )
                else "no",
            ),
        ]
    lines = []
    for name, result in rows:
        if not name:
            lines.append(result)
        else:
            lines.append(f"\\newcommand{{\\{name}}}{{{result}}}")
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
