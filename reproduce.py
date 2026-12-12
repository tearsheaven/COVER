"""Replay COVER from model outputs, without images, checkpoints or GPU access."""
import argparse
import json
from pathlib import Path

import numpy as np

from paper.scripts.update_cover_results import bentkus_pvalue, holm_adjusted_pvalues
from scripts.counterfactual.analyze_score_identifiability import (
    center_score_matrix, directional_margins, strict_vector,
)

RESULTS = Path(__file__).resolve().parent / "results"
PRIMARY = ("m2cqa", "winoground", "cii")
MODELS = ("qwen35", "internvl35")


def centering():
    raw = np.load(RESULTS / "winoground_pairs.npy", allow_pickle=False)
    centered = center_score_matrix(raw)
    if not np.array_equal(raw.argmax(2), centered.argmax(2)):
        raise ValueError("Row centering changed a prediction")
    return {
        "pairs": len(raw),
        "unchanged_answers": int((raw.argmax(2) == centered.argmax(2)).sum()),
        "raw": float(strict_vector(directional_margins(raw)).mean()),
        "centered": float(strict_vector(directional_margins(centered)).mean()),
    }


def source_rank(effects, selected, groups):
    """Equations 7-8: rank within a task, then weight each active source equally."""
    if effects.shape != (len(selected), 120) or not np.isfinite(effects).all():
        raise ValueError("Expected 120 finite effects per decision")
    chosen = effects[np.arange(len(selected)), selected, None]
    ranks = ((effects < chosen).sum(1) + 0.5 * (effects == chosen).sum(1)) / 120
    return float(np.mean(np.bincount(groups, weights=ranks) / np.bincount(groups)))


def audit(path):
    with np.load(path, allow_pickle=False) as z:
        selected, groups = z["selected"], z["cluster"]
        tasks, correct = int(z["total"]), len(selected)
        n = len(np.unique(groups))
        if not 0 < n <= correct <= tasks or not np.array_equal(np.unique(groups), np.arange(n)):
            raise ValueError("Invalid source membership or task count")
        if selected.shape != (correct,) or np.any((selected < 0) | (selected >= 120)):
            raise ValueError("Selected index outside the mask universe")
        for key in ("cluster", "flip", "retained"):
            if z[key].shape != (correct,):
                raise ValueError(f"{key} does not align with originally correct tasks")
        deletion = source_rank(z["deletion"], selected, groups)
        insertion = source_rank(z["insertion"], selected, groups)
        return dict(tasks=tasks, correct=correct, sources=n, accuracy=correct / tasks,
                    deletion=deletion, insertion=insertion, flip=float(z["flip"].mean()),
                    retention=float(z["retained"].mean()),
                    joint_p=max(bentkus_pvalue(deletion, n), bentkus_pvalue(insertion, n)))


def family(keys):
    rows = {key: audit(RESULTS / f"{key}.npz") for key in keys}
    adjusted = holm_adjusted_pvalues({k: r["joint_p"] for k, r in rows.items()})
    for k, r in rows.items():
        r.update(holm_p=adjusted[k], certified=adjusted[k] <= 0.05)
    return rows


def reproduce():
    return {
        "centering": centering(),
        "primary": family(f"siglip2_{d}" for d in PRIMARY),
        "replication": {"siglip2_heldout": audit(RESULTS / "siglip2_heldout.npz")},
        "exploratory": {"siglip2_dunhuang": audit(RESULTS / "siglip2_dunhuang.npz")},
        "generative": family(f"{m}_{d}" for m in MODELS for d in PRIMARY),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print unrounded proportions")
    args = parser.parse_args()
    result = reproduce()
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    w = result["centering"]
    print(f"Winoground / SigLIP2: {w['raw']:.2%} -> {w['centered']:.2%} strict retrieval; "
          f"{w['unchanged_answers']}/{2*w['pairs']} answers unchanged.")
    for name in ("primary", "replication", "exploratory", "generative"):
        print(f"\n{name.upper()}            sources    acc    del    ins   flip    ret    joint p     Holm p")
        for k, r in result[name].items():
            stats = " ".join(f"{100*r[m]:6.2f}" for m in
                             ("accuracy", "deletion", "insertion", "flip", "retention"))
            p = f"{r['holm_p']:.5g}" if "holm_p" in r else "-"
            label = "certified" if r.get("certified") else ""
            print(f"{k:23} {r['sources']:5}  {stats} {r['joint_p']:10.5g} {p:>10} {label}")


if __name__ == "__main__":
    main()
