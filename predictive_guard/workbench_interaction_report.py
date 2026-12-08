"""Summarize frozen-family validation; preserve negative results and held-out test."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def summarize(root: Path):
    from .workbench_learning import write_json
    specification = json.loads((root / "dataset" / "split.json").read_text())
    collection = json.loads((root / "dataset" / "collection_complete.json").read_text())
    stats = {}
    for name, seeds in specification["families"].items():
        recordings = [r for r in collection["recordings"] if int(r["family_id"].rsplit("-", 1)[1]) in seeds]
        stats[name] = dict(families=len(seeds), episodes=len(recordings), windows=sum(r["windows"] for r in recordings),
                           observed_falling_windows=sum(r["moving_fan_observed_windows"] for r in recordings))
    runs = {}
    for name in ("previous_on_v4", "train_interaction_seed19"):
        path = root / name / "validation.json"
        if path.exists():
            result = json.loads(path.read_text())
            runs[name] = dict(checkpoint_sha256=result["checkpoint_sha256"], promotion=result["promotion"], metrics=result["metrics"])
    new = runs["train_interaction_seed19"]
    selection = json.loads((root / "train_interaction_seed19" / "selection.json").read_text())
    latency = {}
    for name in runs:
        path = root / name / "latency.json"
        if path.exists():
            latency[name] = json.loads(path.read_text())
    write_json(root / "summary.json", dict(protocol=specification["protocol"], data=stats, runs=runs,
               selection=selection, latency=latency,
               test_used_for_prediction_evaluation=False, moving_training_started=False,
               interpretation="simultaneous data and algorithm development; no isolated algorithm attribution; geometry only"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    for axis, (category, title) in zip(axes, (("robot_links", "Robot link origins"), ("moving_cube", "Moving pushed surface"),
                                           ("observed_fan", "Observed falling surface"))):
        for name, run in runs.items():
            values = run["metrics"][category]["model"]
            axis.plot(np.arange(1, 9)*.05, [v["p95_m"]*100 if v else np.nan for v in values], marker="o",
                      label="Previous on new validation" if name == "previous_on_v4" else "Temporal + interaction")
        gate = specification["promotion_gate"]
        threshold = gate[{"robot_links": "robot_link_p95_m", "moving_cube": "moving_cube_p95_m", "observed_fan": "observed_fan_p95_m"}[category]]
        axis.axhline(threshold*100, color="gray", linestyle="--", label="Development threshold")
        axis.set(title=title, xlabel="Prediction horizon (s)", ylabel="P95 position error (cm)")
        axis.grid(alpha=.25)
    axes[-1].legend(fontsize=7)
    fig.suptitle("Panda v4 held-out validation families; no safety guarantee")
    fig.tight_layout()
    fig.savefig(root / "validation_geometry.png", dpi=170)
    fig.savefig(root / "validation_geometry.svg")
    plt.close(fig)
    curve = json.loads((root / "train_interaction_seed19" / "learning_curve.json").read_text())
    fig, axis = plt.subplots(figsize=(7, 3.5))
    for name in ("train", "validation"):
        axis.plot([r["epoch"] for r in curve], [r[name] for r in curve], label=name)
    axis.axvline(selection["best_epoch"], color="gray", linestyle="--", label="Selected epoch")
    axis.set(xlabel="Epoch", ylabel="Stratified learning objective", title="Panda v4 learning; test not used")
    axis.legend(); axis.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(root / "learning_curve.png", dpi=170)
    plt.close(fig)
    print(json.dumps(dict(data=stats, promotion=new["promotion"], endpoints={k: v["model"][-1] for k, v in new["metrics"].items()})), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)
