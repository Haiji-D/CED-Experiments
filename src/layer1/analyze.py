"""Fit held-out probes, score the native readout and bootstrap matched examples."""
import csv
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from dataset import COLORS, LETTERS, SPLITS, TASKS, sha256
from records import batches, extraction_config, load_batch, read_rows, write_json
from compatibility import compatible_extraction

ENCODER_END = 20
PROBES = {
    "single": ("single", "answer", COLORS),
    "double": ("double", "answer", COLORS),
    "position": ("double", "position", (0, 1)),
    "hop1": ("hop1", "answer", LETTERS),
    "middle": ("hop2", "middle", LETTERS),
    "hop2": ("hop2", "answer", LETTERS),
}


def read_features(rows, cfg):
    shape = len(rows), cfg["layers"]
    features = np.empty((*shape, cfg["dim"]), dtype=np.float32)
    scores = {key: np.empty(shape, dtype=dtype) for key, dtype in
              (("top1", np.int32), ("rank", np.int32), ("prob", np.float32))}
    for file, ids in batches(rows, cfg):
        if not file.exists():
            raise RuntimeError(f"Incomplete extraction at {file}. Resume using run.sh.")
        batch = load_batch(file, ids, cfg)
        features[ids] = batch["hidden"]
        for name, array in scores.items():
            array[ids] = batch[name]
    return features, scores


def fit_layer(features, layer, indices, labels, grid, max_iter):
    train, val, test = indices
    scale = StandardScaler()
    x = scale.fit_transform(features[train, layer].astype(np.float64))
    validation = scale.transform(features[val, layer].astype(np.float64))
    best_score = -1
    for c in grid:
        classifier = LogisticRegression(C=c, solver="lbfgs", max_iter=max_iter)
        classifier.fit(x, labels[train])
        if classifier.n_iter_.max() >= max_iter:
            raise RuntimeError(f"Probe did not converge at layer {layer + 1}. Increase MAX_ITER.")
        score = classifier.score(validation, labels[val])
        # The grid is ascending: a tie favors stronger regularization.
        if score > best_score:
            best, best_score = classifier, score
    x_test = scale.transform(features[test, layer].astype(np.float64))
    return best.predict(x_test), best.C, best_score


def group_weights(rows, ids, count, seed):
    # Re-use exactly the same draws across all layers and paired one/two-hop tasks.
    groups, index = np.unique([rows[i]["group"] for i in ids], return_inverse=True)
    n = len(groups)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n, np.full(n, 1 / n), size=count)
    return draws[:, index] / (n * np.bincount(index)[index])


def interval(samples):
    return np.quantile(samples, [0.025, 0.975], axis=0)


def report_curves(out, curves, weights, tolerance):
    summary = {}
    fields = ["method", "target", "layer", "accuracy", "ci_low", "ci_high",
              "C", "val_accuracy", "mean_probability", "median_rank"]
    with (out / "layer_scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for name, data in curves.items():
            method, target = name.split("/")
            correct = data.pop("correct")
            scores = correct.mean(axis=0)
            boot = weights[data.pop("task")] @ correct
            low, high = interval(boot)
            for i, score in enumerate(scores):
                writer.writerow(dict(method=method, target=target, layer=i+1, accuracy=score,
                                     ci_low=low[i], ci_high=high[i],
                                     **{k: values[i] for k, values in data.items()}))
            boundary = ENCODER_END - 1
            difference = boot[:, -1] - boot[:, boundary]
            result = dict(H20=scores[boundary], H40=scores[-1],
                          gain_pp=100 * (scores[-1] - scores[boundary]),
                          gain_ci95_pp=(100 * interval(difference)).tolist())
            if method == "lens":
                # Compare integer hit counts so an exact 2 pp difference qualifies.
                hits = correct.sum(axis=0)
                below = np.flatnonzero(100 * (hits[-1] - hits) > tolerance * len(correct))
                result["stable_from_layer"] = int(below[-1] + 2) if len(below) else 1
            summary[name] = result
            data.update(scores=scores, low=low, high=high)
            print(f"{name:16s} H20={scores[boundary]:.3f} H40={scores[-1]:.3f} "
                  f"gain={result['gain_pp']:+.2f} pp")
    return summary


def plot_curves(out, curves, length):
    panels = [
        ("Color retrieval", [("single", "Single key"), ("double", "Two keys")]),
        ("Record location", [("position", "Earlier / later")]),
        ("Following links", [("hop1", "1-step"), ("middle", "2-step: intermediate"),
                             ("hop2", "2-step: final")]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True, layout="constrained")
    colors = ["#12699b", "#bd4f16", "#137e59"]
    for row, method in enumerate(("probe", "lens")):
        for col, (title, series) in enumerate(panels):
            ax = axes[row, col]
            if method == "lens" and col == 1:
                # The model answers with a color, never with a position.
                title = "Two-key answers"
                series = [("double", "Two keys")]
            elif method == "lens" and col == 0:
                title = "Single-key answers"
                series = [("single", "Single key")]
            ax.set_title(title, loc="left", fontweight="bold")
            ax.axvspan(0.5, ENCODER_END + 0.5, color="#eff4fa")
            ax.axvline(ENCODER_END + 0.5, color="#758291", ls="--", lw=1)
            ax.grid(axis="y", alpha=0.25)
            for j, (target, label) in enumerate(series):
                if method == "lens" and target == "middle":
                    continue
                data = curves[f"{method}/{target}"]
                x = np.arange(1, len(data["scores"]) + 1)
                color = colors[1] if target == "double" else colors[j]
                ax.plot(x, data["scores"] * 100, label=label, color=color, lw=2)
                ax.fill_between(x, data["low"] * 100, data["high"] * 100, color=color, alpha=.14)
            if method == "probe":
                ax.axhline(100 / len(PROBES[series[0][0]][2]), ls=":", lw=1, color="#626871")
            ax.set(xlim=(.5, 40.5), ylim=(-2, 102), xticks=[1, 5, 10, 15, 20, 25, 30, 35, 40])
            ax.legend(frameon=False, fontsize=9, loc="best")
    axes[0, 0].set_ylabel("Linear probe accuracy (%)")
    axes[1, 0].set_ylabel("Logit Lens top-1 accuracy (%)")
    fig.suptitle(f"Layer readout  |  {length:,} input tokens  |  Encoder 1–20  ·  Decoder 21–40",
                 fontsize=16, fontweight="bold")
    fig.supxlabel("Layer   ·   bands: 95% group bootstrap intervals   ·   dotted: uniform guessing",
                  fontsize=11)
    fig.savefig(out / "curves.png", dpi=180)
    plt.close(fig)


def analyze(out, rows, cfg):
    features, scores = read_features(rows, cfg)
    grid = sorted(set(map(float, os.environ["C_GRID"].split())))
    max_iter = int(os.environ["MAX_ITER"])
    count = int(os.environ["BOOTSTRAPS"])
    seed = int(os.environ["SEED"])
    tolerance = float(os.environ["TOLERANCE_PP"])
    if not grid or min(grid) <= 0 or count <= 0 or tolerance < 0:
        raise ValueError("Invalid analysis settings")
    splits = {}
    curves, weights, predictions = {}, {}, {}
    gold = np.array([r["answer_id"] for r in rows])
    for task in TASKS:
        splits[task] = [np.array([r["id"] for r in rows
                                  if r["task"] == task and r["split"] == split]) for split in SPLITS]
        test = splits[task][-1]
        weights[task] = group_weights(rows, test, count, seed)
        curves[f"lens/{task}"] = dict(task=task, correct=scores["top1"][test] == gold[test, None],
                                     mean_probability=scores["prob"][test].mean(axis=0),
                                     median_rank=np.median(scores["rank"][test], axis=0))
    np.savez(out / "lens.npz", **scores, answer_id=gold)
    with ThreadPoolExecutor(max_workers=int(os.environ["PROBE_JOBS"])) as pool:
        for name, (task, label, classes) in PROBES.items():
            indices = splits[task]
            labels = np.full(len(rows), -1, dtype=np.int32)
            for idx in np.concatenate(indices):
                labels[idx] = classes.index(rows[idx][label])
            if any(len(np.unique(labels[ids])) != len(classes) for ids in indices):
                raise ValueError(f"Incomplete classes for {name}")
            print("Fitting", name, "on", [len(ids) for ids in indices], "train/val/test")
            jobs = [pool.submit(fit_layer, features, i, indices, labels, grid, max_iter)
                    for i in range(cfg["layers"])]
            pred, c, val = zip(*(job.result() for job in jobs))
            pred = np.stack(pred, axis=1)
            test = indices[-1]
            predictions[name + "_ids"] = test
            predictions[name + "_pred"] = pred
            predictions[name + "_labels"] = labels[test]
            predictions[name + "_classes"] = np.array(list(classes))
            curves[f"probe/{name}"] = dict(task=task, correct=pred == labels[test, None],
                                          C=c, val_accuracy=val)
    np.savez(out / "probes.npz", **predictions)
    summary = report_curves(out, curves, weights, tolerance)
    plot_curves(out, curves, cfg["length"])
    write_json(out / "summary.json", dict(length=cfg["length"], samples=len(rows), seed=seed,
               dataset=cfg["dataset"], C=grid, max_iter=max_iter, bootstraps=count,
               tolerance_pp=tolerance, analysis_code=sha256(Path(__file__)), results=summary))


if __name__ == "__main__":
    folder = Path(os.environ["RESULT_DIR"])
    config = extraction_config()
    if not compatible_extraction(json.loads((folder / "extraction.json").read_text()), config):
        raise RuntimeError("Wrong dataset or extraction configuration for this run")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)
        analyze(stage, read_rows(), config)
        destination = folder / "analysis"
        destination.mkdir(exist_ok=True)
        for file in sorted(stage.iterdir()):
            file.replace(destination / file.name)
