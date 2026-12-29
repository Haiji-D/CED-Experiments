"""Plot existing CED test predictions. No model loading, fitting, or network access."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

RUN = Path(__file__).resolve().parents[2] / "exp/layer1/layer1_16k"
OUT = RUN / "paper_figures"
TASKS = {"single": "Single key", "double": "Two keys", "hop1": "One hop", "hop2": "Two hops"}
H = np.arange(1, 41)
PROBE, CLOSED, FULL = "probe", "lens_labels", "lens_vocab"
BLUE, ORANGE, INK, MUTED = "#175A9D", "#BF4C16", "#14283B", "#465E71"
GRID, RULE = "#DEE6EC", "#9AACBB"
matplotlib.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.linewidth": 0.72,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": RULE,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "xtick.major.size": 0, "ytick.major.size": 0, "lines.solid_capstyle": "round",
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
})


def read():
    """All three estimators must refer to the very same held-out questions and answer tokens."""
    src = RUN / "analysis"
    cfg = json.loads((src / "summary.json").read_text())
    manifest, = [p for p in RUN.parent.glob("data-*/manifest.json")
                 if hashlib.sha256(p.read_bytes()).hexdigest() == cfg["dataset"]]
    meta = json.loads(manifest.read_text())
    raw = (manifest.parent / "examples.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == meta["files"]["examples.jsonl"]
    rows = [json.loads(s) for s in raw.splitlines()]
    assert len(rows) == cfg["samples"] == 4800 and cfg["length"] == 16384
    assert all(i == r["id"] for i, r in enumerate(rows))
    with (src / "layer_scores.csv").open() as f:
        original = {(r["method"], r["target"], int(r["layer"])): r for r in csv.DictReader(f)}
    with np.load(src / "lens.npz") as lens, np.load(src / "probes.npz") as p, \
            np.load(RUN / "offline/candidate_logits.npz") as z:
        logits, labels, tokens = z["scores"], z["labels"].tolist(), z["token_ids"]
        assert logits.shape == (4800, 40, 22) and np.isfinite(logits).all()
        assert len(set(labels)) == len(set(tokens)) == 22
        assert np.array_equal(lens["answer_id"], [r["answer_id"] for r in rows])
        assert np.array_equal(tokens[logits[:, -1].argmax(-1)], lens["top1"][:, -1])
        hits, nlabels, groups = {}, {}, {}
        for task in TASKS:
            ids = np.array([r["id"] for r in rows if r["task"] == task and r["split"] == "test"])
            assert len(ids) == 240 and np.array_equal(ids, p[task + "_ids"])
            classes = p[task + "_classes"].tolist()
            cols = [labels.index(s) for s in classes]
            nlabels[task] = len(cols)
            y = p[task + "_labels"]
            gold = lens["answer_id"][ids]
            assert np.array_equal(tokens[cols][y], gold)
            assert [classes[v] for v in y] == [rows[i]["answer"] for i in ids]
            scores = logits[ids][:, :, cols]
            assert ((scores == scores.max(-1, keepdims=True)).sum(-1) == 1).all()
            restricted = scores.argmax(-1)
            native = lens["top1"][ids]
            comparable = np.isin(native, tokens[cols])
            assert np.array_equal(tokens[cols][restricted][comparable], native[comparable])
            hits[task] = {PROBE: p[task + "_pred"] == y[:, None],
                          CLOSED: restricted == y[:, None], FULL: native == gold[:, None]}
            groups[task] = np.array([rows[i]["group"] for i in ids])
            for method, key in [(PROBE, "probe"), (FULL, "lens")]:
                expected = [float(original[key, task, h]["accuracy"]) for h in H]
                np.testing.assert_allclose(hits[task][method].mean(0), expected, atol=1e-12, rtol=0)
    assert np.array_equal(groups["hop1"], groups["hop2"])
    assert list(nlabels.values()) == [6, 6, 16, 16]
    assert [len(set(g)) for g in groups.values()] == [40, 60, 240, 240]
    # Reuse the original within-task group bootstrap. No independent-task CI for the macro mean.
    stats = {}
    for task, group in groups.items():
        names, idx = np.unique(group, return_inverse=True)
        n = len(names)
        draws = np.random.default_rng(cfg["seed"]).multinomial(n, np.full(n, 1/n), size=cfg["bootstraps"])
        weights = draws[:, idx] / (n * np.bincount(idx)[idx])
        stats[task] = {}
        for key, correct in hits[task].items():
            low, high = np.quantile(weights @ correct, [.025, .975], axis=0)
            stats[task][key] = (correct.mean(0), low, high)
            if key != CLOSED:
                for field, values in [("ci_low", low), ("ci_high", high)]:
                    ref = [float(original["probe" if key == PROBE else "lens", task, h][field]) for h in H]
                    np.testing.assert_allclose(values, ref, rtol=0, atol=1e-12)
    means = {key: np.mean([stats[k][key][0] for k in TASKS], axis=0) for key in (PROBE,CLOSED,FULL)}
    return hits, stats, means, nlabels


def write_data(hits, stats, means, nlabels):
    with (OUT / "by_task.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["task", "layer", "depth_pct", "readout", "n_choices", "correct", "n_test",
                         "accuracy_pct", "ci95_low_pct", "ci95_high_pct"])
        for task in TASKS:
            for h in H:
                for key in (PROBE, CLOSED, FULL):
                    correct = hits[task][key][:, h-1]
                    vals = [round(arr[h-1]*100, 6) for arr in stats[task][key]]
                    writer.writerow([task, h, h*2.5, key, 129280 if key == FULL else nlabels[task],
                                     int(correct.sum()), len(correct), *vals])
    with (OUT / "macro.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["layer", "probe_pct", "lens_labels_pct", "lens_vocab_pct"])
        for h in H:
            writer.writerow([h] + [round(means[k][h-1]*100, 6) for k in (PROBE,CLOSED,FULL)])


def axes(ax, depth=False, prob=False):
    ax.set_axisbelow(True)
    ax.set_xlim((0, 101.3) if depth else (.5, 40.5))
    ax.set_xticks([0, 25, 50, 75, 100] if depth else [1, 5, 10, 15, 20, 25, 30, 35, 40])
    ax.set_ylim((-.035, 1.04) if prob else (-3, 104))
    ax.set_yticks(np.arange(0, 1.01, .25) if prob else np.arange(0, 101, 20))
    ax.tick_params(pad=5)
    ax.grid(axis="y", color=GRID, lw=.65)
    # The last encoder measurement is H20. The first decoder measurement is H21.
    ax.axvline(51.25 if depth else 20.5, color=RULE, lw=.9, ls=(0, (3, 3)), zorder=1)


def header(fig, title, subtitle, source):
    fig.text(.072, .945, title, weight="bold", size=16, va="center")
    fig.text(.072, .885, subtitle, size=10, va="center", color=MUTED)
    fig.text(.976, .945, source, ha="right", va="center", size=9, color=MUTED)


def paper_overlay(stats, nlabels, mode):
    # Lee et al. (2026), Fig. 4: solid linear probe and dashed logit lens.
    closed = mode == CLOSED
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 7.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=.072, right=.976, bottom=.137, top=.795, wspace=.107, hspace=.35)
    detail = ("Logit Lens chooses among six colors or sixteen letters." if closed else
              "Logit Lens requires the exact token to rank first across the full vocabulary.")
    header(fig, "Answer accuracy by layer", detail + "   ·   240 test questions per task",
           "DeepSeek-V4.1-Flash-1017   /   16K")
    for j, (ax, (k, title)) in enumerate(zip(axs.flat, TASKS.items())):
        axes(ax)
        ax.set_title(f"({chr(97+j)})  {title}", loc="left", fontsize=11, pad=9, weight="bold")
        if j%2 == 0:
            ax.set_ylabel("Accuracy (%)",labelpad=5)
        if j>=2:
            ax.set_xlabel("Layer",labelpad=5)
        if closed:
            ax.axhline(100/nlabels[k], color="#778A96", ls=(0,(1.2,2.5)), lw=1.0)
        for metric, color, style in [(PROBE,BLUE,"-"),(mode,ORANGE,(0,(4,2)))]:
            avg, lo, hi = stats[k][metric]
            ax.fill_between(H, 100*lo, 100*hi, color=color, lw=0, alpha=.115)
            ax.plot(H, 100*avg, color=color, lw=1.85, linestyle=style)
    handles = [Line2D([],[],color=BLUE,lw=2,label="Linear probe"),
               Line2D([],[],color=ORANGE,lw=2,ls=(0,(4,2)),label="Logit Lens")]
    if closed:
        handles.append(Line2D([],[],color="#778A96",ls=":",lw=1.3,label="Chance"))
    fig.legend(handles=handles,loc="center right",bbox_to_anchor=(.984,.83),
               frameon=False,ncol=len(handles),handlelength=2.6,fontsize=9,columnspacing=1.6)
    fig.text(.072,.022,"The vertical line separates encoder and decoder.   Shading shows 95% group bootstrap intervals.",
             size=9,color=MUTED)
    fig.text(.976,.022,"Candidate labels" if closed else "Full vocabulary",size=9,color=INK,
             weight="bold",ha="right")
    return fig


def paper_grid(stats):
    # Blayney et al. (2026), Fig. 46: four tasks × two readouts, normalized depth.
    fig, axs = plt.subplots(2, 4, figsize=(13.0, 5.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=.076, right=.976, bottom=.17, top=.755, wspace=.13, hspace=.20)
    header(fig, "Answer accuracy across model depth",
           "Linear probe (top) and Logit Lens (bottom) over the same task labels.",
           "DeepSeek-V4.1-Flash-1017   /   16K")
    for col,(task,title) in enumerate(TASKS.items()):
        for row,(key, color) in enumerate([(PROBE,BLUE),(CLOSED,ORANGE)]):
            ax = axs[row,col]
            axes(ax, depth=True, prob=True)
            if not row:
                ax.set_title(title, weight="bold", fontsize=11, pad=10)
            if not col:
                ax.set_ylabel("Linear probe\naccuracy" if not row else "Logit Lens\naccuracy",
                              color=color,labelpad=9)
            avg, lo, hi = stats[task][key]
            ax.fill_between(H*2.5, lo, hi, color=color, lw=0, alpha=.12)
            ax.plot(H*2.5, avg, color=color, lw=1.7)
    fig.text(.525,.075,"Layer depth (%)",ha="center",size=10)
    fig.text(.072,.017,"Depth = layer / 40.   The vertical line separates encoder and decoder.   Shading shows 95% group bootstrap intervals.",
             size=9,color=MUTED)
    fig.text(.976,.017,"240 test questions per task",size=9,color=INK,weight="bold",ha="right")
    return fig


def paper_macro(means):
    # Nguyen (2026), Fig. 2(a,b): task macro averages with final model accuracy as reference.
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.9), sharey=True)
    fig.subplots_adjust(left=.072, right=.976, bottom=.20, top=.715, wspace=.11)
    header(fig, "Macro accuracy across four tasks",
           "Equal task weights   ·   960 held-out questions   ·   Six colors or sixteen letters",
           "DeepSeek-V4.1-Flash-1017   /   16K")
    ref = 100 * means[FULL][-1]
    for j,(key, color, title) in enumerate([(PROBE,BLUE,"(a)  Linear probe"), (CLOSED,ORANGE,"(b)  Logit Lens")]):
        ax = axs[j]
        axes(ax)
        ax.set_title(title, loc="left", weight="bold", pad=10, size=11)
        ax.axhline(ref,color=MUTED, lw=1.1, ls=(0,(5,3)), zorder=2)
        ax.plot(H, means[key]*100, lw=2, color=color)
        ax.set_xlabel("Layer",labelpad=5)
        if j==0:
            ax.set_ylabel("Macro accuracy (%)",labelpad=6)
        val = 100*means[key][19]
        ax.plot(20, val, marker='o', color=color, mec='white', ms=6, zorder=5)
        ax.annotate(f"H20   {val:.2f}%", xy=(20,val), xytext=(-9, 21 if j else 12),
                    textcoords="offset points",ha="right",fontsize=10,weight="bold",color=color,
                    bbox=dict(boxstyle="round,pad=.12", facecolor="white",edgecolor="none",alpha=.95))
    fig.text(.072,.027,f"The horizontal line marks final model accuracy ({ref:.2f}%).   The vertical line separates encoder and decoder.",
             size=9,color=MUTED)
    return fig


def main():
    hits, stats, means, nlabels = read()
    OUT.mkdir(exist_ok=True)
    write_data(hits, stats, means, nlabels)
    plots = [("01_paired",paper_overlay(stats,nlabels,CLOSED)),
             ("02_by_task",paper_grid(stats)), ("03_macro",paper_macro(means)),
             ("S1_full_vocab",paper_overlay(stats,nlabels,FULL))]
    with PdfPages(OUT / "readouts.pdf", metadata={"Title":"CED • Layer readouts on 16K prompts"}) as pages:
        for name, fig in plots:
            fig.canvas.draw()
            frame = fig.bbox
            for ax in fig.axes:
                r = ax.get_tightbbox(fig.canvas.get_renderer())
                assert r.x0 >= 0 and r.y0 >= 0 and r.x1 <= frame.x1 and r.y1 <= frame.y1
            pages.savefig(fig)
            fig.savefig(OUT / (name + ".pdf"))
            fig.savefig(OUT / (name + ".png"), dpi=240)
            plt.close(fig)
    print("Checked original scores and intervals. Wrote", OUT)
    for k,v in means.items():
        print(k, "H20 / H40 (%)", np.round(100*v[[19,39]],2))


if __name__ == "__main__":
    main()
