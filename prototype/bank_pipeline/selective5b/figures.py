"""PR 47 Step 5B figures, rendered fit-free from the evaluation record and its archive (Commit 6 regenerates them
from the same two inputs). Every figure states its scope: "locked" points are fitting-local thresholds applied once
to outer rows; "exploratory" curves are pooled outer cuts chosen on the rows they describe (descriptive only)."""
from pathlib import Path

import numpy as np

from corrected_stage4.step4a import require
from . import selective as sel

INK, MUTED, GRID_INK, SHADE = "#191919", "#666666", "#e6e6e6", "#f3f3f3"
ARM = dict(glass="#257de0", opaque="#f47230")        # validated categorical slots 1 and 2 (light surface)
NAME = dict(glass="Corrected GLASS", opaque="Corrected OPAQUE")
REFERENCE = "#8c8c8c"
RAMP = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")   # sequential blue 100..700
LOCKED = "locked: fitting-local thresholds applied once to outer rows"
EXPLORATORY = "exploratory: pooled outer cuts chosen on the rows shown (descriptive only)"
DIAGNOSTIC = "shaded: requested coverage below 0.50 (diagnostic region)"
FILES = ("coverage_metrics.png", "risk_coverage.png", "precision_recall.png", "independent_glass.png",
         "independent_opaque.png", "stagewise.png", "historical_comparison.png")


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
                         "font.family": "DejaVu Sans", "svg.hashsalt": "pr47-step5b"})
    return plt


def _style(ax, xlabel=None, ylabel=None, title=None):
    ax.grid(True, color=GRID_INK, linewidth=.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=7)
    ax.set_xlabel(xlabel or "", color=INK)
    ax.set_ylabel(ylabel or "", color=INK)
    if title:
        ax.set_title(title, color=INK, loc="left")


def _save(fig, folder: Path, name: str, note: str):
    import textwrap
    w, h = fig.get_size_inches()
    lines = textwrap.wrap(note, max(60, int(w * 17)))
    bottom = (.13 * len(lines) + .08) / h
    fig.get_layout_engine().set(rect=(0, bottom, 1, 1 - bottom))
    fig.text(.01, .012, "\n".join(lines), color=MUTED, fontsize=6.5, ha="left", va="bottom")
    path = folder / name
    fig.savefig(path, dpi=150, metadata={"Software": None})
    import matplotlib.pyplot as plt
    plt.close(fig)
    return path


def _metrics(counts, positives, rows):
    """Pooled metrics of stacked count vectors (points, 6, fields): pooled is the last row."""
    c = np.asarray(counts)[:, -1, :4]
    return sel.curve_metrics(c, positives, rows)


def _nan(v):
    return np.nan if v is None else float(v)


def coverage_metrics(plt, body, arrays, folder):
    P, N = body["population"]["positives"], body["population"]["rows"]
    keys = (("precision", "Precision"), ("npv", "Negative predictive value"),
            ("effective_recall", "Effective recall (all eligible subscribers)"),
            ("selective_accuracy", "Selective accuracy (retained rows)"))
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.4), constrained_layout=True)
    for ax, (key, title) in zip(axes.flat, keys):
        ax.axvspan(0, .5, color=SHADE, zorder=0)
        for arm in ("glass", "opaque"):
            fam = f"{arm}.counts.F.shared.reliability"
            if fam not in arrays:
                continue
            m = _metrics(arrays[fam], P, N)
            ax.plot(m["coverage"], m[key], color=ARM[arm], linewidth=2, label=f"{NAME[arm]} (locked)")
            cc = sel.curve_metrics(arrays[f"{arm}.curve.reliability.counts"], P, N)
            ax.plot(cc["coverage"], cc[key], color=ARM[arm], linewidth=.8, alpha=.45,
                    label=f"{NAME[arm]} (exploratory)")
            dec = [i for i, n in enumerate(arrays[f"{arm}.names.F.shared.reliability"])
                   if n.split("@")[1] in {sel.label(g) for g in sel.DECILES}]
            ax.plot(m["coverage"][dec], m[key][dec], "o", color=ARM[arm], markersize=4,
                    markeredgecolor="white", markeredgewidth=.8)
        _style(ax, "Achieved outer coverage", None, title)
        ax.set_xlim(0, 1.02)
    axes[0, 0].legend(frameon=False, loc="lower left")
    fig.suptitle("Fixed native calls with abstention: shared threshold on the Step 4A reliability ordering",
                 color=INK, fontsize=10, x=.01, ha="left")
    return _save(fig, folder, FILES[0], f"{LOCKED}; markers at requested 0.10 ... 1.00. {EXPLORATORY}. {DIAGNOSTIC}.")


def risk_coverage(plt, body, arrays, folder):
    P, N = body["population"]["positives"], body["population"]["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6), constrained_layout=True, sharey=True)
    for ax, arm in zip(axes, ("glass", "opaque")):
        ax.axvspan(0, .5, color=SHADE, zorder=0)
        for o, style in (("reliability", "-"), ("margin", "--")):
            fam = f"{arm}.counts.F.shared.{o}"
            if fam in arrays:
                m = _metrics(arrays[fam], P, N)
                ax.plot(m["coverage"], m["selective_risk"], style, color=ARM[arm], linewidth=2,
                        label=f"{o} ordering (locked)")
        o = sel.curve_metrics(arrays[f"{arm}.curve.oracle.counts"], P, N)
        ax.plot(o["coverage"], o["selective_risk"], ":", color=REFERENCE, linewidth=1.5, label="oracle (FN, then FP)")
        nat = body["arms"][arm]["policies"]["native"]["pooled"]
        ax.axhline(nat["selective_risk"], color=REFERENCE, linestyle="--", linewidth=1,
                   label="random abstention (expected)")
        _style(ax, "Achieved outer coverage", "Selective risk (FP + 2 FN) / retained" if arm == "glass" else None,
               NAME[arm])
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.6 * nat["selective_risk"])
        ax.legend(frameon=False, loc="upper left")
    return _save(fig, folder, FILES[1], f"{LOCKED}. Oracle: outcome-informed reference. {DIAGNOSTIC}.")


def precision_recall(plt, body, arrays, folder):
    P, N = body["population"]["positives"], body["population"]["rows"]
    fig, ax = plt.subplots(figsize=(6.4, 4.8), constrained_layout=True)
    marks = (("native", "o", "native full coverage"), ("C.er.", "s", "classification re-cut (locked)"),
             ("J.native_recall@", "^", "joint, recall-floored (locked)"),
             ("F.shared.reliability@", ".", "fixed calls + abstention (locked)"))
    for arm in ("glass", "opaque"):
        c = sel.curve_metrics(arrays[f"{arm}.curve.score.counts"], P, N)
        ax.plot(c["effective_recall"], c["precision"], color=ARM[arm], linewidth=.9, alpha=.6,
                label=f"{NAME[arm]} re-cut curve (exploratory)")
        pol = body["arms"][arm]["policies"]
        for prefix, marker, label in marks:
            pts = [e["pooled"] for n, e in pol.items() if (n == prefix or n.startswith(prefix)) and e.get("pooled")
                   and e["pooled"].get("precision") is not None and e["requested"] in
                   {sel.label(g) for g in sel.DECILES}]
            if pts:
                ax.plot([p["effective_recall"] for p in pts], [p["precision"] for p in pts], marker, color=ARM[arm],
                        markersize=6 if marker != "." else 7, markeredgecolor="white", markeredgewidth=.6,
                        linestyle="none", label=f"{NAME[arm]}: {label}")
    _style(ax, "Effective recall (TP / all eligible subscribers)", "Precision (TP / issued positives)",
           "Precision against effective recall")
    ax.legend(frameon=False, fontsize=6, loc="upper right")
    return _save(fig, folder, FILES[2], f"Curves: {EXPLORATORY}. Markers: {LOCKED}.")


def independent(plt, body, arrays, folder, arm):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", RAMP)
    pol = body["arms"][arm]["policies"]
    labels = [sel.label(g) for g in sel.DECILES]
    keys = (("coverage", "Coverage"), ("precision", "Precision"), ("npv", "NPV"), ("effective_recall",
                                                                                  "Effective recall"))
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.5), constrained_layout=True)
    for ax, (key, title) in zip(axes, keys):
        grid = np.full((10, 10), np.nan)
        for i, gp in enumerate(labels):
            for j, gn in enumerate(labels):
                e = pol.get(f"F.grid.reliability@{gp}x{gn}", {})
                grid[i, j] = _nan((e.get("pooled") or {}).get(key))
        im = ax.imshow(grid, origin="lower", cmap=cmap, aspect="equal")
        for i in range(10):
            for j in range(10):
                if np.isfinite(grid[i, j]):
                    v = (grid[i, j] - np.nanmin(grid)) / max(np.nanmax(grid) - np.nanmin(grid), 1e-12)
                    ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=4.6,
                            color="white" if v > .55 else INK)
        ax.set_xticks(range(10), [f"{float(x):.1f}" for x in labels])
        ax.set_yticks(range(10), [f"{float(x):.1f}" for x in labels])
        ax.tick_params(colors=MUTED, labelsize=6)
        ax.set_xlabel("issued-negative coverage requested", color=INK, fontsize=7)
        ax.set_ylabel("issued-positive coverage requested" if key == "coverage" else "", color=INK, fontsize=7)
        ax.set_title(title, color=INK, loc="left")
        fig.colorbar(im, ax=ax, shrink=.75).ax.tick_params(labelsize=6, colors=MUTED)
    fig.suptitle(f"{NAME[arm]}: independent positive and negative abstention thresholds (reliability ordering)",
                 color=INK, fontsize=10, x=.01, ha="left")
    return _save(fig, folder, FILES[3] if arm == "glass" else FILES[4], f"{LOCKED}; within-class coverage requested "
                                                                       "on fitting rows; pooled outer values.")


def stagewise(plt, body, arrays, folder):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), constrained_layout=True)
    stages = ("stage1", "stage3", "stage4")
    x = np.arange(len(stages))
    for ax, key, title in ((axes[0], "effective_recall", "Effective recall by stage (native calls)"),
                           (axes[1], "precision", "Precision by stage (native calls)")):
        for i, arm in enumerate(("glass", "opaque")):
            st = body["arms"][arm]["stagewise"]["stages"]
            vals = [_nan(st[s][key]) for s in stages]
            ax.bar(x + (i - .5) * .36, vals, width=.34, color=ARM[arm], label=NAME[arm], edgecolor="white",
                   linewidth=1)
        ax.set_xticks(x, ["Stage 1 flag", "Stage 3 flag", "Stage 4 call"])
        _style(ax, None, None, title)
    axes[0].legend(frameon=False, loc="upper right")
    routes = ("pass1", "pass2", "uncertain")
    for i, arm in enumerate(("glass", "opaque")):
        r = body["arms"][arm]["stagewise"]["routes"]
        share = [_nan(r[k]["positive_share"]) for k in routes]
        axes[2].bar(np.arange(3) + (i - .5) * .36, share, width=.34, color=ARM[arm], edgecolor="white", linewidth=1)
    axes[2].set_xticks(range(3), ["Pass 1\n(negative route)", "Pass 2\n(positive route)", "uncertain"])
    _style(axes[2], None, "share of all eligible subscribers", "Where subscribers are routed by Stage 2")
    return _save(fig, folder, FILES[5], "Outer rows, native calls of each stage at its own registered cut; every row "
                                        "reaches Stages 3 and 4 (the router never removes a row).")


def _dot_plot(plt, body, names, title, filename, note):
    st = body["systems"]
    rows = [n for n in names if n in st and st[n].get("ranking")]
    fig, axes = plt.subplots(1, 2, figsize=(9, .32 * len(rows) + 1.4), constrained_layout=True, sharey=True)
    yy = np.arange(len(rows))[::-1]
    for y, n in zip(yy, rows):
        color = (ARM["glass"] if n.startswith("corrected.glass") else
                 ARM["opaque"] if n.startswith("corrected.opaque") else REFERENCE)
        filled = n.startswith("corrected.")
        ap = st[n]["ranking"]["pooled"]["ap"]
        ci = body.get("ap_intervals", {}).get(n)
        if ci:
            axes[0].plot(ci, [y, y], color=color, linewidth=1.5)
        axes[0].plot(ap, y, "o", color=color if filled else "white", markeredgecolor=color, markersize=6)
        fc = st[n].get("matched") or st[n].get("full_coverage")
        if fc:
            loss = fc["pooled"]["automatic_loss"]
            axes[1].plot(loss, y, "o", color=color if filled else "white", markeredgecolor=color, markersize=6)
    axes[0].set_yticks(yy, rows)
    _style(axes[0], "Average precision (95% interval where registered)", None, title)
    _style(axes[1], "Full-coverage loss (FP + 2 FN) / rows: matched calls where locked, else native", None,
           None)
    return _save(fig, folder_of(filename), Path(filename).name, note)


def folder_of(path):
    return Path(path).parent


def historical_comparison(plt, body, folder):
    names = ["corrected.glass", "corrected.glass.B", "corrected.glass.control", "corrected.glass.stage1",
             "corrected.glass.stage3_raw", "corrected.glass.stage3_calibrated", "corrected.glass.c_mean",
             "corrected.glass.c_logit", "pr45.glass", "pr45.crossover.glass_upstream_meta", "pr46.glass_B",
             "corrected.opaque", "corrected.opaque.B", "corrected.opaque.control", "corrected.opaque.stage1",
             "corrected.opaque.stage3_raw", "corrected.opaque.stage3_calibrated", "corrected.opaque.c_mean",
             "corrected.opaque.c_logit", "pr45.opaque", "pr45.crossover.opaque_upstream_formula"]
    return _dot_plot(plt, body, names, "Corrected cascades, upstream controls, simple combinations and PR 45/46 "
                     "references", str(folder / FILES[6]), "32,033 common outer rows; historical columns restricted "
                     "to them. Filled: corrected columns; hollow: historical. PR 39 test-split values are recorded "
                     "separately and never plotted against training-side columns.")


def render(body, arrays, folder: Path) -> dict:
    """Every registered figure into ``folder`` (created empty); returns {file: SHA-256}."""
    import hashlib
    plt = _plt()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    paths = [coverage_metrics(plt, body, arrays, folder), risk_coverage(plt, body, arrays, folder),
             precision_recall(plt, body, arrays, folder), independent(plt, body, arrays, folder, "glass"),
             independent(plt, body, arrays, folder, "opaque"), stagewise(plt, body, arrays, folder),
             historical_comparison(plt, body, folder)]
    out = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    require(sorted(out) == sorted(FILES), "figure set")
    return out
