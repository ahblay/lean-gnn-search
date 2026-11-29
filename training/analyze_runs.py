"""Compare training runs (hyperparameter sweep) from their metrics.csv files.

Usage (venv active; needs pandas + matplotlib, and torch to read settings from ckpt.pt):
  python training/analyze_runs.py <run dir or dir of runs> [...] --out outputs/analysis

Combining runs that live in different places (e.g. two people's projects), without moving the
metrics.csv files: each person runs the script on their own runs, which also writes a small
<out>/data/ folder (a few KB). Copy those folders to one place and build one report from them:
  python training/analyze_runs.py --from-data mine/data partner/data --out combined

Each argument is a run directory (contains metrics.csv) or a directory whose subdirectories
are runs. Settings (dim, rounds, head_hidden, ...) come from each run's ckpt.pt; runs without a
checkpoint can be described in a CSV passed with --params (columns: run, dim, rounds, head_hidden, ...).

Writes to --out:
  report.html     all figures and the summary table in one self-contained page
  summary.csv     one row per run (last complete epoch and the matched epoch)
  per_epoch.csv   one row per run and epoch
  data/           the compact tables the report is built from (input for --from-data)
  fig*.png        the figures

All recall numbers are on held-out queries. "late" = held-out queries scored with |K| >= --late-from
(default 400k), i.e. ranked against (nearly) the full library. Only complete epochs are used.
GPU-hours = sum of per-query seconds (excludes start-up and checkpointing), so it compares runs on
the same GPU type; it is not wall-clock time.
"""

from __future__ import annotations

import argparse
import base64
import io
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

PARAMS = ["dim", "rounds", "head_hidden", "head_layers", "lr", "relations", "edge_weight", "targets",
          "seed", "heldout_frac", "maxNodes"]
SWEPT = ["dim", "rounds", "head_hidden"]          # the axes the figures encode
CSV_COLS = ["epoch", "pos", "held_out", "loss", "ranks", "cos_ranks", "sec", "peak_mem_gb"]
KS_TABLE = (1, 10, 16, 32, 100)
KS_CURVE = (1, 2, 3, 5, 8, 10, 16, 24, 32, 48, 64, 100)
GPU_MEM_GB = 46.0


# ----------------------------------------------------------------------------- loading

def find_runs(paths: list[Path]) -> list[Path]:
    runs = []
    for p in paths:
        if (p / "metrics.csv").exists():
            runs.append(p)
        elif p.is_dir():
            runs += sorted(d for d in p.iterdir() if (d / "metrics.csv").exists())
        else:
            print(f"skipping {p}: no metrics.csv", file=sys.stderr)
    return runs


def read_settings(run: Path) -> dict:
    """The training arguments saved in the run's checkpoint (empty if none can be read)."""
    ckpts = [run / "ckpt.pt"] + sorted(run.glob("ckpt_epoch*.pt"), reverse=True)
    ckpt = next((c for c in ckpts if c.exists()), None)
    if ckpt is None:
        return {}
    try:
        import torch
        s = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
        args = dict(s.get("args", {}))
        args.setdefault("edge_weight", "mean")
        if isinstance(args.get("relations"), (list, tuple)):
            args["relations"] = ",".join(args["relations"]) or "none"
        return args
    except Exception as e:  # noqa: BLE001
        print(f"{run.name}: could not read {ckpt.name} ({e}); use --params", file=sys.stderr)
        return {}


def recall_at(ranks: pd.Series, ks) -> pd.DataFrame:
    """Per-row recall@k from the ';'-separated rank strings."""
    parsed = ranks.map(lambda s: np.array([int(x) for x in str(s).split(";") if x], dtype=np.int64))
    return pd.DataFrame({k: parsed.map(lambda r, k=k: float((r <= k).mean())) for k in ks}, index=ranks.index)


def load_run(run: Path, late_from: int):
    df = pd.read_csv(run / "metrics.csv", usecols=lambda c: c in CSV_COLS, on_bad_lines="skip",
                     dtype={"ranks": str, "cos_ranks": str}, low_memory=False)
    for c in ("epoch", "pos", "held_out", "loss", "sec", "peak_mem_gb"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["epoch", "pos", "held_out", "loss", "sec"]).astype({"epoch": int, "pos": int, "held_out": int})
    held = df[(df.held_out == 1) & df.ranks.notna() & df.cos_ranks.notna()].copy()
    ks = sorted(set(KS_TABLE) | set(KS_CURVE))
    m, c = recall_at(held.ranks, ks), recall_at(held.cos_ranks, ks)
    for k in ks:
        held[f"r{k}"], held[f"cos_r{k}"] = m[k], c[k]
    held["late"] = held.pos >= late_from

    # complete epochs: same number of held-out rows as epoch 0, and epoch 0 itself is complete
    # if the run moved on to epoch 1 or finished
    counts = held.groupby("epoch").size()
    n0 = counts.get(0, 0)
    done = (run / "DONE").exists()
    complete = [e for e, n in counts.items()
                if n0 and n >= 0.98 * n0 and (e > 0 or done or counts.index.max() > 0)]

    rows = []
    for e in sorted(df.epoch.unique()):
        d, h = df[df.epoch == e], held[held.epoch == e]
        hl = h[h.late]
        r = {"epoch": e + 1, "complete": e in complete, "n_held": len(h), "n_held_late": len(hl),
             "gpu_h": d.sec.sum() / 3600, "sec_per_q": d.sec.mean(),
             "sec_per_q_late": d[d.pos >= late_from].sec.mean(),
             "peak_mem_gb": d.peak_mem_gb.max(),
             "loss_train": d[d.held_out == 0].loss.mean(), "loss_held": h.loss.mean()}
        for k in KS_TABLE:
            r[f"r{k}"], r[f"cos_r{k}"] = h[f"r{k}"].mean(), h[f"cos_r{k}"].mean()
            r[f"r{k}_late"], r[f"cos_r{k}_late"] = hl[f"r{k}"].mean(), hl[f"cos_r{k}"].mean()
        for k in KS_CURVE:
            r[f"curve{k}"], r[f"cos_curve{k}"] = hl[f"r{k}"].mean(), hl[f"cos_r{k}"].mean()
        rows.append(r)
    per_epoch = pd.DataFrame(rows)

    # cost vs |K| (first epoch) and recall vs |K| (every epoch), in 25k / 100k bins
    first = df[df.epoch == df.epoch.min()]
    scaling = (first.groupby(first.pos // 25_000 * 25_000).agg(sec=("sec", "mean"), mem=("peak_mem_gb", "max"))
               .rename_axis("pos").reset_index())
    held["bucket"] = held.pos // 100_000 * 100_000
    by_k = (held.groupby(["epoch", "bucket"]).agg(r16=("r16", "mean"), cos_r16=("cos_r16", "mean"), n=("r16", "size"))
            .reset_index())
    by_k["epoch"] += 1
    return per_epoch, scaling, by_k


# ----------------------------------------------------------------------------- styling

class Style:
    """color = dim, marker = rounds, line style = head_hidden."""

    MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
    LINES = ["-", "--", ":", "-."]

    def __init__(self, runs: pd.DataFrame):
        self.dims = sorted(runs.dim.dropna().unique())
        self.rounds = sorted(runs.rounds.dropna().unique())
        self.heads = sorted(runs.head_hidden.dropna().unique())
        cmap = plt.get_cmap("viridis")
        n = max(len(self.dims) - 1, 1)
        self.color = {d: cmap(0.1 + 0.8 * i / n) for i, d in enumerate(self.dims)}

    def __call__(self, run) -> dict:
        return {"color": self.color.get(run.dim, "grey"),
                "marker": self.MARKERS[self.rounds.index(run.rounds) % 8] if run.rounds in self.rounds else "o",
                "linestyle": self.LINES[self.heads.index(run.head_hidden) % 4] if run.head_hidden in self.heads else "-"}

    def legend(self, ax, loc="lower right"):
        h = [Line2D([], [], color=self.color[d], lw=3, label=f"dim {fmt(d)}") for d in self.dims]
        h += [Line2D([], [], color="k", ls="", marker=self.MARKERS[i % 8], label=f"rounds {fmt(r)}")
              for i, r in enumerate(self.rounds)]
        h += [Line2D([], [], color="k", ls=self.LINES[i % 4], label=f"head {fmt(x)}")
              for i, x in enumerate(self.heads)]
        h += [Line2D([], [], color="red", ls="--", label="cosine")]
        ax.legend(handles=h, fontsize=7, loc=loc, ncol=2, framealpha=0.85)


def fmt(x):
    return str(int(x)) if isinstance(x, (int, float, np.integer, np.floating)) and float(x).is_integer() else str(x)


def save(fig, out: Path, name: str, figs: list):
    fig.tight_layout()
    fig.savefig(out / name, dpi=130)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    figs.append((name, base64.b64encode(buf.getvalue()).decode()))
    plt.close(fig)


def pareto(xs, ys):
    """Points not beaten by another that is both cheaper and better."""
    pts = sorted(zip(xs, ys))
    front, best = [], -math.inf
    for x, y in pts:
        if y > best:
            front.append((x, y))
            best = y
    return front


# ----------------------------------------------------------------------------- figures

def figures(runs, epochs, scaling, by_k, match_epoch, out, figs):
    st = Style(runs)
    cos_late = epochs[epochs.complete].cos_r16_late.median()
    cos_all = epochs[epochs.complete].cos_r16.median()
    label = lambda ax, x, y, run: ax.annotate(run, (x, y), fontsize=6, xytext=(3, 2), textcoords="offset points")  # noqa: E731

    # 1. recall vs cumulative compute: one line per run, one point per epoch
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, col, cos, title in ((axes[0], "r16_late", cos_late, "full library (|K| ≥ late-from)"),
                                (axes[1], "r16", cos_all, "all held-out queries")):
        xs, ys = [], []
        for run in runs.itertuples():
            e = epochs[(epochs.run == run.run) & epochs.complete].sort_values("epoch")
            if e.empty:
                continue
            x = e.gpu_h.cumsum()
            ax.plot(x, e[col], **st(run), ms=6)
            label(ax, x.iloc[-1], e[col].iloc[-1], run.run)
            xs += list(x); ys += list(e[col])
        if xs:
            f = pareto(xs, ys)
            ax.step([p[0] for p in f], [p[1] for p in f], where="post", color="0.6", lw=6, alpha=0.3, zorder=0)
        ax.axhline(cos, color="red", ls="--", lw=1)
        ax.set(xlabel="cumulative GPU-hours (points = epochs)", ylabel="held-out recall@16", title=title)
        ax.grid(alpha=0.3)
    st.legend(axes[0])
    fig.suptitle("Recall per GPU-hour. Grey band = best recall reachable for a given budget (Pareto front).")
    save(fig, out, "fig1_recall_vs_compute.png", figs)

    # 2. learning across epochs
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for run in runs.itertuples():
        e = epochs[(epochs.run == run.run) & epochs.complete].sort_values("epoch")
        if e.empty:
            continue
        axes[0].plot(e.epoch, e.r16_late, **st(run), ms=5)
        axes[1].plot(e.epoch, e.r16, **st(run), ms=5)
        if len(e) > 1:
            axes[2].plot(e.epoch.iloc[1:], e.r16_late.diff().iloc[1:], **st(run), ms=5)
        label(axes[0], e.epoch.iloc[-1], e.r16_late.iloc[-1], run.run)
    axes[0].axhline(cos_late, color="red", ls="--", lw=1)
    axes[1].axhline(cos_all, color="red", ls="--", lw=1)
    axes[2].axhline(0, color="k", lw=0.8)
    for ax, t in zip(axes, ("recall@16, full library", "recall@16, all held-out", "gain over previous epoch (full library)")):
        ax.set(xlabel="epoch", title=t); ax.grid(alpha=0.3)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    st.legend(axes[0])
    save(fig, out, "fig2_epochs.png", figs)

    # 3. marginal effect of each swept setting at the matched epoch: recall, cost, memory
    at = epochs[(epochs.epoch == match_epoch) & epochs.complete].merge(runs, on="run")
    fig, axes = plt.subplots(3, len(SWEPT), figsize=(5 * len(SWEPT), 11), squeeze=False)
    rows = (("r16_late", f"recall@16 full library, epoch {match_epoch}"), ("gpu_h", "GPU-hours per epoch"),
            ("peak_mem_gb", "peak GPU memory (GB)"))
    for j, p in enumerate(SWEPT):
        for i, (col, ylab) in enumerate(rows):
            ax = axes[i][j]
            for run in at.itertuples():
                s = st(run)
                ax.scatter(getattr(run, p), getattr(run, col), color=s["color"], marker=s["marker"], s=50,
                           edgecolor="k", lw=0.4)
                if i == 0:
                    label(ax, getattr(run, p), getattr(run, col), run.run)
            # connect runs that differ only in this setting
            others = [q for q in SWEPT if q != p]
            for _, g in at.groupby(others):
                if len(g) > 1:
                    g = g.sort_values(p)
                    ax.plot(g[p], g[col], color="0.5", lw=0.8, zorder=0)
            if col == "r16_late" and len(at):
                ax.axhline(cos_late, color="red", ls="--", lw=1)
            if col == "peak_mem_gb":
                ax.axhline(GPU_MEM_GB, color="k", ls=":", lw=1)
            if p in ("dim", "head_hidden") and at[p].nunique() > 1 and (at[p] > 0).all():
                ax.set_xscale("log", base=2)
                ax.set_xticks(sorted(at[p].unique()), [fmt(v) for v in sorted(at[p].unique())])
            elif p == "rounds":
                ax.set_xticks(sorted(at[p].unique()))
            ax.set(xlabel=p, ylabel=ylab); ax.grid(alpha=0.3)
    st.legend(axes[0][0])
    fig.suptitle(f"Effect of each setting at epoch {match_epoch} (grey lines join runs that differ only in that setting)")
    save(fig, out, "fig3_effects.png", figs)

    # 4. cost scaling with |K| (first epoch)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for run in runs.itertuples():
        s = scaling[scaling.run == run.run].sort_values("pos")
        if s.empty:
            continue
        axes[0].plot(s.pos / 1000, s.sec, **st(run), ms=3)
        axes[1].plot(s.pos / 1000, s.mem, **st(run), ms=3)
    axes[1].axhline(GPU_MEM_GB, color="k", ls=":", lw=1)
    axes[0].set(xlabel="|K| (thousands)", ylabel="seconds per query", title="time per query vs pool size")
    axes[1].set(xlabel="|K| (thousands)", ylabel="peak GB per query", title="memory vs pool size (dotted = L40S)")
    for ax in axes:
        ax.grid(alpha=0.3)
    st.legend(axes[0], loc="upper left")
    save(fig, out, "fig4_cost_scaling.png", figs)

    # 5. generalisation: held-out loss and train - held-out gap
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for run in runs.itertuples():
        e = epochs[(epochs.run == run.run) & epochs.complete].sort_values("epoch")
        if e.empty:
            continue
        axes[0].plot(e.epoch, e.loss_held, **st(run), ms=5)
        axes[1].plot(e.epoch, e.loss_train - e.loss_held, **st(run), ms=5)
    axes[1].axhline(0, color="k", lw=0.8)
    axes[0].set(xlabel="epoch", ylabel="loss", title="held-out loss")
    axes[1].set(xlabel="epoch", ylabel="train − held-out loss",
                title="memorisation check (clearly below 0 = fitting training queries)")
    for ax in axes:
        ax.grid(alpha=0.3); ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    st.legend(axes[0], loc="upper right")
    save(fig, out, "fig5_generalisation.png", figs)

    # 6 + 7. best runs: recall@k curve and recall vs |K| (last complete epoch)
    last = epochs[epochs.complete].sort_values("epoch").groupby("run").tail(1)
    top = last.sort_values("r16_late", ascending=False).head(6)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for r in top.itertuples():
        run = runs.set_index("run").loc[r.run]
        s = st(run)
        axes[0].plot(KS_CURVE, [getattr(r, f"curve{k}") for k in KS_CURVE], color=s["color"], ls=s["linestyle"],
                     marker=s["marker"], ms=4, label=f"{r.run} (ep {r.epoch})")
        b = by_k[(by_k.run == r.run) & (by_k.epoch == r.epoch)].sort_values("bucket")
        axes[1].plot((b.bucket + 50_000) / 1000, b.r16, color=s["color"], ls=s["linestyle"], marker=s["marker"],
                     ms=4, label=r.run)
    if len(top):
        r0 = top.iloc[0]
        axes[0].plot(KS_CURVE, [r0[f"cos_curve{k}"] for k in KS_CURVE], color="red", ls="--", label="cosine")
        b0 = by_k[(by_k.run == r0.run) & (by_k.epoch == r0.epoch)].sort_values("bucket")
        axes[1].plot((b0.bucket + 50_000) / 1000, b0.cos_r16, color="red", ls="--", label="cosine")
    axes[0].set(xscale="log", xlabel="k", ylabel="recall@k", title="recall@k, full library (top runs)")
    axes[1].set(xlabel="|K| bucket centre (thousands)", ylabel="recall@16", title="recall@16 vs pool size (top runs)")
    for ax in axes:
        ax.grid(alpha=0.3); ax.legend(fontsize=7)
    save(fig, out, "fig6_top_runs.png", figs)


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", type=Path, help="run directories, or directories of runs")
    ap.add_argument("--from-data", nargs="+", type=Path, default=[],
                    help="data/ folders written by earlier runs of this script; combined with any paths")
    ap.add_argument("--out", type=Path, default=Path("outputs/analysis"))
    ap.add_argument("--params", type=Path, help="CSV with settings for runs whose ckpt.pt can't be read")
    ap.add_argument("--late-from", type=int, default=400_000, help="|K| from which a query counts as full-library")
    ap.add_argument("--epoch", type=int, help="epoch for the matched comparison (default: largest all runs reached)")
    ap.add_argument("--include-subsets", action="store_true", help="also plot --maxNodes runs")
    args = ap.parse_args()
    if not args.paths and not args.from_data:
        ap.error("give run directories and/or --from-data folders")
    args.out.mkdir(parents=True, exist_ok=True)

    overrides = pd.read_csv(args.params).set_index("run") if args.params else None
    run_rows, epoch_tabs, scale_tabs, byk_tabs = [], [], [], []
    names = set()

    def unique(name, where):
        return name if name not in names else f"{where}/{name}"

    for run in find_runs(args.paths):
        name = unique(run.name, run.parent.name)
        names.add(name)
        print(f"reading {name} ...", file=sys.stderr)
        s = read_settings(run)
        if overrides is not None and name in overrides.index:
            s.update({k: v for k, v in overrides.loc[name].items() if pd.notna(v)})
        pe, sc, bk = load_run(run, args.late_from)
        for t in (pe, sc, bk):
            t.insert(0, "run", name)
        epoch_tabs.append(pe); scale_tabs.append(sc); byk_tabs.append(bk)
        run_rows.append({"run": name, "path": str(run), "late_from": args.late_from, **{p: s.get(p) for p in PARAMS}})

    for d in args.from_data:
        r = pd.read_csv(d / "runs.csv")
        if (r.late_from != args.late_from).any():
            sys.exit(f"{d} was made with a different --late-from; rerun it with --late-from {args.late_from}")
        tabs = {t: pd.read_csv(d / f"{t}.csv") for t in ("epochs", "scaling", "by_k")}
        rename = {}
        for n in r.run:
            rename[n] = unique(n, d.resolve().parent.name)
            names.add(rename[n])
        for t in [r, *tabs.values()]:
            t["run"] = t.run.map(rename)
        print(f"loaded {len(r)} runs from {d}", file=sys.stderr)
        run_rows += r.to_dict("records")
        epoch_tabs.append(tabs["epochs"]); scale_tabs.append(tabs["scaling"]); byk_tabs.append(tabs["by_k"])
    if not run_rows:
        sys.exit("no runs found")

    runs = pd.DataFrame(run_rows)
    epochs = pd.concat(epoch_tabs, ignore_index=True)
    scaling = pd.concat(scale_tabs, ignore_index=True)
    by_k = pd.concat(byk_tabs, ignore_index=True)
    data = args.out / "data"
    data.mkdir(exist_ok=True)
    runs.to_csv(data / "runs.csv", index=False)
    epochs.to_csv(data / "epochs.csv", index=False)
    scaling.to_csv(data / "scaling.csv", index=False)
    by_k.to_csv(data / "by_k.csv", index=False)

    for p in ("dim", "rounds", "head_hidden", "head_layers", "maxNodes"):
        runs[p] = pd.to_numeric(runs[p], errors="coerce")
    epochs["complete"] = epochs.complete.astype(bool)

    missing = runs[runs[SWEPT].isna().any(axis=1)].run.tolist()
    if missing:
        print(f"WARNING: settings unknown for {missing}; add them with --params", file=sys.stderr)
    subset = runs.maxNodes.fillna(0) > 0
    if subset.any() and not args.include_subsets:
        print(f"leaving out --maxNodes runs: {runs[subset].run.tolist()}", file=sys.stderr)
        runs = runs[~subset]
    epochs = epochs[epochs.run.isin(runs.run)]
    seeds = runs[["seed", "heldout_frac"]].drop_duplicates()
    if len(seeds) > 1:
        print("WARNING: runs use different seed/heldout_frac, so their held-out sets differ", file=sys.stderr)

    done = epochs[epochs.complete]
    last_epoch = done.groupby("run").epoch.max()
    match_epoch = args.epoch or int(last_epoch.min())

    # summary: one row per run
    summ = []
    for run in runs.itertuples():
        e = done[done.run == run.run].sort_values("epoch")
        if e.empty:
            summ.append({"run": run.run, "epochs_done": 0})
            continue
        L = e.iloc[-1]
        M = e[e.epoch == match_epoch]
        row = {"run": run.run, **{p: getattr(run, p) for p in PARAMS if p != "maxNodes"},
               "epochs_done": int(L.epoch),
               f"r16_late@ep{match_epoch}": M.r16_late.iloc[0] if len(M) else np.nan,
               "r16_late@last": L.r16_late, "r16@last": L.r16,
               **{f"r{k}_late@last": L[f"r{k}_late"] for k in KS_TABLE if k != 16},
               "cos_r16_late": L.cos_r16_late,
               "gain_last_epoch": e.r16_late.diff().iloc[-1] if len(e) > 1 else np.nan,
               "train_minus_held_loss": L.loss_train - L.loss_held,
               "gpu_h_per_epoch": e.gpu_h.mean(), "gpu_h_total": e.gpu_h.sum(),
               "sec_per_q_late": L.sec_per_q_late, "peak_mem_gb": e.peak_mem_gb.max()}
        summ.append(row)
    summary = pd.DataFrame(summ).sort_values("r16_late@last", ascending=False)
    summary.to_csv(args.out / "summary.csv", index=False, float_format="%.4f")
    epochs.drop(columns=[c for c in epochs if "curve" in c]).to_csv(args.out / "per_epoch.csv", index=False, float_format="%.4f")

    figs: list = []
    figures(runs, epochs, scaling, by_k, match_epoch, args.out, figs)

    notes = {
        "fig1_recall_vs_compute.png": "Main decision plot. Each line is a run, each point an epoch. Higher and further "
            "left is better. Runs on the grey Pareto band give the best recall for their compute budget; "
            "compare a large model at few epochs against a small model at many epochs at the same x.",
        "fig2_epochs.png": "Learning across epochs. The right panel is the per-epoch gain at full-library scale: "
            "once it falls near 0 (e.g. below 0.01) further epochs are not worth it.",
        "fig3_effects.png": f"One column per setting, at epoch {match_epoch} (reached by every run). Rows: recall, "
            "cost per epoch, peak memory. Grey lines join runs differing only in that setting, so their slope "
            "is that setting's effect.",
        "fig4_cost_scaling.png": "Time and memory per query grow with the pool size |K| (first epoch). "
            "Use this to check a configuration fits on the GPU at full scale.",
        "fig5_generalisation.png": "Held-out loss should fall with epochs. Right: if train loss falls clearly "
            "below held-out loss, the run is memorising its training queries.",
        "fig6_top_runs.png": "The six best runs (by full-library recall@16 at their last epoch) against cosine: "
            "recall@k for all k, and recall@16 across pool sizes.",
    }
    table = summary.to_html(index=False, float_format=lambda x: f"{x:.3f}", na_rep="–", border=0)
    body = "".join(f'<h2>{n}</h2><p>{notes.get(n, "")}</p><img src="data:image/png;base64,{b}">' for n, b in figs)
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Run comparison</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;max-width:1400px;color:#222;background:#fff}}
img{{max-width:100%;border:1px solid #ddd}} table{{border-collapse:collapse;font-size:12px}}
th,td{{padding:3px 8px;border-bottom:1px solid #ddd;text-align:right}} th{{background:#f3f3f3;position:sticky;top:0}}
p{{max-width:900px}}</style></head><body>
<h1>Run comparison</h1>
<p>Held-out queries only. "late" = scored with |K| ≥ {args.late_from:,} (full library). Matched epoch = {match_epoch}.
GPU-hours = summed per-query time. Sorted by full-library recall@16 at each run's last complete epoch.</p>
<div style="overflow-x:auto">{table}</div>{body}</body></html>"""
    (args.out / "report.html").write_text(html)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nwrote {args.out}/report.html, summary.csv, per_epoch.csv and {len(figs)} figures")


if __name__ == "__main__":
    main()
