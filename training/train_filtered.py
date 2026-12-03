"""Train LeanGNN in dependency order, on the graph without tactic declarations.

A copy of train.py (left untouched, so runs in progress are unaffected) with one change: every
tactic declaration (see tactic_mask: the internals of `ring`, `norm_num`, ...) is removed from
the graph, with all its edges, before anything else is built. They are then never scored, never
labels, and absent from message passing, as if they did not exist. Checkpoints record this as
drop_tactics=True. The rest of this docstring is train.py's.

Train LeanGNN in dependency order.

Each epoch walks Mathlib in dependency order (training/schedule.py). The known set K is the
declarations added so far. At each query (a human-written theorem c):
  1. c is attached to K with only its typeRef edges,
  2. message passing runs over K + c (training/graph_data.PrefixGraph, training/infer.LeanGNN),
  3. the target nodes in K are scored and c's true lemmas (training/labels.py) are the labels,
  4. softmax cross-entropy, one optimizer step (no step for held-out queries),
then c is added to K with all of its edges. Other declarations are just added.

Every query writes one row to <run-dir>/metrics.csv, computed before the model trains on it,
with the model's and a Qwen-cosine baseline's rank of every true lemma.

Usage:
  python training/train.py --graph-dir <dir> --emb-dir <dir> --run-dir <dir> [options]
Resumes automatically from <run-dir>/ckpt.pt. On SIGUSR1 (sent by train.sbatch before the time
limit) it saves a checkpoint and exits with code 75 so the job can be requeued.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import signal
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from graph_data import (RELATIONS, PrefixGraph, check_alignment, load_embeddings, load_graph_dir,
                        parse_edge_weights)
from infer import LeanGNN
from labels import LabelBuilder
from schedule import build_schedule, closed_subset, heldout_queries

EXIT_REQUEUE = 75
KS = (1, 10, 100)
ALL_KS = (10, 100)
# arguments that change results; a resumed run must use the same values
RESULT_ARGS = ("drop_tactics", "rounds", "dim", "head_hidden", "head_layers", "relations", "targets", "seed",
               "heldout_frac", "maxNodes", "query_module_prefix", "lr", "clip", "no_amp", "edge_weight")
RESULT_DEFAULTS = {"edge_weight": "mean"}  # value assumed for checkpoints saved before the argument existed


def tactic_mask(g) -> np.ndarray:
    """bool[N]: declarations in a Mathlib.Tactic module, or named Mathlib.Tactic.* / Mathlib.Meta.*."""
    return np.array([m == "Mathlib.Tactic" or m.startswith("Mathlib.Tactic.")
                     or n.startswith(("Mathlib.Tactic.", "Mathlib.Meta.")) for n, m in zip(g.names, g.module)])


def metric_columns(prefix: str) -> list[str]:
    return ([f"{prefix}r{k}" for k in KS] + [f"{prefix}all{k}" for k in ALL_KS]
            + [f"{prefix}mrr", f"{prefix}mean_rank", f"{prefix}ranks"])


CSV_COLUMNS = (["epoch", "step", "pos", "level", "name", "held_out", "n_labels", "n_labels_dropped",
                "n_scored", "loss"] + metric_columns("") + metric_columns("cos_")
               + ["sec", "peak_mem_gb"])


def rank_metrics(scores: torch.Tensor, lab_idx: torch.Tensor, prefix: str) -> dict:
    """Rank of each true lemma among the scored nodes (1 = best; ties count against it)."""
    ranks = []
    for chunk in lab_idx.split(64):  # rank = number of scored nodes scoring >= this one
        ranks.append((scores[None, :] >= scores[chunk, None]).sum(1))
    ranks = torch.cat(ranks).cpu().numpy()
    out = {f"{prefix}r{k}": float((ranks <= k).mean()) for k in KS}
    out.update({f"{prefix}all{k}": float(ranks.max() <= k) for k in ALL_KS})
    out[f"{prefix}mrr"] = float(1.0 / ranks.min())
    out[f"{prefix}mean_rank"] = float(ranks.mean())
    out[f"{prefix}ranks"] = ";".join(str(int(r)) for r in np.sort(ranks))
    return out


def cosine_scores(E: torch.Tensor, t: int, chunk: int = 65536) -> torch.Tensor:
    """E[:t] @ E[t] in fp32 (rows are unit-norm Qwen embeddings), chunked to bound memory."""
    q = E[t].float()
    return torch.cat([E[i:i + chunk].float() @ q for i in range(0, t, chunk)]) if t else q.new_zeros(0)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graph-dir", type=Path, required=True, help="output of setup_scripts/build_graphs.py")
    p.add_argument("--emb-dir", type=Path, required=True, help="embeddings.npy + names.json")
    p.add_argument("--run-dir", type=Path, required=True, help="checkpoint, metrics.csv, heldout.json")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--dim", type=int, default=1024)
    p.add_argument("--head-hidden", type=int, default=1024)
    p.add_argument("--head-layers", type=int, default=1)
    p.add_argument("--relations", default=",".join(RELATIONS),
                   help=f"comma-separated subset of {','.join(RELATIONS)}; empty string for none")
    p.add_argument("--edge-weight", default="mean",
                   help="edge weighting: mean|sum|sqrt for all relations, or per relation, "
                        "e.g. 'type_rev=sum,value_rev=sqrt' (a bare scheme first resets all)")
    p.add_argument("--targets", choices=("theorems", "all"), default="theorems")
    p.add_argument("--query-module-prefix", default=None, help="only theorems in modules starting with this are queries")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--heldout-frac", type=float, default=0.05)
    p.add_argument("--maxNodes", type=int, default=0, help="train on the lowest levels only, at least this many nodes")
    p.add_argument("--ckpt-every-steps", type=int, default=500)
    p.add_argument("--ckpt-every-min", type=float, default=20.0)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-amp", action="store_true", help="disable bf16 autocast (CUDA only)")
    p.add_argument("--no-grad-ckpt", action="store_true", help="disable gradient checkpointing")
    p.add_argument("--stop-after-steps", type=int, default=0, help="debug: save and exit 75 after this many steps")
    args = p.parse_args()
    args.relations = tuple(r for r in args.relations.split(",") if r)
    args.drop_tactics = True   # saved with the checkpoint, so evaluation knows to drop them too
    try:
        parse_edge_weights(args.edge_weight)
    except ValueError as e:
        p.error(str(e))
    return args


def save_checkpoint(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)  # a job killed mid-write leaves the old file intact


def truncate_csv(path: Path, rows: int) -> None:
    """Keep the header and the first `rows` rows (drops rows written after the last checkpoint)."""
    if not path.exists():
        return
    with path.open(newline="") as f:
        lines = list(csv.reader(f))
    with path.open("w", newline="") as f:
        csv.writer(f).writerows(lines[: rows + 1])


def main():
    args = parse_args()
    device = torch.device(args.device)
    amp = device.type == "cuda" and not args.no_amp
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path, csv_path = args.run_dir / "ckpt.pt", args.run_dir / "metrics.csv"

    # ---- data
    g = load_graph_dir(args.graph_dir)
    E, emb_names = load_embeddings(args.emb_dir)
    check_alignment(g.names, emb_names)
    keep = np.flatnonzero(~tactic_mask(g))
    print(f"dropping {g.N - len(keep):,} tactic declarations of {g.N:,}")
    g, E = g.subset(keep), E[keep]
    sched = build_schedule(g, args.query_module_prefix)
    if args.maxNodes:
        ids = closed_subset(sched, args.maxNodes)
        g, E = g.subset(ids), np.asarray(E[ids])
        print(f"maxNodes: using {g.N:,} nodes")
        sched = build_schedule(g, args.query_module_prefix)
    E = np.asarray(E)
    heldout = heldout_queries(g, sched, args.heldout_frac, args.seed, args.run_dir / "heldout.json")
    labeler = LabelBuilder(args.targets, g, sched)
    fingerprint = {"N": g.N, "nnz_type": int(g.A_type.nnz), "nnz_value": int(g.A_value.nnz),
                   "names_sha1": hashlib.sha1("\n".join(g.names).encode()).hexdigest()}
    print(f"queries {int(sched.is_query.sum()):,} ({int(heldout.sum()):,} held out), targets={args.targets}, "
          f"relations={','.join(args.relations) or 'none'}")

    # ---- model
    model = LeanGNN(E.shape[1], args.dim, args.rounds, args.relations, args.head_hidden,
                    args.head_layers, grad_ckpt=not args.no_grad_ckpt).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    epoch = pos = step = csv_rows = 0
    saved_order = None
    if ckpt_path.exists():
        s = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if s["fingerprint"] != fingerprint:
            raise SystemExit(f"{ckpt_path} was made on different data: {s['fingerprint']} vs {fingerprint}")
        saved = lambda k: s["args"].get(k, RESULT_DEFAULTS.get(k))  # noqa: E731
        diff = {k: (saved(k), getattr(args, k)) for k in RESULT_ARGS if saved(k) != getattr(args, k)}
        if diff:
            raise SystemExit(f"{ckpt_path} was made with different settings (saved, now): {diff}")
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        epoch, pos, step, csv_rows, saved_order = s["epoch"], s["pos"], s["step"], s["csv_rows"], s["order"]
        torch.set_rng_state(s["rng"]["torch"])
        np.random.set_state(s["rng"]["numpy"])
        truncate_csv(csv_path, csv_rows)
        print(f"resumed: epoch {epoch}, pos {pos:,}/{g.N:,}, step {step:,}, csv rows {csv_rows:,}")
    if epoch >= args.epochs:
        print(f"already trained {epoch} epoch(s)")
        (args.run_dir / "DONE").touch()
        return

    def checkpoint_state(order):
        return {"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch, "pos": pos,
                "step": step, "csv_rows": csv_rows, "order": order, "heldout": np.flatnonzero(heldout),
                "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state()},
                "args": {k: getattr(args, k) for k in RESULT_ARGS}, "fingerprint": fingerprint,
                "label_counts": dict(labeler.counts)}

    stop = {"flag": False}
    signal.signal(signal.SIGUSR1, lambda *_: stop.update(flag=True))

    new_csv = not csv_path.exists() or csv_rows == 0
    csv_file = csv_path.open("w" if new_csv else "a", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
    if new_csv:
        writer.writeheader()

    def save(order):
        csv_file.flush()
        os.fsync(csv_file.fileno())
        save_checkpoint(ckpt_path, checkpoint_state(order))

    window: list[dict] = []
    last_ckpt, last_ckpt_step = time.time(), step
    while epoch < args.epochs:
        order, unit_len, level_at = sched.epoch_order(epoch, args.seed)
        if saved_order is not None:
            if not np.array_equal(saved_order, order):
                raise SystemExit("epoch order differs from the checkpoint's; was the schedule code changed?")
            saved_order = None
        pg = PrefixGraph(g, E, order, device, args.edge_weight)
        pg.check_closed(unit_len)
        pos_of = np.empty(g.N, dtype=np.int64)
        pos_of[order] = np.arange(g.N)
        target_pos = np.flatnonzero(labeler.is_target[order])            # scored positions, sorted
        target_rank = np.cumsum(labeler.is_target[order]) - 1            # position -> index in target_pos

        while pos < g.N:
            L, c, t = int(unit_len[pos]), int(order[pos]), pos
            assert L > 0, f"position {pos} is not the start of a unit"
            if sched.is_query[c]:
                lab_pos = pos_of[labeler.labels(c)]
                n_dropped = int((lab_pos >= t).sum())   # expected 0: labels are in K by construction
                lab_pos = lab_pos[lab_pos < t]
                if len(lab_pos):
                    t0 = time.time()
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    if args.targets == "theorems":
                        scored = target_pos[: np.searchsorted(target_pos, t)]
                        lab_idx = target_rank[lab_pos]
                    else:
                        scored = np.arange(t)
                        lab_idx = lab_pos
                    scored_t = torch.from_numpy(scored).to(device)
                    lab_t = torch.from_numpy(lab_idx).to(device)
                    held = bool(heldout[c])
                    model.train(not held)
                    with torch.no_grad() if held else nullcontext():
                        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                            logits = model(pg.features(t), pg.mats(t, args.relations), t, scored_t)
                        loss = -F.log_softmax(logits, dim=0)[lab_t].mean()
                    if not held:
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
                        opt.step()
                        step += 1
                    with torch.no_grad():
                        cos = cosine_scores(pg.E, t)[scored_t]
                        row = {"epoch": epoch, "step": step, "pos": t, "level": int(level_at[t]),
                               "name": g.names[c], "held_out": int(held), "n_labels": len(lab_pos),
                               "n_labels_dropped": n_dropped, "n_scored": len(scored),
                               "loss": round(float(loss), 5)}
                        row.update(rank_metrics(logits.detach(), lab_t, ""))
                        row.update(rank_metrics(cos, lab_t, "cos_"))
                    row["sec"] = round(time.time() - t0, 4)
                    row["peak_mem_gb"] = (round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
                                          if device.type == "cuda" else 0.0)
                    writer.writerow(row)
                    csv_rows += 1
                    window.append(row)
                    if not held and step % args.log_every == 0:
                        tr = [r for r in window if not r["held_out"]]
                        mean = lambda k: np.mean([r[k] for r in tr])  # noqa: E731
                        print(f"epoch {epoch} step {step:,} |K| {t:,} loss {mean('loss'):.3f} "
                              f"r10 {mean('r10'):.3f} (cos {mean('cos_r10'):.3f}) mrr {mean('mrr'):.3f} "
                              f"(cos {mean('cos_mrr'):.3f}) {mean('sec'):.2f}s/q "
                              f"{max(r['peak_mem_gb'] for r in tr):.1f}GB", flush=True)
                        window = []
            pos += L

            due = (step - last_ckpt_step >= args.ckpt_every_steps
                   or time.time() - last_ckpt > 60 * args.ckpt_every_min)
            debug_stop = args.stop_after_steps and step >= args.stop_after_steps
            if due or stop["flag"] or debug_stop:
                save(order)
                last_ckpt, last_ckpt_step = time.time(), step
                if stop["flag"] or debug_stop:
                    print(f"saved checkpoint at epoch {epoch} pos {pos:,} step {step:,}; exiting for requeue",
                          flush=True)
                    csv_file.close()
                    sys.exit(EXIT_REQUEUE)

        print(f"epoch {epoch} done: {step:,} steps; label counts {dict(labeler.counts)}", flush=True)
        epoch += 1
        pos = 0
        save(None)  # the next epoch's order is regenerated from (seed, epoch)
        save_checkpoint(args.run_dir / f"ckpt_epoch{epoch}.pt", checkpoint_state(None))
        last_ckpt, last_ckpt_step = time.time(), step

    csv_file.close()
    (args.run_dir / "DONE").touch()
    print("done")


if __name__ == "__main__":
    main()