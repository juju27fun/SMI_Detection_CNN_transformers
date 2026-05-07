#!/usr/bin/env python3
"""
generate_long_sequence_dataset.py — Build a long-sequence detection dataset
by concatenating labelled particle segments under all in-group permutations,
with laser-noise padding at every join to break event continuity.

Inputs:
  --source-dataset   Existing labelled YOLO dataset (default: ./yolo_dataset)
                     Each split's particle signals + labels are reused verbatim;
                     this preserves the v2-detector annotations and guarantees
                     no source segment leaks across the long-sequence splits.
  --noise-dir        Laser-noise pool (default: ../P0/data/Noise)

Output:
  yolo_dataset_long/
    {train,val,test}/
      signals/long_{split}_{nnnnn}.npy   — concatenated signal, dtype=float64
      labels/long_{split}_{nnnnn}.txt    — YOLO 'cid center width' lines
    dataset.yaml                          — config + per-split counts
    manifest.csv                          — long_id -> sources / group / perm
"""

import argparse
import csv
import itertools
import math
import os
from collections import Counter

import numpy as np
import yaml


CLASS_NAMES = ["2um", "4um", "10um"]
CLASS_NAME_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}


# ── Source pool ─────────────────────────────────────────────────────────────

def _parse_label_file(path, signal_len):
    """Return list of (left, right, class_id) in sample indices."""
    events = []
    with open(path, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 3:
                continue
            try:
                cid = int(parts[0])
                center = float(parts[1])
                width = float(parts[2])
            except ValueError:
                continue
            left = int(round((center - width / 2.0) * signal_len))
            right = int(round((center + width / 2.0) * signal_len))
            left = max(0, min(signal_len, left))
            right = max(0, min(signal_len, right))
            if right > left:
                events.append((left, right, cid))
    return events


def load_split_pool(dataset_dir, split, include_augmented):
    """
    Return list of (signal, events) for one split.

    Background (noise) samples are skipped because the long-sequence dataset
    is built from particle segments only — laser-noise padding at joins
    already covers the empty-region case.
    """
    sig_dir = os.path.join(dataset_dir, split, "signals")
    lbl_dir = os.path.join(dataset_dir, split, "labels")
    if not os.path.isdir(sig_dir) or not os.path.isdir(lbl_dir):
        raise FileNotFoundError(
            f"Source split '{split}' missing under {dataset_dir}")

    samples = []
    for fname in sorted(os.listdir(sig_dir)):
        if not fname.endswith(".npy"):
            continue
        base = os.path.splitext(fname)[0]
        cls_token = base.split("_", 1)[0]
        if cls_token not in CLASS_NAME_TO_ID:
            # noise / background — excluded
            continue
        if not include_augmented and "_aug_" in base:
            continue
        sig_path = os.path.join(sig_dir, fname)
        lbl_path = os.path.join(lbl_dir, base + ".txt")
        if not os.path.isfile(lbl_path):
            continue
        signal = np.load(sig_path)
        events = _parse_label_file(lbl_path, len(signal))
        if not events:
            continue
        samples.append((signal, events))
    return samples


# ── Laser-noise pool ────────────────────────────────────────────────────────

def load_noise_pool(noise_dir, chunk_len):
    """Slice every .npy in noise_dir into non-overlapping chunks of chunk_len."""
    chunks = []
    for fname in sorted(os.listdir(noise_dir)):
        if not fname.endswith(".npy"):
            continue
        sig = np.load(os.path.join(noise_dir, fname))
        n = len(sig) // chunk_len
        for i in range(n):
            chunks.append(sig[i * chunk_len:(i + 1) * chunk_len].astype(np.float64))
    if not chunks:
        raise RuntimeError(
            f"No noise chunks of length {chunk_len} could be extracted from "
            f"{noise_dir}")
    return chunks


# ── Noise padding ───────────────────────────────────────────────────────────

def apply_noise_padding(signal, events, noise_pool, pad, rng):
    """
    Replace the first and last `pad` samples of `signal` with two independent
    laser-noise chunks. Drop every event that overlaps those padded regions
    so the long sequence never contains a half-event next to a join.

    Returns (padded_signal, kept_events).
    """
    N = len(signal)
    if pad <= 0:
        return signal.copy(), list(events)
    if 2 * pad >= N:
        raise ValueError(
            f"noise_pad={pad} is too large for signal length {N}")

    out = signal.copy().astype(np.float64, copy=False)
    i_left = int(rng.integers(0, len(noise_pool)))
    i_right = int(rng.integers(0, len(noise_pool)))
    out[:pad] = noise_pool[i_left][:pad]
    out[-pad:] = noise_pool[i_right][:pad]

    kept = []
    for left, right, cid in events:
        if right <= pad or left >= N - pad:
            continue          # entirely inside a padded edge
        if left < pad or right > N - pad:
            continue          # straddles a pad boundary -> partial event
        kept.append((left, right, cid))
    return out, kept


# ── Stratified group sampling ───────────────────────────────────────────────

def draw_group_stratified(class_indices, nseq, rng):
    """Stratified per-group sampling.

    Each group is built by first assigning a class to every slot (one slot
    per class up to ``nseq // nclasses``, the remainder distributed at
    random per group), then drawing a distinct file from that class's pool.
    Over many groups the per-class share converges to ``1/nclasses`` at
    the segment level — independent of the source pool's class skew.

    Parameters
    ----------
    class_indices : dict[int, list[int]]
        Class-id -> list of pool positions for that class. Empty classes
        must be filtered out by the caller.
    nseq : int
        Group size.
    rng : numpy.random.Generator
    """
    classes = sorted(class_indices.keys())
    nclasses = len(classes)
    base = nseq // nclasses
    extra = nseq - base * nclasses

    slot_classes = []
    for c in classes:
        slot_classes.extend([c] * base)
    if extra > 0:
        slot_classes.extend(
            int(c) for c in rng.choice(classes, size=extra, replace=False)
        )
    rng.shuffle(slot_classes)

    chosen, used = [], set()
    for c in slot_classes:
        pool = [i for i in class_indices[c] if i not in used]
        if not pool:
            # Class exhausted within this group — fall back to any unused
            # index so the group still has nseq distinct sources.
            all_idx = [i for cls in classes for i in class_indices[cls]]
            pool = [i for i in all_idx if i not in used]
            if not pool:
                raise RuntimeError(
                    f"source pool exhausted before group filled (nseq={nseq})")
        pick = int(rng.choice(pool))
        chosen.append(pick)
        used.add(pick)
    return chosen


# ── Long-sequence assembly ──────────────────────────────────────────────────

def build_long_sequence(group, perm, seg_len):
    """
    Concatenate `len(perm)` segments from `group` in the order given by
    `perm` (tuple of indices). Returns (long_signal, [(cid, left, right), ...])
    with sample-domain event positions in the long signal coordinate frame.
    """
    parts = []
    long_events = []
    for k, idx in enumerate(perm):
        sig, evs = group[idx]
        parts.append(sig)
        offset = k * seg_len
        for left, right, cid in evs:
            long_events.append((cid, left + offset, right + offset))
    return np.concatenate(parts), long_events


def write_long_sample(out_dir, split, idx, long_sig, long_events):
    """Write signal .npy + YOLO label .txt under out_dir/split/."""
    base = f"long_{split}_{idx:05d}"
    np.save(os.path.join(out_dir, split, "signals", base + ".npy"), long_sig)
    N = len(long_sig)
    lbl_path = os.path.join(out_dir, split, "labels", base + ".txt")
    with open(lbl_path, "w") as fh:
        for cid, left, right in long_events:
            center = (left + right) / (2.0 * N)
            width = (right - left) / float(N)
            fh.write(f"{cid} {center:.6f} {width:.6f}\n")
    return base


# ── Per-split pipeline ──────────────────────────────────────────────────────

def process_split(split, source_pool, noise_pool, args, rng,
                  out_dir, manifest_writer, source_filenames):
    """
    Draw `n_groups` groups of `nseq` segments from source_pool, expand each
    into all (or up to --max-perms) permutations, and write the long signals.

    Returns (n_long_seqs, class_event_counts).
    """
    n_groups = args.n_groups[split]
    nseq = args.nseq
    pad = args.noise_pad
    seg_len = args.segment_len

    if len(source_pool) < nseq:
        raise RuntimeError(
            f"Split '{split}' has only {len(source_pool)} usable source "
            f"segments but nseq={nseq}; reduce --nseq or use a larger source "
            f"split.")

    # Build class -> pool-indices map for stratified sampling. The class id
    # of each pool entry is recovered from its filename prefix (set by
    # generate_yolo_dataset.py).
    indices = np.arange(len(source_pool))
    class_indices = {c: [] for c in range(len(CLASS_NAMES))}
    for i, name in enumerate(source_filenames[split]):
        cls_token = name.split("_", 1)[0]
        cid = CLASS_NAME_TO_ID.get(cls_token)
        if cid is not None:
            class_indices[cid].append(i)
    # Remove empty classes so the stratified sampler does not see them.
    class_indices = {c: idxs for c, idxs in class_indices.items() if idxs}
    use_balance = bool(args.balance_source) and len(class_indices) >= 2
    if args.balance_source and not use_balance:
        print(f"  [warn] split '{split}': only {len(class_indices)} class(es) "
              f"in pool — falling back to uniform sampling.")
    if use_balance:
        per_cls = ", ".join(f"{CLASS_NAMES[c]}={len(idxs)}"
                            for c, idxs in sorted(class_indices.items()))
        print(f"  [balance] split '{split}': stratified by class ({per_cls})")

    long_idx = 0
    class_counts = Counter()

    for g in range(n_groups):
        # Draw nseq distinct sources WITHOUT replacement within the group.
        if use_balance:
            chosen = draw_group_stratified(class_indices, nseq, rng)
        else:
            chosen = rng.choice(indices, size=nseq, replace=False).tolist()
        # Apply noise padding BEFORE permuting so a given source's pad-noise
        # is identical across all permutations of the group (cheap, and means
        # the only thing that changes between permutations is the order).
        padded_group = []
        for src_idx in chosen:
            sig, evs = source_pool[int(src_idx)]
            p_sig, p_evs = apply_noise_padding(
                sig, evs, noise_pool, pad, rng)
            padded_group.append((p_sig, p_evs))

        perms = list(itertools.permutations(range(nseq)))
        if args.max_perms > 0:
            perms = perms[:args.max_perms]

        for p_id, perm in enumerate(perms):
            long_sig, long_evs = build_long_sequence(
                padded_group, perm, seg_len)
            base = write_long_sample(
                out_dir, split, long_idx, long_sig, long_evs)

            src_files = ";".join(source_filenames[split][int(i)] for i in chosen)
            order = ",".join(str(i) for i in perm)
            manifest_writer.writerow({
                "long_id": base,
                "split": split,
                "group_id": g,
                "perm_id": p_id,
                "perm_order": order,
                "n_events": len(long_evs),
                "source_files": src_files,
            })
            for cid, _, _ in long_evs:
                class_counts[cid] += 1
            long_idx += 1

    return long_idx, class_counts


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate long-sequence YOLO dataset by concatenating "
                    "labelled segments under all in-group permutations.")
    parser.add_argument("--source-dataset", type=str, default="./yolo_dataset",
                        help="Existing labelled YOLO dataset (default: "
                             "./yolo_dataset)")
    parser.add_argument("--noise-dir", type=str,
                        default="/home/intern/Documents/Internship_jlb_2026/"
                                "P0/data/Noise",
                        help="Laser-noise directory (default: P0/data/Noise)")
    parser.add_argument("--output", type=str, default="./yolo_dataset_long",
                        help="Output directory")
    parser.add_argument("--nseq", type=int, default=4,
                        help="Number of segments per long sequence (default 4)")
    parser.add_argument("--segment-len", type=int, default=16384,
                        help="Native segment length in samples (default 16384)")
    parser.add_argument("--noise-pad", type=int, default=300,
                        help="Number of samples replaced with laser-noise at "
                             "each segment edge (default 300 ≈ 150 µs at 2 MHz)")
    parser.add_argument("--n-groups-train", type=int, default=100,
                        help="Number of base groups for the train split "
                             "(default 100 → 100 * nseq! sequences)")
    parser.add_argument("--n-groups-val", type=int, default=30)
    parser.add_argument("--n-groups-test", type=int, default=30)
    parser.add_argument("--max-perms", type=int, default=0,
                        help="Cap permutations per group (0 = all nseq!). "
                             "Use a small value for quick smoke tests.")
    parser.add_argument("--include-augmented", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="Include _aug_ samples from the source dataset "
                             "(default: originals only — augmented copies "
                             "share their source's events).")
    parser.add_argument("--balance-source", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Stratified per-group sampling: each group gets "
                             "approximately nseq/nclasses segments of each "
                             "class so the per-class share at the segment "
                             "level is independent of the source pool's skew. "
                             "Default: enabled. Use --no-balance-source to "
                             "fall back to pure uniform sampling.")
    parser.add_argument("--fs", type=int, default=2_000_000,
                        help="Sampling frequency stored in dataset.yaml")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.n_groups = {
        "train": args.n_groups_train,
        "val": args.n_groups_val,
        "test": args.n_groups_test,
    }

    rng = np.random.default_rng(args.seed)
    out_dir = os.path.abspath(args.output)
    os.makedirs(out_dir, exist_ok=True)

    # ── Load sources per split ─────────────────────────────────────────────
    print(f"Loading sources from {args.source_dataset} "
          f"(include_augmented={args.include_augmented})")
    source_pool = {}
    source_filenames = {}
    for split in ("train", "val", "test"):
        samples = load_split_pool(
            args.source_dataset, split, args.include_augmented)
        source_pool[split] = samples
        # We need filenames for the manifest — re-walk to recover them.
        files = []
        sig_dir = os.path.join(args.source_dataset, split, "signals")
        for fname in sorted(os.listdir(sig_dir)):
            if not fname.endswith(".npy"):
                continue
            base = os.path.splitext(fname)[0]
            if base.split("_", 1)[0] not in CLASS_NAME_TO_ID:
                continue
            if not args.include_augmented and "_aug_" in base:
                continue
            lbl = os.path.join(args.source_dataset, split, "labels", base + ".txt")
            if not os.path.isfile(lbl):
                continue
            sig = np.load(os.path.join(sig_dir, fname))
            if _parse_label_file(lbl, len(sig)):
                files.append(base)
        source_filenames[split] = files
        assert len(files) == len(samples), (
            f"manifest filename / sample mismatch in split '{split}': "
            f"{len(files)} vs {len(samples)}")
        print(f"  {split}: {len(samples)} usable particle segments")

    # ── Validate segment length ────────────────────────────────────────────
    for split, samples in source_pool.items():
        if not samples:
            continue
        seg_n = len(samples[0][0])
        if seg_n != args.segment_len:
            raise RuntimeError(
                f"Source segment length is {seg_n} but --segment-len="
                f"{args.segment_len}. Pass --segment-len {seg_n} or use a "
                f"different source dataset.")

    # ── Noise pool ─────────────────────────────────────────────────────────
    print(f"Loading noise pool from {args.noise_dir} "
          f"(chunk_len={args.noise_pad})")
    noise_pool = load_noise_pool(args.noise_dir, args.noise_pad)
    print(f"  {len(noise_pool)} laser-noise chunks of {args.noise_pad} samples")

    # ── Output dirs + manifest ─────────────────────────────────────────────
    for split in ("train", "val", "test"):
        os.makedirs(os.path.join(out_dir, split, "signals"), exist_ok=True)
        os.makedirs(os.path.join(out_dir, split, "labels"), exist_ok=True)

    manifest_path = os.path.join(out_dir, "manifest.csv")
    counts = {}
    class_counts_global = {}
    with open(manifest_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "long_id", "split", "group_id", "perm_id",
            "perm_order", "n_events", "source_files"])
        writer.writeheader()
        for split in ("train", "val", "test"):
            n_long, cc = process_split(
                split, source_pool[split], noise_pool, args, rng,
                out_dir, writer, source_filenames)
            counts[split] = n_long
            class_counts_global[split] = dict(cc)
            print(f"  wrote {n_long} long sequences for split '{split}'")

    # ── dataset.yaml ───────────────────────────────────────────────────────
    long_len = args.nseq * args.segment_len
    perm_count = (math.factorial(args.nseq)
                  if args.max_perms <= 0 else
                  min(math.factorial(args.nseq), args.max_perms))
    yaml_data = {
        "path": out_dir,
        "train": "train/signals",
        "val": "val/signals",
        "test": "test/signals",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
        "sampling_frequency_hz": int(args.fs),
        "signal_lengths": {
            "long_sequence": int(long_len),
            "source_segment": int(args.segment_len),
        },
        "generation_params": {
            "seed": int(args.seed),
            "source_dataset": os.path.abspath(args.source_dataset),
            "noise_dir": os.path.abspath(args.noise_dir),
            "nseq": int(args.nseq),
            "segment_len": int(args.segment_len),
            "noise_pad": int(args.noise_pad),
            "n_groups": {k: int(v) for k, v in args.n_groups.items()},
            "max_perms": int(args.max_perms),
            "permutations_per_group": int(perm_count),
            "include_augmented": bool(args.include_augmented),
            "sampling": "stratified" if args.balance_source else "uniform",
        },
        "splits": {
            split: {
                "n_long_sequences": int(counts.get(split, 0)),
                "n_source_segments": int(len(source_pool[split])),
                "events_per_class": {
                    CLASS_NAMES[c]: int(class_counts_global[split].get(c, 0))
                    for c in range(len(CLASS_NAMES))
                },
            }
            for split in ("train", "val", "test")
        },
    }
    with open(os.path.join(out_dir, "dataset.yaml"), "w") as fh:
        yaml.dump(yaml_data, fh, default_flow_style=False, sort_keys=False)

    print(f"\nDataset written to: {out_dir}")
    print(f"  long sequence length: {long_len} samples "
          f"({long_len / args.fs * 1e3:.2f} ms at {args.fs/1e6:.1f} MHz)")
    for split in ("train", "val", "test"):
        ev = class_counts_global[split]
        total_ev = sum(ev.values())
        print(f"  {split}: {counts[split]} sequences, {total_ev} events "
              f"({', '.join(f'{CLASS_NAMES[c]}={ev.get(c,0)}' for c in range(len(CLASS_NAMES)))})")


if __name__ == "__main__":
    main()
