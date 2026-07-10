"""Global OOD orchestrator for Phase 4.

Walks both `artifacts/SMI_Detection_CNN_transformers/detection/detseg_output/` and
`artifacts/SMI_Detection_CNN_transformers/segmentation/detseg_output_seg/` for `*_best.pth`
checkpoints and shells out to `python -m detseg.run_ood` for each one
that does not already have a sibling `*_best_ood.json`.

This is a thin convenience wrapper on top of `detseg.run_ood` that
makes the full OOD pass trivially re-runnable after every new training
round.

By default, checkpoints whose sibling `*_ood.json` already exists are
skipped — pass `--force` to re-run them.

Usage
-----
    # Process every *_best.pth that does not already have a sibling _ood.json
    python -m detseg.run_all_ood

    # Force re-evaluation even if the JSON exists
    python -m detseg.run_all_ood --force

    # Preview the commands without running them
    python -m detseg.run_all_ood --dry-run
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Global OOD sweep orchestrator.")
    p.add_argument("--detection-dir", type=str, default="artifacts/SMI_Detection_CNN_transformers/detection/detseg_output",
                   help="Directory containing detection *_best.pth checkpoints.")
    p.add_argument("--segmentation-dir", type=str, default="artifacts/SMI_Detection_CNN_transformers/segmentation/detseg_output_seg",
                   help="Directory containing segmentation *_best.pth checkpoints.")
    p.add_argument("--data-dir", type=str, default="datasets/processed/yolo-v3/v1")
    p.add_argument("--split", type=str, default="test", choices=["test", "val"])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", type=str, default="auto",
                   choices=["auto", "cpu", "cuda"])
    p.add_argument("--force", action="store_true",
                   help="Re-run OOD evaluation even if the sibling *_ood.json already exists. "
                        "By default existing results are skipped.")
    p.add_argument("--head-filter", type=str, default=None,
                   choices=["yolo", "fcos", "detr"],
                   help="Restrict to checkpoints whose filename contains -<head>-. "
                        "Useful because the OOD scoring head only supports yolo "
                        "single-scale logits today.")
    p.add_argument("--runs-dir", type=str, default=None,
                   help="Forwarded to run_ood --runs-dir for sibling JSON lookup.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print commands without executing them.")
    return p


def _infer_task(ckpt_path: pathlib.Path) -> str | None:
    """Infer task from filename, robust to the checkpoint being moved dirs.

    Accepts both legacy ``{model}-detection-...`` and phase-3
    ``{model}-{yolo|fcos|detr}-...`` names; the latter all imply detection.
    """
    stem = ckpt_path.stem
    if "-detection-" in stem:
        return "detection"
    if "-segmentation-" in stem:
        return "segmentation"
    for head in ("-yolo-", "-fcos-", "-detr-"):
        if head in stem:
            return "detection"
    return None


def _discover_checkpoints(*dirs: pathlib.Path) -> list[pathlib.Path]:
    """Return every *_best.pth under the given dirs, sorted for determinism."""
    ckpts: list[pathlib.Path] = []
    for d in dirs:
        if not d.exists():
            continue
        ckpts.extend(sorted(d.glob("*_best.pth")))
    return ckpts


def _build_cmd(ckpt: pathlib.Path, task: str, args) -> list[str]:
    cmd = [
        sys.executable, "-m", "detseg.run_ood",
        "--checkpoint", str(ckpt),
        "--task", task,
        "--data-dir", args.data_dir,
        "--split", args.split,
        "--batch-size", str(args.batch_size),
        "--num-workers", str(args.num_workers),
        "--device", args.device,
    ]
    if args.runs_dir:
        cmd.extend(["--runs-dir", args.runs_dir])
    return cmd


def main() -> int:
    args = _build_parser().parse_args()

    det_dir = pathlib.Path(args.detection_dir)
    seg_dir = pathlib.Path(args.segmentation_dir)

    ckpts = _discover_checkpoints(det_dir, seg_dir)
    if args.head_filter is not None:
        token = f"-{args.head_filter}-"
        ckpts = [c for c in ckpts if token in c.stem]
    if not ckpts:
        print(f"No *_best.pth checkpoints found under {det_dir} or {seg_dir}.")
        return 0

    print(f"Discovered {len(ckpts)} checkpoint(s):")
    for c in ckpts:
        print(f"  {c}")

    skip_existing = not args.force

    n_processed, n_skipped, n_failed = 0, 0, 0
    for ckpt in ckpts:
        task = _infer_task(ckpt)
        if task is None:
            print(f"  [SKIP] {ckpt.name} (cannot infer task from filename)")
            n_skipped += 1
            continue

        json_path = ckpt.with_name(f"{ckpt.stem}_ood.json")
        if skip_existing and json_path.exists():
            print(f"  [SKIP] {ckpt.name} ({json_path.name} already exists)")
            n_skipped += 1
            continue

        cmd = _build_cmd(ckpt, task, args)
        print(f"\n{'=' * 70}")
        print(f"  Running OOD: {ckpt.name}  (task={task})")
        print(f"  Cmd: {' '.join(cmd)}")
        print(f"{'=' * 70}")

        if args.dry_run:
            n_processed += 1
            continue

        rc = subprocess.call(cmd)
        if rc == 0:
            n_processed += 1
        else:
            n_failed += 1
            print(f"  [FAIL] {ckpt.name} (rc={rc})")

    print(f"\n{'=' * 70}")
    print(f"OOD sweep done. processed={n_processed} skipped={n_skipped} failed={n_failed}")
    print(f"{'=' * 70}")

    return 0 if n_failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
