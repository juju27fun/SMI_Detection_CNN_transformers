"""Post-training enrichment: latency scaling + quantisation on a trained run.

``train_detection.py`` and ``train_segmentation.py`` already log a
*single-point* latency (median ms, measured on CPU) and state-dict size.
The Phase-3 plots (``latency_scaling``, ``quantization_degradation``,
``pareto_map_vs_latency_embedded``) however need per-length measurements
and INT8 stats. This module provides a post-processing step that takes a
finished run's JSON + its best checkpoint and merges the extra fields
in-place:

- ``embed/latency_median_ms_cpu``        — torch forward on desktop CPU
- ``embed/latency_median_ms_cuda``       — torch forward on CUDA (if available)
- ``embed/latency_median_ms_onnx_cpu``   — ONNX Runtime CPU provider (if onnxruntime installed)
- ``latency_scaling``                    — ``{input_length: median_ms}`` across a sweep
- ``embed/size_fp32_mb``                 — FP32 state-dict size on disk
- ``embed/size_int8_mb``                 — INT8 state-dict size on disk (dynamic quant)
- ``embed/size_ratio``                   — INT8 / FP32 (lower is better, ideal ~ 0.25)
- ``embed/DeltaAP_quant@0.5``            — FP32 to INT8 mAP drop (only if --with-deltaap)

The script is idempotent: re-running it on the same JSON overwrites the
enrichment keys but does not touch the training-side metrics.

Usage::

    python -m detseg.postprocess --runs-dir artifacts/SMI_Detection_CNN_transformers/detection/detseg_output/runs \\
        --output-dir artifacts/SMI_Detection_CNN_transformers/detection/detseg_output \\
        --data-dir datasets/processed/yolo-v3/v1
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile
import time
from typing import Iterable

import torch

from detseg.latency_bench import benchmark_onnx, benchmark_torch, scaling_benchmark
from detseg.models import (
    build_detector,
    build_segmenter,
    scale_segmenter_to_budget,
    scale_to_budget,
)
from detseg.quantize import quantize_dynamic_pytorch

_SUPPORTS_FINAL_STRIDE = {"fcn1d", "inception1d", "tcn1d", "conv1d_gap"}
_PATCHTST_PRETRAINED_LABELS = {
    "patchtst_pretrained_frozen": "linear_probe",
    "patchtst_pretrained_full": "full",
}
_MOMENT_OFFICIAL_LABELS = {
    "moment_official_frozen": "linear_probe",
    "moment_official_full": "full",
}
_BACKBONE_RESULT_ALIASES = {
    "patchtst_compact": "patchtst",
}


# ----------------------------------------------------------------------
# Model re-instantiation from a training-side JSON
# ----------------------------------------------------------------------
def _segmentation_kwargs(rec: dict) -> dict:
    model = rec.get("model")
    if model == "ecg_delnet":
        return {
            "depth": int(rec.get("seg_depth", 4)),
            "base_width": int(rec.get("seg_width", 16)),
        }
    return {}


def rebuild_model(rec: dict, *, num_classes: int | None = None) -> torch.nn.Module:
    """Reconstruct a detector or segmenter matching a finished run JSON.

    Detection records require ``backbone`` and ``head``. Segmentation records
    require ``model``. Both paths honour ``param_budget`` when present so the
    rebuilt module matches the checkpoint shapes.
    """
    task = rec.get("task", "detection")
    if task == "segmentation":
        model_name = rec["model"]
        seg_num_classes = int(num_classes or rec.get("num_classes", 4) or 4)
        kwargs = _segmentation_kwargs(rec)
        param_budget = rec.get("param_budget")
        if param_budget is not None:
            model, _info = scale_segmenter_to_budget(
                model_name,
                target_params=int(param_budget),
                tolerance=float(rec.get("param_budget_tolerance", 0.2)),
                extra_kwargs={"num_classes": seg_num_classes, **kwargs},
            )
            return model
        return build_segmenter(model_name, num_classes=seg_num_classes, **kwargs)

    result_backbone = rec["backbone"]
    backbone = rec.get("backbone_factory") or _BACKBONE_RESULT_ALIASES.get(result_backbone, result_backbone)
    head = rec.get("head", "yolo")
    num_queries = int(rec.get("num_queries", 30) or 30)
    param_budget = rec.get("param_budget")
    det_num_classes = int(num_classes or rec.get("num_classes", 3) or 3)

    backbone_kwargs = (
        {"final_stride": int(rec.get("final_stride", 32))}
        if backbone in _SUPPORTS_FINAL_STRIDE
        else {}
    )
    if backbone == "patchtst_pretrained":
        mode = rec.get("patchtst_pretrained_mode")
        if mode is None:
            mode = _PATCHTST_PRETRAINED_LABELS.get(result_backbone, "linear_probe")
        backbone_kwargs.update(
            {
                "input_length": int(rec.get("input_length") or 4096),
                "finetune_mode": mode,
            }
        )
        pretrained_meta = rec.get("pretrained_metadata") or {}
        cache_dir = pretrained_meta.get("cache_dir")
        model_id = pretrained_meta.get("model_id")
        if cache_dir:
            backbone_kwargs["cache_dir"] = cache_dir
        if model_id:
            backbone_kwargs["model_id"] = model_id
    if backbone == "moment_official":
        mode = rec.get("moment_official_mode")
        if mode is None:
            mode = _MOMENT_OFFICIAL_LABELS.get(result_backbone, "linear_probe")
        backbone_kwargs.update(
            {
                "input_length": int(rec.get("input_length") or 4096),
                "finetune_mode": mode,
            }
        )
        pretrained_meta = rec.get("pretrained_metadata") or {}
        cache_dir = pretrained_meta.get("cache_dir")
        model_id = pretrained_meta.get("model_id")
        if cache_dir:
            backbone_kwargs["cache_dir"] = cache_dir
        if model_id:
            backbone_kwargs["model_id"] = model_id

    if param_budget is not None:
        bb_module, _info = scale_to_budget(
            backbone, target_params=int(param_budget),
            tolerance=0.2, extra_kwargs=backbone_kwargs,
        )
        return build_detector(
            backbone, num_classes=det_num_classes, head=head,
            num_queries=num_queries, backbone_instance=bb_module,
        )
    return build_detector(
        backbone, num_classes=det_num_classes, head=head,
        num_queries=num_queries, **backbone_kwargs,
    )


def load_checkpoint_into(model: torch.nn.Module, ckpt_path: pathlib.Path) -> None:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.train(False)


# ----------------------------------------------------------------------
# Individual enrichment steps (each one tolerant to missing dependencies)
# ----------------------------------------------------------------------
def measure_latency_targets(
    model: torch.nn.Module, input_length: int,
    *,
    n_warmup: int = 20, n_iters: int = 200,
) -> dict[str, float]:
    """Measure latency across deployment targets (median ms, batch 1).

    Produces the canonical ``embed/latency_median_ms_{target}`` keys defined
    in ``AGENTS.md` and `.agents/skills/detseg-metrics/SKILL.md``:

    - ``embed/latency_median_ms_cpu``      — torch CPU (always)
    - ``embed/latency_median_ms_cuda``     — torch CUDA (when available)
    - ``embed/latency_median_ms_onnx_cpu`` — ONNX Runtime CPU provider
      (when ``onnxruntime`` is installed). Closest proxy for embedded
      deployment since ORT is the runtime most embedded targets use.
    """
    out: dict[str, float] = {}
    # CPU (torch)
    try:
        r_cpu = benchmark_torch(
            model.cpu(), batch_size=1, input_length=int(input_length),
            device="cpu", n_warmup=n_warmup, n_iters=n_iters,
        )
        out["embed/latency_median_ms_cpu"] = r_cpu.median_ms
    except Exception as e:
        print(f"    [warn] CPU latency failed: {e}")
    # CUDA (if available)
    if torch.cuda.is_available():
        try:
            model_cuda = model.cuda()
            r_cu = benchmark_torch(
                model_cuda, batch_size=1, input_length=int(input_length),
                device="cuda", n_warmup=n_warmup, n_iters=n_iters,
            )
            out["embed/latency_median_ms_cuda"] = r_cu.median_ms
            model.cpu()  # leave model on CPU for downstream quant steps
        except Exception as e:
            print(f"    [warn] CUDA latency failed: {e}")
    # ONNX Runtime CPU (proxy for embedded deployment)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = pathlib.Path(tmp) / "model_fp32.onnx"
            example = torch.randn(1, 1, int(input_length))
            torch.onnx.export(
                model.cpu().train(False), example, onnx_path.as_posix(),
                opset_version=17,
                input_names=["signal"], output_names=["out"],
                dynamic_axes={"signal": {0: "batch", 2: "length"}},
            )
            r_onnx = benchmark_onnx(
                onnx_path.as_posix(),
                batch_size=1, input_length=int(input_length),
                providers=("CPUExecutionProvider",),
                n_warmup=n_warmup, n_iters=n_iters,
            )
            out["embed/latency_median_ms_onnx_cpu"] = r_onnx.median_ms
    except ImportError as e:
        print(f"    [warn] ONNX-CPU latency skipped (onnxruntime missing): {e}")
    except Exception as e:
        print(f"    [warn] ONNX-CPU latency failed: {e}")
    return out


def measure_latency_scaling(
    model: torch.nn.Module,
    *,
    input_lengths: Iterable[int] = (4096, 8192, 16384, 32768),
    device: str = "cpu",
    n_iters: int = 100,
) -> dict[int, float]:
    """Measure median latency at several input lengths for the scaling plot.

    Runs on CPU by default so the quadratic-attention curvature isn't
    masked by GPU parallelism. Caller can override ``device='cuda'`` to
    benchmark GPU scaling separately.
    """
    model = model.cpu() if device == "cpu" else model.cuda()
    report = scaling_benchmark(
        model, input_lengths=tuple(input_lengths),
        batch_size=1, device=device, n_iters=n_iters,
    )
    out: dict[int, float] = {}
    for row in report.get("reports", []):
        if "median_ms" in row and "input_length" in row:
            out[int(row["input_length"])] = float(row["median_ms"])
    return out


def measure_quantisation_size(model: torch.nn.Module) -> dict[str, float]:
    """Size-only quant report via PyTorch dynamic quantisation.

    Always tries to quantise ``nn.Linear`` modules so the measurement is
    uniform across backbones. For CNN detectors this reports mainly the
    size of linear projection heads; the meaningful INT8 story for CNNs
    usually needs the ONNX static-quant path, which is slower and
    optional.
    """
    from detseg.quantize import _state_dict_bytes

    try:
        report = quantize_dynamic_pytorch(model.cpu())
        return {
            "embed/size_fp32_mb": report.fp32_bytes / 1e6,
            "embed/size_int8_mb": report.int8_bytes / 1e6,
            "embed/size_ratio":   report.size_ratio,
        }
    except Exception as e:
        print(f"    [warn] dynamic quant failed ({e}); FP32 size only")
        return {
            "embed/size_fp32_mb": _state_dict_bytes(model) / 1e6,
        }


def measure_deltaap(
    model_fp32: torch.nn.Module,
    model_int8: torch.nn.Module,
    rec: dict,
    data_dir: pathlib.Path,
) -> dict[str, float]:
    """Compute FP32 vs INT8 mAP on the test split. Slow -- gated by CLI flag.

    Uses the same decoder and threshold as the original run so the
    numbers stay comparable with the training-side mAP.
    """
    from torch.utils.data import DataLoader

    from detseg.data import YoloSignalDataset, yolo_collate
    from detseg.metrics import (
        compute_map1d,
        decode_detr_predictions,
        decode_fcos_predictions,
        decode_predictions,
    )

    head = rec.get("head", "yolo")
    input_length = int(rec["input_length"])
    num_classes = int(rec.get("num_classes", 3))
    score_thresh = float(rec.get("score_thresh", 0.3))
    nms_iou = float(rec.get("nms_iou", 0.5))
    stride = int(rec.get("stride", 32))
    strides = tuple(rec.get("strides") or (stride,))

    def _decode_yolo(out):
        return decode_predictions(
            out, input_length=input_length, stride=stride,
            num_classes=num_classes, score_thresh=score_thresh,
        )

    def _decode_fcos(out):
        return decode_fcos_predictions(
            out, strides=strides, input_length=input_length,
            num_classes=num_classes, score_thresh=score_thresh, nms_iou=nms_iou,
        )

    def _decode_detr(out):
        return decode_detr_predictions(
            out, input_length=input_length, num_classes=num_classes,
            score_thresh=score_thresh,
        )

    decode_fn = {"yolo": _decode_yolo, "fcos": _decode_fcos, "detr": _decode_detr}[head]

    test_set = YoloSignalDataset(str(data_dir / "test"), augment=False)
    loader = DataLoader(test_set, batch_size=16, shuffle=False,
                        num_workers=0, collate_fn=yolo_collate)

    def _score(m: torch.nn.Module) -> tuple[list, list]:
        m.train(False)
        m_device = next(m.parameters()).device
        preds, gts = [], []
        with torch.no_grad():
            for signals, targets in loader:
                signals = signals.to(m_device)
                out = m(signals)
                preds.extend(decode_fn(out))
                for tgt in targets:
                    if tgt.numel() == 0:
                        gts.append([])
                    else:
                        rows = []
                        for r in tgt:
                            rows.append((
                                int(r[0].item()),
                                (float(r[1].item()) - float(r[2].item()) / 2) * input_length,
                                (float(r[1].item()) + float(r[2].item()) / 2) * input_length,
                            ))
                        gts.append(rows)
        return preds, gts

    fp32_preds, gts = _score(model_fp32)
    int8_preds, _ = _score(model_int8)
    fp32_map = compute_map1d(fp32_preds, gts, num_classes=num_classes, iou_thresholds=(0.5,))
    int8_map = compute_map1d(int8_preds, gts, num_classes=num_classes, iou_thresholds=(0.5,))
    delta = float(fp32_map["mAP@0.5"]) - float(int8_map["mAP@0.5"])
    return {
        "embed/mAP_fp32@0.5": float(fp32_map["mAP@0.5"]),
        "embed/mAP_int8@0.5": float(int8_map["mAP@0.5"]),
        "embed/DeltaAP_quant@0.5": delta,
    }


# ----------------------------------------------------------------------
# Top-level driver
# ----------------------------------------------------------------------
def postprocess_run(
    json_path: pathlib.Path,
    output_dir: pathlib.Path,
    *,
    data_dir: pathlib.Path | None = None,
    with_deltaap: bool = False,
    scaling_lengths: Iterable[int] = (4096, 8192, 16384, 32768),
    scaling_device: str = "cpu",
    skip_existing: bool = False,
) -> bool:
    """Enrich a single training-side JSON in place. Returns True on success."""
    with open(json_path) as f:
        rec = json.load(f)

    if skip_existing and rec.get("latency_scaling") and rec.get("embed/size_ratio") is not None:
        print(f"  [skip] {json_path.name}: already post-processed")
        return True

    ckpt_path = output_dir / f"{rec['run_tag']}_best.pth"
    if not ckpt_path.exists():
        print(f"  [skip] {json_path.name}: missing checkpoint {ckpt_path.name}")
        return False

    print(f"\n  Post-processing {json_path.name}")
    t0 = time.time()

    # Rebuild + load.
    task = rec.get("task", "detection")
    default_classes = 4 if task == "segmentation" else 3
    num_classes = int(rec.get("num_classes", default_classes) or default_classes)

    model_fp32 = rebuild_model(rec, num_classes=num_classes)
    load_checkpoint_into(model_fp32, ckpt_path)

    # --- latency targets (cpu + cuda) -------------------------------------
    lat = measure_latency_targets(model_fp32, input_length=int(rec["input_length"]))
    rec.update(lat)
    print(f"    latency: {lat}")

    # --- scaling benchmark -----------------------------------------------
    try:
        scaling = measure_latency_scaling(
            model_fp32, input_lengths=scaling_lengths,
            device=scaling_device, n_iters=100,
        )
        rec["latency_scaling"] = {str(k): v for k, v in scaling.items()}
        print(f"    scaling ({scaling_device}): {scaling}")
    except Exception as e:
        print(f"    [warn] scaling failed: {e}")

    # --- quantisation size -----------------------------------------------
    model_for_quant = rebuild_model(rec, num_classes=num_classes)
    load_checkpoint_into(model_for_quant, ckpt_path)
    quant_size = measure_quantisation_size(model_for_quant)
    rec.update(quant_size)
    print(f"    quant size: {quant_size}")

    # --- DeltaAP (optional, slow) -----------------------------------------
    if with_deltaap:
        if task == "segmentation":
            print("    [warn] DeltaAP skipped for segmentation runs")
            rec["embed/DeltaAP_quant@0.5"] = None
        elif data_dir is None:
            print("    [warn] --with-deltaap requires --data-dir; skipping")
        else:
            try:
                model_int8 = quantize_dynamic_pytorch(model_for_quant).quantised_model
                delta = measure_deltaap(model_fp32, model_int8, rec, data_dir)
                rec.update(delta)
                print(f"    deltaAP: {delta}")
            except Exception as e:
                print(f"    [warn] DeltaAP failed: {e}")

    with open(json_path, "w") as f:
        json.dump(rec, f, indent=2)
    dt = time.time() - t0
    print(f"  Done in {dt:.1f}s -- {json_path.name}")
    return True


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", type=str, required=True,
                   help="Directory of training-side JSON files to enrich.")
    p.add_argument("--output-dir", type=str, required=True,
                   help="Directory holding {run_tag}_best.pth checkpoints.")
    p.add_argument("--data-dir", type=str, default="datasets/processed/yolo-v3/v1",
                   help="YOLO dataset root (only needed with --with-deltaap).")
    p.add_argument("--with-deltaap", action="store_true",
                   help="Also compute FP32 vs INT8 mAP@0.5 drop. Slow.")
    p.add_argument("--scaling-device", choices=["cpu", "cuda"], default="cpu",
                   help="Device for the input-length scaling sweep (default: cpu).")
    p.add_argument("--scaling-lengths", type=str,
                   default="4096,8192,16384,32768",
                   help="Comma-separated input lengths for scaling_benchmark.")
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip JSONs that already contain latency_scaling + embed/size_ratio.")
    p.add_argument("--pattern", type=str, default="*.json",
                   help="Glob pattern under --runs-dir (default '*.json').")
    return p


def main(argv=None) -> int:
    args = _build_parser().parse_args(list(argv) if argv else None)
    runs_dir = pathlib.Path(args.runs_dir)
    out_dir = pathlib.Path(args.output_dir)
    data_dir = pathlib.Path(args.data_dir)
    lengths = tuple(int(x) for x in args.scaling_lengths.split(",") if x.strip())

    if not runs_dir.exists():
        print(f"Missing runs dir: {runs_dir}")
        return 1

    jsons = sorted(runs_dir.glob(args.pattern))
    if not jsons:
        print(f"No JSONs under {runs_dir} matching {args.pattern!r}")
        return 1

    n_ok, n_fail = 0, 0
    for j in jsons:
        ok = postprocess_run(
            j, out_dir,
            data_dir=data_dir,
            with_deltaap=args.with_deltaap,
            scaling_lengths=lengths,
            scaling_device=args.scaling_device,
            skip_existing=args.skip_existing,
        )
        if ok:
            n_ok += 1
        else:
            n_fail += 1
    print(f"\nPostprocess summary: ok={n_ok} fail={n_fail}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
