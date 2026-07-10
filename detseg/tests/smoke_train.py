"""End-to-end smoke test: train FCN+YoloHead1D for a few epochs.

No W&B integration — stdout only. The goal is to validate that the entire
pipeline (dataset -> model -> loss -> backward -> decode -> mAP) is wired
correctly and that the loss decreases on real data.

Usage:
    python -m detseg.tests.smoke_train [--epochs 5] [--batch-size 16]
"""

from __future__ import annotations

import argparse
import time

import torch
from torch.utils.data import DataLoader

from detseg.data import YoloSignalDataset, yolo_collate
from detseg.losses import Yolo1DLoss
from detseg.metrics import compute_map1d, decode_predictions
from detseg.models import build_detector


def predictions_and_gts(model, loader, num_classes, device, input_length, score_thresh=0.3):
    model.train(False)
    preds_all, gts_all = [], []
    with torch.no_grad():
        for signals, targets in loader:
            signals = signals.to(device)
            logits = model(signals)
            preds = decode_predictions(
                logits, input_length=input_length, stride=model.stride,
                num_classes=num_classes, score_thresh=score_thresh,
            )
            preds_all.extend(preds)
            for tgt in targets:
                if tgt.numel() == 0:
                    gts_all.append([])
                else:
                    rows = []
                    for r in tgt:
                        cid = int(r[0].item())
                        cn = float(r[1].item())
                        wn = float(r[2].item())
                        l = (cn - wn / 2) * input_length
                        r2 = (cn + wn / 2) * input_length
                        rows.append((cid, l, r2))
                    gts_all.append(rows)
    return preds_all, gts_all


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", type=str, default="fcn1d",
                        choices=["fcn1d", "resnet1d", "inception1d", "tcn1d"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--data-dir", type=str, default="data/yolo/canonical/yolo_dataset_v3")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--final-stride", type=int, default=32)
    parser.add_argument("--score-thresh", type=float, default=0.2)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")

    train_set = YoloSignalDataset(
        f"{args.data_dir}/train", augment=True, aug_seed=args.seed
    )
    val_set = YoloSignalDataset(f"{args.data_dir}/val", augment=False)
    print(f"train={len(train_set)}  val={len(val_set)}")

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=yolo_collate, drop_last=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=yolo_collate,
    )

    input_length = train_set[0][0].shape[-1]
    num_classes = 3

    # ResNet1D has an intrinsic stride of 32 (from its conv strides), the
    # other backbones use a parameter-free `final_stride` reducer.
    backbone_kwargs = {} if args.backbone == "resnet1d" else {"final_stride": args.final_stride}
    model = build_detector(args.backbone, num_classes=num_classes, **backbone_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model: {args.backbone} detector | params={n_params:,} | stride={model.stride}")

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = Yolo1DLoss(num_classes=num_classes, pos_weight=50.0)

    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        run_loss = 0.0
        run_obj = 0.0
        run_cls = 0.0
        run_box = 0.0
        n_batches = 0
        for signals, targets in train_loader:
            signals = signals.to(device)
            logits = model(signals)
            total, parts = loss_fn(
                logits, targets, input_length=input_length, stride=model.stride,
            )
            optim.zero_grad()
            total.backward()
            optim.step()
            run_loss += parts["loss/total"]
            run_obj += parts["loss/obj"]
            run_cls += parts["loss/cls"]
            run_box += parts["loss/box"]
            n_batches += 1
        train_loss = run_loss / max(n_batches, 1)
        train_obj = run_obj / max(n_batches, 1)
        train_cls = run_cls / max(n_batches, 1)
        train_box = run_box / max(n_batches, 1)

        # Validation
        preds, gts = predictions_and_gts(
            model, val_loader, num_classes, device, input_length, args.score_thresh,
        )
        m = compute_map1d(preds, gts, num_classes=num_classes, iou_thresholds=(0.3, 0.5))
        n_pred = sum(len(p) for p in preds)
        n_gt = sum(len(g) for g in gts)

        dt = time.time() - t0
        print(
            f"epoch {epoch + 1}/{args.epochs}  loss={train_loss:.4f}  "
            f"obj={train_obj:.4f}  cls={train_cls:.4f}  box={train_box:.4f}  "
            f"val_mAP@0.3={m['mAP@0.3']:.3f}  val_mAP@0.5={m['mAP@0.5']:.3f}  "
            f"n_pred={n_pred} n_gt={n_gt}  time={dt:.1f}s"
        )

    print("\nSmoke test finished.")


if __name__ == "__main__":
    main()
