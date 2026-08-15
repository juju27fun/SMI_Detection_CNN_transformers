from detseg.metrics.collar_f1 import compute_collar_f1, report_collar_f1_tight_loose
from detseg.metrics.decode import (
    DenseYoloBatch,
    SelectedYoloProposal,
    decode_dense_predictions,
    decode_predictions,
    iou_1d,
    nms_1d,
    select_dense_predictions,
)
from detseg.metrics.decode_detr import decode_detr_predictions
from detseg.metrics.decode_fcos import decode_fcos_predictions
from detseg.metrics.map1d import (
    compute_map1d,
    compute_map1d_coco,
    compute_prf_at_threshold,
    pick_best_f1_threshold,
)
from detseg.metrics.mask_to_intervals import mask_to_intervals
from detseg.metrics.pr_curves import (
    compute_confusion_at_threshold,
    compute_pr_curves_per_class,
)
from detseg.metrics.ood import (
    compute_ood_metrics,
    compute_ood_scores_detection,
    compute_ood_scores_segmentation,
    evaluate_ood,
)
from detseg.metrics.scale_analysis import (
    ap_by_density_quartile,  # deprecated alias, kept for back-compat
    ap_by_density_tercile,
    ap_by_duration_quartile,
    collect_scale_metrics,
)
from detseg.metrics.window_length import ap_vs_window_length
from detseg.metrics.seg_metrics import compute_seg_metrics
from detseg.metrics.tide import (
    PredRecord,
    classify_predictions,
    compute_tide,
    compute_tide_dap,
    summarize_tide,
)

__all__ = [
    "decode_predictions",
    "decode_dense_predictions",
    "select_dense_predictions",
    "DenseYoloBatch",
    "SelectedYoloProposal",
    "decode_detr_predictions",
    "decode_fcos_predictions",
    "nms_1d",
    "iou_1d",
    "compute_map1d",
    "compute_map1d_coco",
    "compute_prf_at_threshold",
    "pick_best_f1_threshold",
    "compute_collar_f1",
    "report_collar_f1_tight_loose",
    "ap_by_density_quartile",
    "ap_by_density_tercile",
    "ap_by_duration_quartile",
    "ap_vs_window_length",
    "collect_scale_metrics",
    "compute_seg_metrics",
    "mask_to_intervals",
    "compute_confusion_at_threshold",
    "compute_pr_curves_per_class",
    "compute_ood_scores_detection",
    "compute_ood_scores_segmentation",
    "compute_ood_metrics",
    "evaluate_ood",
    "PredRecord",
    "classify_predictions",
    "compute_tide",
    "compute_tide_dap",
    "summarize_tide",
]
