---
name: detseg-plotting
description: Use for P1 publication figures in detseg/plotting.py, PDF generation, palettes, canvas sizes, Pareto plots, heatmaps, real-time-factor figures, and plotting validation.
---

# Detseg Plotting

Use this skill when editing `detseg/plotting.py` or generated paper figures.

## Output Rules

- Emit vector PDFs only for paper figures.
- Use `_emit_pdf(fig, figures_dir, "name.pdf")` or the extended signature if W&B mirroring is needed.
- Do not create PNG/JPG siblings for paper figures.
- Use fixed canvas sizes and explicit `subplots_adjust`.
- Do not call `tight_layout()` or `constrained_layout()`.
- Do not use `ax.set_title()`; titles belong in captions.

## Canonical Figures

- `error_rate_latency.pdf`: `1 - mAP@0.5` vs median latency, log-log, Pareto front, badges, side key.
- `accuracy_size_grid.pdf`: `mAP@0.5` vs model size, small multiples by task.
- `real_time_factor.pdf`: latency divided by signal-window duration, horizontal bars, budget line at `RTF = 1`.
- `accuracy_vs_length.pdf`: `mAP@0.5` vs input length; requires a length sweep for full curves.

## Style

- Use `MODEL_COLORS`, `MODEL_MARKERS`, and `MODEL_LINESTYLES` for model encodings.
- Use `TASK_COLORS` for task-level encodings.
- Use color, marker, and linestyle together for categorical line/scatter plots.
- Use perceptual sequential colormaps such as `YlGnBu` or `Blues`.
- Never use `jet`, `hsv`, or hardcoded one-off colors.

## Text And Layout

- Minimum text size is 7 pt at print size.
- Axis labels include units such as `Latency (ms)`, `Model size (MB)`, `Input length (samples)`, or `Real-time factor`.
- Legends should sit outside the data area or use a semi-transparent background.
- Long model labels should use horizontal bars or side keys instead of overlapping ticks.

## Validation

- Regenerate the affected PDF.
- Confirm output path under `detseg_output_combined/figures/` or the requested figures directory.
- Confirm the PDF is vector-oriented and no PNG/JPG sibling was created.
- For figure data issues, inspect run JSONs and `summary.csv` before changing plot code.
