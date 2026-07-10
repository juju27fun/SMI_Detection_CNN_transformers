# P1 - Detection and Segmentation

P1 contains the supervised 1D event detection and segmentation work.

The current organization separates source code, datasets, outputs, and legacy
artifacts so that paper-facing results can be found without scanning historical
experiment folders.

## Main folders

- `detseg/`: Python package for detection, segmentation, metrics, losses, and model families.
- `scripts/`: entry-point scripts grouped by purpose.
- `docs/`: project documentation, dataset policy, method notes, and experiment registries.
- `data/yolo/`: YOLO-style datasets grouped by trust status and task shape.
- `outputs/`: experiment outputs grouped by task.
- `outputs/legacy/` and `data/yolo/legacy/`: historical artifacts kept for traceability.

## Canonical references

Use `docs/CANONICAL_ARTIFACTS.md` before reporting any number in a paper table.
Use `docs/LEGACY_ARTIFACTS.md` before reusing historical datasets or runs.

Selected compatibility symlinks are kept at former root paths for old commands
and notebooks, but dataset aliases are not kept at the repository root. See
`docs/COMPATIBILITY_ALIASES.md` for the alias registry. New code, docs, and
reports should prefer canonical paths under `data/`, `outputs/`, `docs/`, and
`scripts/`; repo code should import reusable helpers from `detseg`, not from
root-level script aliases.

For local setup and validation commands, see `docs/ENVIRONMENT.md`.
