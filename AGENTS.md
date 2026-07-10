# SMI Detection CNN Transformers agent context

- Treat this as an independent nested Git repository and obey the parent
  workspace `AGENTS.md`.
- Reusable detection and segmentation code belongs in `detseg/`; do not import
  implementation from script files or inject repository paths into `sys.path`.
- `p0` is an installed workspace dependency for shared backbones and profilers.
- Resolve datasets through the workspace registry; never restore `data/`,
  `outputs/`, compatibility symlinks, or a project-local environment.
- Write runs under `artifacts/SMI_Detection_CNN_transformers/<run-id>/` and keep
  W&B/Hugging Face caches under the workspace `.cache/`.
- Run `.venv/bin/python -m pytest -q SMI_Detection_CNN_transformers/detseg/tests`
  from the workspace root, plus the narrow test for changed source.
- Follow the workspace pfcalcul runbook before any remote execution.
