# P1 detection and segmentation contract

- If `../workspace-repos.lock` exists, read `../AGENTS.md` first; Git roots do
  not inherit parent instructions.
- Put reusable code in `detseg/`. Import installed `p0`; never import scripts,
  inject paths, restore compatibility symlinks, or create a local environment.
- Consume registered datasets; new dataset generation and provenance belong to
  `particles2SNR-pipeline`. From the workspace root, write manifested runs under
  `artifacts/SMI_Detection_CNN_transformers/<task>/<run-id>/` and caches in
  `.cache/`.
- For specialized work, read the matching `.agents/skills/*/SKILL.md`.
- Verify from the workspace root with
  `.venv/bin/python -m pytest -q SMI_Detection_CNN_transformers/detseg/tests`
  plus narrow tests. Read the root pfcalcul runbook before remote execution.
