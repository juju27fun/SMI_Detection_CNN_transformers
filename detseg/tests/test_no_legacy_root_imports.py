from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SEARCH_ROOTS = (ROOT / "detseg", ROOT / "scripts")
FORBIDDEN = (
    "from generate_yolo_dataset import",
    "import generate_yolo_dataset",
)


def test_no_python_imports_from_root_dataset_generator():
    offenders = []
    for root in SEARCH_ROOTS:
        for path in root.rglob("*.py"):
            if path.name == "test_no_legacy_root_imports.py":
                continue
            text = path.read_text(encoding="utf-8")
            for needle in FORBIDDEN:
                if needle in text:
                    offenders.append(str(path.relative_to(ROOT)))
                    break
    assert offenders == []
