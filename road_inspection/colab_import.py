"""Unpack ``colab_results.zip`` (made by colab/train_colab.ipynb) into the project.

    models/*          -> <project>/models/
    runs/<run>/...    -> <project>/runs/seg/<run>/...
    train_info.json   -> merged into <project>/results/train_info.json
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path, PurePosixPath


def _target(name: str, root: Path) -> Path | None:
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"Unsafe path in zip: {name}")
    if p.parts[0] == "models" and len(p.parts) == 2:
        return root / "models" / p.parts[1]
    if p.parts[0] == "runs" and len(p.parts) >= 2:
        return root / "runs" / "seg" / Path(*p.parts[1:])
    return None


def import_colab_results(zip_path: Path, project_root: Path) -> dict:
    zip_path, root = Path(zip_path), Path(project_root)
    with zipfile.ZipFile(zip_path) as z:
        members = [m for m in z.infolist() if not m.is_dir()]
        plan = [(m, _target(m.filename, root)) for m in members]  # validates every path before writing
        has_info = any(m.filename == "train_info.json" for m in members)
        if not has_info and not any(t for _, t in plan):
            raise ValueError("No models/, runs/ or train_info.json in this zip — is it colab_results.zip?")
        models = []
        for m, target in plan:
            if target is None:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(m))
            if target.parent == root / "models":
                models.append(target.name)
        if has_info:
            info_path = root / "results" / "train_info.json"
            info_path.parent.mkdir(parents=True, exist_ok=True)
            info = json.loads(info_path.read_text()) if info_path.exists() else {}
            info.update(json.loads(z.read("train_info.json")))
            info_path.write_text(json.dumps(info, indent=2))
    return {"models": models, "train_info": has_info}
