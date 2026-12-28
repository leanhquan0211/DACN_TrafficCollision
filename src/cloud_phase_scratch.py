"""Preserve completed smoke scratch before the unchanged worker starts a new phase."""
from __future__ import annotations
from pathlib import Path


def preserve_smoke_scratch(source, destination):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    source, destination = Path(source).resolve(), Path(destination).resolve()
    root = Path('/tmp').resolve()
    if not source.is_relative_to(root) or not destination.is_relative_to(root) or source.parent != destination.parent or source == destination:
        raise ValueError('Only distinct sibling scratch paths inside Kaggle/tmp allowed')
    if source.name != 'linear_spatial_inference' or destination.name != 'linear_spatial_inference_smoke_preserved':
        raise ValueError('Unexpected task scratch namespace')
    if not source.is_dir() or destination.exists():
        raise FileExistsError('Preserve prior phase, never delete/replace it')
    source.rename(destination)
    return dict(source=str(source), preserved=str(destination), deleted=False)
