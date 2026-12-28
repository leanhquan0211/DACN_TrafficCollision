"""User policy from 2026-12-07: new fitting/resume runs are Kaggle-only."""
import os
from pathlib import Path


def require_kaggle_compute():
    """Bulk decode, embedding extraction, fitting and inference stay off laptop."""
    if (os.name != 'posix' or not os.environ.get('KAGGLE_KERNEL_RUN_TYPE')
            or not Path('/kaggle/input').is_dir() or not Path('/kaggle/working').is_dir()):
        raise RuntimeError('KAGGLE_ONLY_COMPUTE: bulk research computation is forbidden on the laptop.')


def require_kaggle_training():
    """Fail before data/output mutation; inference and schema checks stay usable."""
    if (os.name != 'posix' or not os.environ.get('KAGGLE_KERNEL_RUN_TYPE')
            or not Path('/kaggle/input').is_dir() or not Path('/kaggle/working').is_dir()):
        raise RuntimeError('KAGGLE_ONLY_TRAINING: user directive 2026-12-07 forbids '
                           'new local training/resume. Use a verified free Kaggle session.')
