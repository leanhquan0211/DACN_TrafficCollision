"""Explicit camera-safe E4 run identities; superseded preparations stay immutable."""
from pathlib import Path
import os

ROOT=Path(__file__).resolve().parents[1]
PLAN=ROOT/'outputs/data_audits/v046_e4_camera_safe_data_plan'
EXTRACT=ROOT/'outputs/system_evidence/v040_e4_shared_extraction'
TEMPORAL_VERSION='v004_e4_camera_safe_temporal'
TEMPORAL_RELEASE=ROOT/'data/processed'/TEMPORAL_VERSION
CONTROL_VERSION='v007_e3_camera_safe_control'
E4A_VERSION='v006_e4a_camera_safe_scaling'
CONTEXT_PREPARATION=ROOT/'outputs/system_evidence/v050_e4_runtime_context_preparation'
CONTEXT_CACHE=ROOT/'outputs/system_evidence/v051_e4_locked_runtime_cache'
VALIDATION=ROOT/'outputs/shared_evaluations/v052_e4_locked_context_validation'
FINAL=ROOT/'outputs/shared_evaluations/v053_e4_locked_context_final'
B0_RELEASE=ROOT/'data/processed/v005_e4_b0_camera_safe_pool'
B0_PREFLIGHT=ROOT/'outputs/system_evidence/v049_e4_b0_camera_safe_preparation'
B0_STAGE=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/b0_training_camera_safe'
B0_VERSIONS=dict(control='v014_e4_clean_control',hardneg='v016_e4_hardneg_serial_recovery')
