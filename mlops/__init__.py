"""
MLOps Module for APSUDF Civic Utilities Forecasting & Municipal Operations.
Contains dedicated subpackages for:
- Model Training & Serialization (trainer.py)
- Time-Series Expanding-Window Validation & Metrics DB Persistence (validation.py)
- Model Versioning, Manifest Discovery, and Dynamic Zero-Retraining Rollback (versioning.py)
- Continuous Automated Retraining Pipeline (pipeline.py)
- Statistical Kolmogorov-Smirnov Drift Detection (drift.py)
- Experiment Tracking & Artifact Logging (tracker.py)
"""

from mlops.versioning import ModelVersionManager, model_version_manager
from mlops.trainer import ModelTrainer, model_trainer
from mlops.validation import ModelValidator, model_validator
from mlops.pipeline import RetrainingPipeline, retraining_pipeline
from mlops.drift import DriftDetector, drift_detector
from mlops.tracker import MLOpsTracker

__all__ = [
    "ModelVersionManager",
    "model_version_manager",
    "ModelTrainer",
    "model_trainer",
    "ModelValidator",
    "model_validator",
    "RetrainingPipeline",
    "retraining_pipeline",
    "DriftDetector",
    "drift_detector",
    "MLOpsTracker",
]
