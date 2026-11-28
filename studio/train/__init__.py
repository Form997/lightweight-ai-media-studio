"""Clean-room scratch training, evaluation, and version registration pipeline."""

from studio.train.evaluate_and_register import (
    evaluate_and_register,
    promote_version_to_active,
)
from studio.train.train_from_scratch import (
    DEFAULT_MODULE_ORDER,
    ScratchTrainingConfig,
    run_scratch_training,
    verify_processed_dataset,
)

__all__ = [
    "DEFAULT_MODULE_ORDER",
    "ScratchTrainingConfig",
    "evaluate_and_register",
    "promote_version_to_active",
    "run_scratch_training",
    "verify_processed_dataset",
]
