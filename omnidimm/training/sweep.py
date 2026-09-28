# Copyright 2026 EPFL VILAB
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""
Utilities for distributed Optuna hyperparameter optimization.

This module provides functions to:
1. Create/load Optuna studies for distributed optimization
2. Sample hyperparameters from Optuna trials
3. Create objective functions for training with hyperparameter suggestions
4. Handle trial pruning based on intermediate results
"""

import os
from typing import Any, Callable, Dict, Optional

import optuna
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from optuna.trial import Trial, TrialState


def create_study_from_config(
    sweep_cfg: DictConfig,
    storage: Optional[str] = None,
) -> optuna.Study:
    """
    Create or load an Optuna study from configuration.

    Args:
        sweep_cfg: Sweep configuration containing study settings
        storage: Database URL for distributed optimization. If None, uses in-memory storage.
                Example: "mysql://user:password@host/dbname" or "sqlite:///optuna_study.db"

    Returns:
        Optuna study object
    """
    study_cfg = sweep_cfg.study

    # Use storage from config if not provided
    if storage is None:
        storage = study_cfg.get("storage", None)

    # Create sampler
    sampler = None
    if "sampler" in study_cfg and study_cfg.sampler is not None:
        sampler_cfg = OmegaConf.to_container(study_cfg.sampler, resolve=True)
        sampler_class = sampler_cfg.pop("_target_")
        # Import the sampler class
        module_path, class_name = sampler_class.rsplit(".", 1)
        module = __import__(module_path, fromlist=[class_name])
        sampler_cls = getattr(module, class_name)
        sampler = sampler_cls(**sampler_cfg)

    # Create pruner
    pruner = None
    if "pruner" in study_cfg and study_cfg.pruner is not None:
        pruner_cfg = OmegaConf.to_container(study_cfg.pruner, resolve=True)
        pruner_class = pruner_cfg.pop("_target_")
        # Import the pruner class
        module_path, class_name = pruner_class.rsplit(".", 1)
        module = __import__(module_path, fromlist=[class_name])
        pruner_cls = getattr(module, class_name)
        pruner = pruner_cls(**pruner_cfg)

    # Create or load study
    study = optuna.create_study(
        study_name=study_cfg.study_name,
        storage=storage,
        direction=study_cfg.direction,
        load_if_exists=study_cfg.load_if_exists,
        sampler=sampler,
        pruner=pruner,
    )

    logger.info(f"Created/loaded study: {study_cfg.study_name}")
    if storage:
        logger.info(f"Using storage: {storage}")

    return study


def suggest_hyperparameters(
    trial: Trial,
    search_space: DictConfig,
) -> Dict[str, Any]:
    """
    Suggest hyperparameters from the search space using Optuna trial.

    Args:
        trial: Optuna trial object
        search_space: Search space configuration

    Returns:
        Dictionary of suggested hyperparameters
    """
    suggestions = {}

    for param_name, param_config in search_space.items():
        param_type = param_config["type"]

        if param_type == "categorical":
            suggestions[param_name] = trial.suggest_categorical(param_name, param_config["choices"])
        elif param_type == "float":
            suggestions[param_name] = trial.suggest_float(
                param_name,
                param_config["low"],
                param_config["high"],
                log=param_config.get("log", False),
                step=param_config.get("step", None),
            )
        elif param_type == "int":
            suggestions[param_name] = trial.suggest_int(
                param_name,
                param_config["low"],
                param_config["high"],
                log=param_config.get("log", False),
                step=param_config.get("step", 1),
            )
        else:
            raise ValueError(f"Unknown parameter type: {param_type}")

    return suggestions


def apply_hyperparameters_to_config(
    cfg: DictConfig,
    hyperparameters: Dict[str, Any],
) -> DictConfig:
    """
    Apply suggested hyperparameters to the configuration.

    Handles nested parameters using dot notation (e.g., "optimizer.base_lr").

    Args:
        cfg: Base configuration
        hyperparameters: Dictionary of hyperparameter names and values

    Returns:
        Updated configuration
    """

    for param_name, param_value in hyperparameters.items():
        # Handle nested parameters (e.g., "optimizer.base_lr")
        keys = param_name.split(".")

        # Navigate to the parent of the target parameter
        current = cfg
        for key in keys[:-1]:
            # Handle array indices (e.g., "betas.0")
            if key.isdigit():
                current = current[int(key)]
            else:
                if key not in current:
                    current[key] = {}
                current = current[key]

        # Set the final value
        final_key = keys[-1]
        if final_key.isdigit():
            current[int(final_key)] = param_value
        else:
            current[final_key] = param_value

    return cfg


def create_objective_function(
    base_cfg: DictConfig,
    sweep_cfg: DictConfig,
    train_function: Callable,
) -> Callable[[Trial], float]:
    """
    Create an objective function for Optuna optimization.

    Args:
        base_cfg: Base configuration (will be modified with trial suggestions)
        sweep_cfg: Sweep configuration
        train_function: Function that trains the model and returns the metric value.
                       Signature: train_function(cfg, trial) -> float

    Returns:
        Objective function for Optuna
    """

    def objective(single_trial: Trial | None) -> float:
        log_info = single_trial is not None
        trial = optuna.integration.TorchDistributedTrial(single_trial)

        # Suggest hyperparameters
        hyperparameters = suggest_hyperparameters(trial, sweep_cfg.search_space)

        # Log suggested hyperparameters
        if log_info:
            logger.info(f"Trial {trial.number} hyperparameters:")
            for name, value in hyperparameters.items():
                logger.info(f"  {name}: {value}")

        # Apply suggested hyperparameters
        # We need to manually update nested keys because OmegaConf.merge doesn't handle "a.b" keys by splitting them
        # if the "a" key already exists as a DictConfig.
        # Instead, we use apply_hyperparameters_to_config helper or OmegaConf.update

        # Make a copy first so we don't mutate base_cfg in place for other trials (though merge does a copy)
        # But base_cfg is passed by reference.
        trial_cfg = base_cfg.copy()

        # Use our helper to apply "dotted" keys properly
        trial_cfg = apply_hyperparameters_to_config(trial_cfg, hyperparameters)

        # Apply fixed overrides similarly if they have dots
        if "fixed_overrides" in sweep_cfg:
            trial_cfg = apply_hyperparameters_to_config(trial_cfg, sweep_cfg.fixed_overrides)

        OmegaConf.resolve(trial_cfg)

        # Run training
        try:
            metric_value = train_function(trial_cfg, trial)
        except optuna.TrialPruned:
            logger.info("pruning")
            raise optuna.exceptions.TrialPruned()

        return metric_value

    return objective


class OptunaCallback:
    """
    Callback for reporting intermediate values and handling pruning during training.

    Usage in trainer:
        callback = OptunaCallback(trial, metric_name="val_loss")
        # After each evaluation:
        callback.report(epoch, val_loss)
    """

    def __init__(
        self,
        trial: Optional[Trial],
        metric_name: str = "val_loss",
        report_frequency: int = 1,
    ):
        """
        Args:
            trial: Optuna trial object (None if not running a sweep)
            metric_name: Name of the metric to report
            report_frequency: Report every N calls to report()
        """
        self.trial = trial
        self.metric_name = metric_name
        self.report_frequency = report_frequency
        self.step_count = 0

    def report(self, step: int, metric_value: float) -> bool:
        """
        Report intermediate value and check for pruning.

        Args:
            step: Current step (e.g., epoch number)
            metric_value: Value of the metric to report

        Returns:
            True if trial should be pruned, False otherwise
        """
        self.step_count += 1

        # Only report at specified frequency
        if self.step_count % self.report_frequency != 0:
            return False

        # Report value
        self.trial.report(float(metric_value), step)

        # Check if trial should be pruned
        if self.trial.should_prune():
            logger.info(f"Trial {self.trial.number} pruned at step {step}")
            return True

        return False


def log_best_trial(study: optuna.Study):
    """
    Log information about the best trial.

    Args:
        study: Completed Optuna study
    """
    logger.info("=" * 80)
    logger.info("Optimization completed!")
    logger.info(f"Number of finished trials: {len(study.trials)}")

    # Get best trial
    try:
        best_trial = study.best_trial
        logger.info(f"\nBest trial: {best_trial.number}")
        logger.info(f"  Value: {best_trial.value}")
        logger.info("  Params:")
        for key, value in best_trial.params.items():
            logger.info(f"    {key}: {value}")
    except ValueError:
        logger.warning("No completed trials found")

    # Get trial statistics
    pruned_trials = [t for t in study.trials if t.state == TrialState.PRUNED]
    complete_trials = [t for t in study.trials if t.state == TrialState.COMPLETE]
    failed_trials = [t for t in study.trials if t.state == TrialState.FAIL]

    logger.info(f"\nTrial statistics:")
    logger.info(f"  Complete: {len(complete_trials)}")
    logger.info(f"  Pruned: {len(pruned_trials)}")
    logger.info(f"  Failed: {len(failed_trials)}")
    logger.info("=" * 80)


def save_best_config(study: optuna.Study, base_cfg: DictConfig, output_path: str):
    """
    Save the best configuration to a YAML file.

    Args:
        study: Completed Optuna study
        base_cfg: Base configuration
        output_path: Path to save the best configuration
    """
    try:
        best_trial = study.best_trial
        best_cfg = apply_hyperparameters_to_config(base_cfg, best_trial.params)

        best_cfg = OmegaConf.create(OmegaConf.to_container(best_cfg, resolve=True))

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as f:
            OmegaConf.save(best_cfg, f)

        logger.info(f"Best configuration saved to: {output_path}")
    except ValueError:
        logger.warning("No completed trials found, cannot save best config")
