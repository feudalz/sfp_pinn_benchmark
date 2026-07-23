from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures, StandardScaler

from .ane_benchmark import (
    COHORT_COUNT,
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    analytical_constant_heat_temperature,
    build_physics_features,
    heat_removal_coefficients,
)
from .ane_config import AneTrainingConfig


def require_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is required for ANE PINN experiments. Install with `pip install -e .[pinn]`.") from exc
    return torch


def _target_transformer() -> Pipeline:
    return Pipeline(
        [
            ("log", FunctionTransformer(np.log1p, inverse_func=np.expm1, validate=False)),
            ("scale", StandardScaler()),
        ]
    )


class PowerLawEngineeringBaseline:
    def __init__(self) -> None:
        self.decay_model = LinearRegression()

    @staticmethod
    def _decay_features(features: pd.DataFrame) -> np.ndarray:
        values = []
        for cohort in range(1, COHORT_COUNT + 1):
            fraction = np.maximum(features[f"cohort_{cohort}_fraction"].to_numpy(float), 1e-8)
            count = fraction * features["assemblies_in_pool"].to_numpy(float)
            burnup = features[f"cohort_{cohort}_burnup_gwd_mtu"].to_numpy(float)
            enrichment = features[f"cohort_{cohort}_enrichment_wt_pct"].to_numpy(float)
            cooling = features[f"cohort_{cohort}_cooling_time_days"].to_numpy(float)
            values.append(np.column_stack([np.log(count), np.log(burnup), enrichment, np.log(cooling)]))
        return np.stack(values, axis=1)

    def fit(self, features: pd.DataFrame, targets: pd.DataFrame, **_: object) -> "PowerLawEngineeringBaseline":
        cohort_features = self._decay_features(features)
        expanded_x = cohort_features.reshape(-1, cohort_features.shape[-1])
        total_q_w = targets["decay_heat_kw"].to_numpy(float) * 1000.0
        cohort_weights = np.stack(
            [features[f"cohort_{index}_fraction"].to_numpy(float) for index in range(1, COHORT_COUNT + 1)],
            axis=1,
        )
        approximate_cohort_q = np.maximum(total_q_w[:, None] * cohort_weights, 1e-6)
        self.decay_model.fit(expanded_x, np.log(approximate_cohort_q).reshape(-1))
        return self

    def _predict_decay_heat_kw(self, features: pd.DataFrame) -> np.ndarray:
        cohort_features = self._decay_features(features)
        log_q = self.decay_model.predict(cohort_features.reshape(-1, cohort_features.shape[-1]))
        return np.exp(log_q).reshape(features.shape[0], COHORT_COUNT).sum(axis=1) / 1000.0

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        q = self._predict_decay_heat_kw(features)
        active, passive, total = heat_removal_coefficients(features)
        equilibrium = (
            q
            + active * features["inlet_temp_c"].to_numpy(float)
            + passive * features["ambient_temp_c"].to_numpy(float)
        ) / total
        nominal = features.copy()
        nominal["cooling_availability"] = 1.0
        n_active, n_passive, n_total = heat_removal_coefficients(nominal)
        initial = (
            q
            + n_active * features["inlet_temp_c"].to_numpy(float)
            + n_passive * features["ambient_temp_c"].to_numpy(float)
        ) / n_total
        capacity = features["pool_volume_m3"].to_numpy(float) * 997.0 * 4.186
        t6 = analytical_constant_heat_temperature(initial, equilibrium, total, capacity, 6 * 3600.0)
        t24 = analytical_constant_heat_temperature(initial, equilibrium, total, capacity, 24 * 3600.0)
        t48 = analytical_constant_heat_temperature(initial, equilibrium, total, capacity, 48 * 3600.0)
        peak = np.maximum.reduce([initial, t6, t24, t48])
        return np.column_stack([q, equilibrium, t6, t24, peak])


class EnsembleRegressor:
    def __init__(self, factory, ensemble_size: int, random_seed: int) -> None:
        self.factory = factory
        self.ensemble_size = ensemble_size
        self.random_seed = random_seed
        self.members: list[object] = []

    def fit(self, features: pd.DataFrame, targets: pd.DataFrame, **_: object) -> "EnsembleRegressor":
        self.members = []
        for member in range(self.ensemble_size):
            estimator = self.factory(self.random_seed + member)
            estimator.fit(features, targets)
            self.members.append(estimator)
        return self

    def predict_with_uncertainty(self, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        predictions = np.stack([member.predict(features) for member in self.members])
        uncertainty = predictions.std(axis=0, ddof=1) if len(self.members) > 1 else np.zeros_like(predictions[0])
        return predictions.mean(axis=0), uncertainty

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return self.predict_with_uncertainty(features)[0]


class DecayResidualHybrid:
    def __init__(self, base_model: object, engineering_model: PowerLawEngineeringBaseline, random_seed: int) -> None:
        self.base_model = base_model
        self.engineering_model = engineering_model
        self.random_seed = random_seed
        self.residual_model = RandomForestRegressor(
            n_estimators=180,
            max_depth=12,
            min_samples_leaf=6,
            n_jobs=-1,
            random_state=random_seed,
        )

    def _features(self, features: pd.DataFrame, base: np.ndarray) -> pd.DataFrame:
        result = build_physics_features(features).reset_index(drop=True)
        result["base_decay_heat_kw"] = base[:, 0]
        result["engineering_decay_heat_kw"] = self.engineering_model.predict(features)[:, 0]
        return result

    def fit(self, features: pd.DataFrame, targets: pd.DataFrame, **kwargs: object) -> "DecayResidualHybrid":
        rng = np.random.default_rng(self.random_seed)
        order = rng.permutation(features.shape[0])
        calibration_count = max(1, int(round(0.2 * features.shape[0])))
        calibration_index = order[:calibration_count]
        base_index = order[calibration_count:]
        if base_index.size == 0:
            base_index = calibration_index

        base_features = features.iloc[base_index].reset_index(drop=True)
        base_targets = targets.iloc[base_index].reset_index(drop=True)
        calibration_features = features.iloc[calibration_index].reset_index(drop=True)
        calibration_targets = targets.iloc[calibration_index].reset_index(drop=True)

        self.engineering_model.fit(base_features, base_targets)
        self.base_model.fit(base_features, base_targets, **kwargs)
        base_prediction = self.base_model.predict(calibration_features)
        residual = calibration_targets["decay_heat_kw"].to_numpy(float) - base_prediction[:, 0]
        self.residual_model.fit(self._features(calibration_features, base_prediction), residual)
        self.calibration_size_ = calibration_count
        return self

    def predict_with_uncertainty(self, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if hasattr(self.base_model, "predict_with_uncertainty"):
            base, uncertainty = self.base_model.predict_with_uncertainty(features)
        else:
            base = self.base_model.predict(features)
            uncertainty = np.zeros_like(base)
        correction = self.residual_model.predict(self._features(features, base))
        prediction = base.copy()
        prediction[:, 0] = np.maximum(base[:, 0] + correction, 1e-6)
        uncertainty[:, 0] = np.sqrt(uncertainty[:, 0] ** 2 + (0.15 * np.abs(correction)) ** 2)
        return prediction, uncertainty

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return self.predict_with_uncertainty(features)[0]


def _torch_physics_features(raw, feature_index: dict[str, int]):
    torch = require_torch()
    columns = [raw[:, index] for index in range(len(FEATURE_COLUMNS))]
    weighted_burnup = torch.zeros_like(raw[:, 0])
    weighted_enrichment = torch.zeros_like(raw[:, 0])
    weighted_log_cooling = torch.zeros_like(raw[:, 0])
    for cohort in range(1, COHORT_COUNT + 1):
        fraction = raw[:, feature_index[f"cohort_{cohort}_fraction"]]
        weighted_burnup += fraction * raw[:, feature_index[f"cohort_{cohort}_burnup_gwd_mtu"]]
        weighted_enrichment += fraction * raw[:, feature_index[f"cohort_{cohort}_enrichment_wt_pct"]]
        weighted_log_cooling += fraction * torch.log1p(raw[:, feature_index[f"cohort_{cohort}_cooling_time_days"]])
    flow = raw[:, feature_index["cooling_flow_kg_s"]]
    effectiveness = raw[:, feature_index["heat_exchanger_effectiveness"]]
    availability = raw[:, feature_index["cooling_availability"]]
    passive = raw[:, feature_index["passive_loss_kw_per_k"]]
    active = flow * 4.186 * effectiveness * availability
    total = active + passive
    volume = raw[:, feature_index["pool_volume_m3"]]
    engineered = [
        weighted_burnup,
        weighted_enrichment,
        weighted_log_cooling,
        active,
        total,
        volume * 997.0 * 4.186 / 1e6,
        volume * 997.0 * 4.186 / torch.clamp(total, min=1e-6) / 3600.0,
        raw[:, feature_index["inlet_temp_c"]] - raw[:, feature_index["ambient_temp_c"]],
        passive / torch.clamp(total, min=1e-6),
    ]
    return torch.stack(columns + engineered, dim=1)


def _original_targets(scaled, target_mean, target_scale):
    torch = require_torch()
    return torch.clamp(torch.expm1(scaled * target_scale + target_mean), min=1e-6)


def ane_heat_balance_loss(raw, prediction, feature_index: dict[str, int]):
    torch = require_torch()
    active = (
        raw[:, feature_index["cooling_flow_kg_s"]]
        * 4.186
        * raw[:, feature_index["heat_exchanger_effectiveness"]]
        * raw[:, feature_index["cooling_availability"]]
    )
    passive = raw[:, feature_index["passive_loss_kw_per_k"]]
    residual = (
        prediction[:, 0]
        - active * (prediction[:, 1] - raw[:, feature_index["inlet_temp_c"]])
        - passive * (prediction[:, 1] - raw[:, feature_index["ambient_temp_c"]])
    )
    return torch.mean((residual / torch.clamp(torch.abs(prediction[:, 0]), min=1.0)) ** 2)


def ane_order_loss(raw, prediction, feature_index: dict[str, int]):
    torch = require_torch()
    q = prediction[:, 0]
    flow = raw[:, feature_index["cooling_flow_kg_s"]]
    effectiveness = raw[:, feature_index["heat_exchanger_effectiveness"]]
    passive = raw[:, feature_index["passive_loss_kw_per_k"]]
    inlet = raw[:, feature_index["inlet_temp_c"]]
    ambient = raw[:, feature_index["ambient_temp_c"]]
    nominal_active = flow * 4.186 * effectiveness
    initial = (q + nominal_active * inlet + passive * ambient) / torch.clamp(nominal_active + passive, min=1e-6)
    heating = prediction[:, 1] >= initial
    between_steps = torch.where(
        heating,
        torch.relu(prediction[:, 2] - prediction[:, 3]),
        torch.relu(prediction[:, 3] - prediction[:, 2]),
    )
    initial_side = torch.where(
        heating,
        torch.relu(initial - prediction[:, 2]),
        torch.relu(prediction[:, 2] - initial),
    )
    equilibrium_side = torch.where(
        heating,
        torch.relu(prediction[:, 3] - prediction[:, 1]),
        torch.relu(prediction[:, 1] - prediction[:, 3]),
    )
    peak_consistency = torch.relu(torch.maximum(torch.maximum(initial, prediction[:, 2]), prediction[:, 3]) - prediction[:, 4])
    return torch.mean(between_steps**2 + initial_side**2 + equilibrium_side**2 + peak_consistency**2)


class AnePinnEnsembleRegressor:
    def __init__(self, config: AneTrainingConfig, random_seed: int) -> None:
        self.config = config
        self.random_seed = random_seed
        self.feature_scaler = StandardScaler()
        self.target_scaler = StandardScaler()
        self.members: list[object] = []
        self.device = None
        self.feature_index = {name: index for index, name in enumerate(FEATURE_COLUMNS)}
        self.raw_min = None
        self.raw_max = None

    def _build_network(self, input_size: int):
        torch = require_torch()
        layers = []
        current = input_size
        for hidden in self.config.hidden_layer_sizes:
            layers.extend([torch.nn.Linear(current, hidden), torch.nn.SiLU()])
            current = hidden
        layers.append(torch.nn.Linear(current, len(TARGET_COLUMNS)))
        return torch.nn.Sequential(*layers)

    def _monotonic_loss(self, model, raw, mean, scale, target_mean, target_scale):
        torch = require_torch()
        base = _original_targets(model((_torch_physics_features(raw, self.feature_index) - mean) / scale), target_mean, target_scale)
        more_cooling = raw.clone()
        higher_burnup = raw.clone()
        for cohort in range(1, COHORT_COUNT + 1):
            cooling_index = self.feature_index[f"cohort_{cohort}_cooling_time_days"]
            burnup_index = self.feature_index[f"cohort_{cohort}_burnup_gwd_mtu"]
            more_cooling[:, cooling_index] = torch.clamp(
                more_cooling[:, cooling_index] * 1.15,
                max=self.raw_max[cooling_index],
            )
            higher_burnup[:, burnup_index] = torch.clamp(
                higher_burnup[:, burnup_index] + 3.0,
                max=self.raw_max[burnup_index],
            )
        cooling = _original_targets(
            model((_torch_physics_features(more_cooling, self.feature_index) - mean) / scale), target_mean, target_scale
        )
        burnup = _original_targets(
            model((_torch_physics_features(higher_burnup, self.feature_index) - mean) / scale), target_mean, target_scale
        )
        qscale = torch.clamp(torch.abs(base[:, 0]), min=1.0)
        return torch.mean(
            (torch.relu(cooling[:, 0] - base[:, 0]) / qscale) ** 2
            + (torch.relu(base[:, 0] - burnup[:, 0]) / qscale) ** 2
        )

    def fit(
        self,
        features: pd.DataFrame,
        targets: pd.DataFrame,
        validation_features: pd.DataFrame | None = None,
        validation_targets: pd.DataFrame | None = None,
        **_: object,
    ) -> "AnePinnEnsembleRegressor":
        torch = require_torch()
        self.device = torch.device(
            "cuda" if self.config.device == "auto" and torch.cuda.is_available() else
            "cpu" if self.config.device == "auto" else self.config.device
        )
        raw = features[FEATURE_COLUMNS].to_numpy(np.float32)
        self.raw_min = torch.as_tensor(raw.min(axis=0), dtype=torch.float32, device=self.device)
        self.raw_max = torch.as_tensor(raw.max(axis=0), dtype=torch.float32, device=self.device)
        engineered = build_physics_features(features).to_numpy(float)
        x = self.feature_scaler.fit_transform(engineered).astype(np.float32)
        y = self.target_scaler.fit_transform(np.log1p(targets[TARGET_COLUMNS].to_numpy(float))).astype(np.float32)
        if validation_features is None or validation_targets is None:
            validation_features = features.tail(max(1, features.shape[0] // 10))
            validation_targets = targets.tail(validation_features.shape[0])
        val_raw = validation_features[FEATURE_COLUMNS].to_numpy(np.float32)
        val_x = self.feature_scaler.transform(build_physics_features(validation_features)).astype(np.float32)
        val_y = self.target_scaler.transform(np.log1p(validation_targets[TARGET_COLUMNS].to_numpy(float))).astype(np.float32)
        mean = torch.as_tensor(self.feature_scaler.mean_, dtype=torch.float32, device=self.device)
        scale = torch.as_tensor(self.feature_scaler.scale_, dtype=torch.float32, device=self.device)
        target_mean = torch.as_tensor(self.target_scaler.mean_, dtype=torch.float32, device=self.device)
        target_scale = torch.as_tensor(self.target_scaler.scale_, dtype=torch.float32, device=self.device)
        rng = np.random.default_rng(self.random_seed + 700)
        self.members = []
        for member in range(self.config.ensemble_size):
            torch.manual_seed(self.random_seed + member)
            model = self._build_network(x.shape[1]).to(self.device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=self.config.learning_rate, weight_decay=1e-5)
            best_state = deepcopy(model.state_dict())
            best_val = float("inf")
            stale = 0
            for _epoch in range(self.config.max_epochs):
                model.train()
                for start in range(0, x.shape[0], self.config.batch_size):
                    indices = rng.permutation(x.shape[0])[start : start + self.config.batch_size]
                    batch_x = torch.as_tensor(x[indices], device=self.device)
                    batch_raw = torch.as_tensor(raw[indices], device=self.device)
                    batch_y = torch.as_tensor(y[indices], device=self.device)
                    scaled_prediction = model(batch_x)
                    prediction = _original_targets(scaled_prediction, target_mean, target_scale)
                    supervised = torch.mean((scaled_prediction - batch_y) ** 2)
                    heat = ane_heat_balance_loss(batch_raw, prediction, self.feature_index)
                    order = ane_order_loss(batch_raw, prediction, self.feature_index)
                    monotonic = self._monotonic_loss(model, batch_raw, mean, scale, target_mean, target_scale)
                    loss = (
                        supervised
                        + self.config.heat_balance_weight * heat
                        + self.config.order_weight * order
                        + self.config.monotonic_weight * monotonic
                    )
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()
                model.eval()
                with torch.no_grad():
                    prediction = model(torch.as_tensor(val_x, device=self.device))
                    val_loss = float(torch.mean((prediction - torch.as_tensor(val_y, device=self.device)) ** 2).cpu())
                if val_loss < best_val - 1e-5:
                    best_val = val_loss
                    best_state = deepcopy(model.state_dict())
                    stale = 0
                else:
                    stale += 1
                    if stale >= self.config.patience:
                        break
            model.load_state_dict(best_state)
            model.eval()
            self.members.append(model)
        return self

    def _predict_member(self, model, features: pd.DataFrame) -> np.ndarray:
        torch = require_torch()
        x = self.feature_scaler.transform(build_physics_features(features).to_numpy(float)).astype(np.float32)
        target_mean = torch.as_tensor(self.target_scaler.mean_, dtype=torch.float32, device=self.device)
        target_scale = torch.as_tensor(self.target_scaler.scale_, dtype=torch.float32, device=self.device)
        outputs = []
        with torch.no_grad():
            for start in range(0, x.shape[0], 4096):
                scaled = model(torch.as_tensor(x[start : start + 4096], device=self.device))
                outputs.append(_original_targets(scaled, target_mean, target_scale).cpu().numpy())
        return np.vstack(outputs)

    def predict_with_uncertainty(self, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        values = np.stack([self._predict_member(member, features) for member in self.members])
        uncertainty = values.std(axis=0, ddof=1) if len(self.members) > 1 else np.zeros_like(values[0])
        return values.mean(axis=0), uncertainty

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return self.predict_with_uncertainty(features)[0]


def _mlp_factory(config: AneTrainingConfig, engineered: bool):
    def factory(seed: int):
        steps = []
        if engineered:
            steps.append(("physics_features", FunctionTransformer(build_physics_features, validate=False)))
        steps.extend(
            [
                ("scale", StandardScaler()),
                (
                    "mlp",
                    MLPRegressor(
                        hidden_layer_sizes=config.hidden_layer_sizes,
                        activation="relu",
                        alpha=1e-4,
                        learning_rate_init=config.learning_rate,
                        max_iter=config.max_epochs,
                        early_stopping=True,
                        random_state=seed,
                    ),
                ),
            ]
        )
        return TransformedTargetRegressor(regressor=Pipeline(steps), transformer=_target_transformer())
    return factory


def build_model_candidates(
    config: AneTrainingConfig,
    random_seed: int,
    model_configs: dict[str, AneTrainingConfig] | None = None,
) -> dict[str, object]:
    model_configs = model_configs or {}
    def selected(name: str) -> AneTrainingConfig:
        return model_configs.get(name, config)

    engineering = PowerLawEngineeringBaseline()
    physics_config = selected("physics_feature_mlp")
    pinn_config = selected("pinn_mlp")
    physics_base = EnsembleRegressor(
        _mlp_factory(physics_config, True), physics_config.ensemble_size, random_seed + 100
    )
    pinn_base = AnePinnEnsembleRegressor(pinn_config, random_seed + 200)
    return {
        "engineering_power_law": engineering,
        "polynomial_regression": Pipeline(
            [
                ("scale", StandardScaler()),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("linear", LinearRegression()),
            ]
        ),
        "random_forest": MultiOutputRegressor(
            RandomForestRegressor(
                n_estimators=260,
                max_features=0.8,
                min_samples_leaf=3,
                n_jobs=-1,
                random_state=random_seed,
            )
        ),
        "mlp_ensemble": EnsembleRegressor(
            _mlp_factory(selected("mlp_ensemble"), False),
            selected("mlp_ensemble").ensemble_size,
            random_seed,
        ),
        "physics_feature_mlp": physics_base,
        "pinn_mlp": pinn_base,
        "decay_residual_hybrid": DecayResidualHybrid(
            EnsembleRegressor(
                _mlp_factory(selected("decay_residual_hybrid"), True),
                selected("decay_residual_hybrid").ensemble_size,
                random_seed + 300,
            ),
            PowerLawEngineeringBaseline(),
            random_seed + 400,
        ),
        "pinn_decay_residual_hybrid": DecayResidualHybrid(
            AnePinnEnsembleRegressor(selected("pinn_decay_residual_hybrid"), random_seed + 500),
            PowerLawEngineeringBaseline(),
            random_seed + 600,
        ),
    }


@dataclass
class FittedAneModel:
    name: str
    estimator: object
    fit_seconds: float
    parameter_count: int | None


def _parameter_count(estimator: object) -> int | None:
    if isinstance(estimator, AnePinnEnsembleRegressor):
        return int(sum(parameter.numel() for model in estimator.members for parameter in model.parameters()))
    if isinstance(estimator, DecayResidualHybrid):
        base = _parameter_count(estimator.base_model)
        trees = sum(tree.tree_.node_count for tree in estimator.residual_model.estimators_)
        return (base or 0) + int(trees)
    if isinstance(estimator, EnsembleRegressor):
        total = 0
        for member in estimator.members:
            regressor = member.regressor_ if hasattr(member, "regressor_") else member
            if hasattr(regressor, "named_steps") and "mlp" in regressor.named_steps:
                mlp = regressor.named_steps["mlp"]
                total += sum(array.size for array in mlp.coefs_) + sum(array.size for array in mlp.intercepts_)
        return total or None
    return None


def fit_ane_models(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    config: AneTrainingConfig,
    random_seed: int,
    model_configs: dict[str, AneTrainingConfig] | None = None,
) -> dict[str, FittedAneModel]:
    models = {}
    for name, estimator in build_model_candidates(config, random_seed, model_configs=model_configs).items():
        start = perf_counter()
        fit_kwargs = {}
        if isinstance(estimator, (AnePinnEnsembleRegressor, DecayResidualHybrid)):
            fit_kwargs = {
                "validation_features": validation[FEATURE_COLUMNS],
                "validation_targets": validation[TARGET_COLUMNS],
            }
        estimator.fit(train[FEATURE_COLUMNS], train[TARGET_COLUMNS], **fit_kwargs)
        models[name] = FittedAneModel(name, estimator, perf_counter() - start, _parameter_count(estimator))
    return models


def predict_with_optional_uncertainty(estimator: object, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(estimator, "predict_with_uncertainty"):
        return estimator.predict_with_uncertainty(features)
    prediction = estimator.predict(features)
    return prediction, np.zeros_like(prediction)
