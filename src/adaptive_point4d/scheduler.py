"""Four CPU schedulers that predict the error of the next chunk length.

The models are a linear regressor, a one-hidden-layer network, that same
network with the two previous chunks appended, and a depth-3 decision tree on
those same history features. Each predicts the 3D error of a 32, 48, 64, 80,
96, and 128-frame chunk. The frozen penalty then picks

    length = argmin (predicted error + lambda * peak memory in GiB).

A live policy can drop lengths from that argmin. The model is not refit.

Training uses NumPy on the CPU. Point4D stays frozen, and ground truth enters
only as the six error targets. The number of videos does not change this code.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

SCHEDULER_VERSION = "0.3"
LEGACY_LENGTHS = (32, 48, 64)
LENGTHS = (32, 48, 64, 80, 96, 128)
SIX_LENGTHS = LENGTHS
CURRENT_FEATURES = (
    "confidence_median",
    "confidence_lower_quantile",
    "low_confidence_fraction",
    "median_speed_m",
    "confidence_drop",
    "overlap_disagreement_m",
)
# Older rows and saved models use the first three names only. A missing
# optional value is zero, which means "not computed," not a measured speed or
# overlap of zero from Point4D. A saved model is applied to the schema its
# weight width matches. Any other width is rejected.
LEGACY_FEATURES = CURRENT_FEATURES[:3]
OPTIONAL_FEATURES = (
    "median_speed_m",
    "confidence_drop",
    "overlap_disagreement_m",
)
HISTORY_CHUNKS = 2
LAMBDA_GRID = (0.0, 0.001, 0.01, 0.05, 0.1)
# Peak allocated memory on the two development clips at 294x518 with 32 queries.
DEFAULT_MEMORY_GIB = {
    32: 17.488483905792236,
    48: 23.49443292617798,
    64: 29.50709295272827,
    # Same two development clips, A100 longer-context sweep, 294x518, 32 queries.
    80: 35.492900371551514,
    96: 41.51117563247681,
    128: 44.38924741744995,
}
AVAILABILITIES = ("previous_accepted", "standard_pass")


class SchedulerError(ValueError):
    """A training table or a saved scheduler cannot be used as requested."""


def memory_vector(source: dict[str, Any] | None = None, lengths=LENGTHS) -> np.ndarray:
    """Return peak GiB for the declared output menu from the development table."""

    table = dict(DEFAULT_MEMORY_GIB)
    if source:
        for length in lengths:
            if str(length) in source:
                table[length] = float(source[str(length)])
            elif length in source:
                table[length] = float(source[length])
    values = np.array([table[length] for length in lengths], dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise SchedulerError("peak memory must be finite and non-negative")
    return values


def _vector_width(names: tuple[str, ...], history: bool) -> int:
    if not history:
        return len(names)
    return len(names) + HISTORY_CHUNKS * (len(names) + 2)


def _schema_names(width: int, history: bool) -> tuple[str, ...]:
    """Return the feature names whose live vector has ``width`` columns."""

    for names in (CURRENT_FEATURES, LEGACY_FEATURES):
        if _vector_width(names, history) == width:
            return names
    current = _vector_width(CURRENT_FEATURES, history)
    legacy = _vector_width(LEGACY_FEATURES, history)
    raise SchedulerError(
        f"saved model expects {width} inputs with history={history}; "
        f"known schemas have {legacy} confidence inputs or {current} current inputs"
    )


def _model_width(raw: dict[str, Any]) -> int | None:
    kind = raw.get("kind")
    if kind == "linear":
        mean = raw["x_scale"]["mean"]
        coef = np.asarray(raw["coef"], dtype=float)
        if coef.ndim != 2 or coef.shape[0] != len(mean) + 1:
            raise SchedulerError("linear coef rows must be the feature count plus an intercept")
        return len(mean)
    if kind in {"mlp", "history_mlp"}:
        mean = raw["x_scale"]["mean"]
        weights = np.asarray(raw["w1"], dtype=float)
        if weights.ndim != 2 or weights.shape[0] != len(mean):
            raise SchedulerError("mlp first-layer rows must match the feature scale")
        return len(mean)
    if kind == "history_tree":
        return None
    raise SchedulerError(f"unknown model kind {kind}")


def feature_names_for_model(raw: dict[str, Any]) -> tuple[str, ...]:
    """Names a saved linear or network model can score. Trees have no width."""

    width = _model_width(raw)
    if width is None:
        raise SchedulerError("a decision tree does not store its feature width")
    return _schema_names(width, bool(raw.get("history")))


def _names_for_choice(saved: dict[str, Any], model_name: str) -> tuple[str, ...]:
    raw = saved["models"][model_name]
    if raw.get("kind") != "history_tree":
        return feature_names_for_model(raw)
    for other in saved["models"].values():
        if other.get("kind") == "history_tree":
            continue
        return feature_names_for_model(other)
    return CURRENT_FEATURES


def _current_features(
    row: dict[str, Any],
    names: tuple[str, ...] = CURRENT_FEATURES,
    *,
    require_measured: bool = False,
) -> np.ndarray:
    values = []
    for name in names:
        if name not in row or row[name] is None:
            if name in OPTIONAL_FEATURES and not require_measured:
                values.append(0.0)
                continue
            raise SchedulerError(f"row is missing {name}")
        values.append(float(row[name]))
    array = np.array(values, dtype=float)
    if not np.isfinite(array).all():
        raise SchedulerError("confidence features must be finite")
    return array


def _history_block(
    chunk: dict[str, Any] | None,
    names: tuple[str, ...] = CURRENT_FEATURES,
    *,
    require_measured: bool = False,
) -> np.ndarray:
    if chunk is None:
        return np.zeros(len(names) + 2, dtype=float)
    features = _current_features(chunk, names, require_measured=require_measured)
    length = int(chunk["chosen_length"])
    if length not in LENGTHS:
        raise SchedulerError(f"previous chosen length must be one of {LENGTHS}")
    return np.concatenate([features, np.array([length / float(max(LENGTHS)), 1.0], dtype=float)])


def feature_matrix(
    rows: list[dict[str, Any]],
    history: bool,
    names: tuple[str, ...] | None = None,
    *,
    require_measured: bool = False,
) -> np.ndarray:
    """Stack one feature schema, optionally plus the two previous chunks.

    A missing history slot is an explicit zero block whose last entry is 0.
    A present slot ends in 1, and its length is divided by 128. With
    ``require_measured``, a present chunk may not leave speed, confidence
    drop, or overlap blank. The older default still fills those three with 0
    so a saved model keeps the vector width it was fit on.
    """

    # Three-length label exports predate the six-feature schema. Their explicit
    # menu retains the original 3/13-column API. Six-length rows and saved-model
    # calls with explicit feature names keep Vivian's current schema unchanged.
    used = (LEGACY_FEATURES if rows and all(tuple(row.get('candidate_lengths', ())) == LEGACY_LENGTHS
                                           for row in rows) else CURRENT_FEATURES) if names is None else names
    vectors = []
    for row in rows:
        current = _current_features(row, used, require_measured=require_measured)
        if not history:
            vectors.append(current)
            continue
        chunks = list(row.get("previous_chunks") or [])[-HISTORY_CHUNKS:]
        missing = HISTORY_CHUNKS - len(chunks)
        blocks = [_history_block(None, used) for _ in range(missing)]
        blocks.extend(
            _history_block(chunk, used, require_measured=require_measured) for chunk in chunks
        )
        vectors.append(np.concatenate([current, *blocks]))
    return np.vstack(vectors)


def action_menu(rows):
    menus = {tuple(row.get("candidate_lengths", LENGTHS)) for row in rows}
    if len(menus) != 1 or next(iter(menus)) not in (LEGACY_LENGTHS, LENGTHS):
        raise SchedulerError("rows must declare one consistent supported candidate menu")
    menu = next(iter(menus))
    if any(f"error_{n}" in row for row in rows for n in LENGTHS if n not in menu):
        raise SchedulerError("undeclared extra error target")
    return menu


def target_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    lengths = action_menu(rows)
    targets = []
    for row in rows:
        values = [float(row[f"error_{length}"]) for length in lengths]
        array = np.array(values, dtype=float)
        if not np.isfinite(array).all():
            raise SchedulerError("error targets must be finite")
        targets.append(array)
    return np.vstack(targets)


def row_memory(rows: list[dict[str, Any]]) -> np.ndarray:
    lengths = action_menu(rows)
    return np.vstack([memory_vector(row.get("memory_gib"), lengths) for row in rows])


class _Scale:
    def __init__(self) -> None:
        self.mean = np.zeros(1)
        self.std = np.ones(1)

    def fit(self, values: np.ndarray) -> _Scale:
        self.mean = values.mean(axis=0)
        self.std = values.std(axis=0)
        self.std = np.where(self.std < 1e-8, 1.0, self.std)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std

    def inverse(self, values: np.ndarray) -> np.ndarray:
        return values * self.std + self.mean

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> _Scale:
        scale = cls()
        scale.mean = np.asarray(raw["mean"], dtype=float)
        scale.std = np.asarray(raw["std"], dtype=float)
        return scale


class LinearErrorModel:
    """Least squares from confidence summaries to the six errors."""

    name = "linear"

    def __init__(self) -> None:
        self.x_scale = _Scale()
        self.coef = np.zeros((1, len(LENGTHS)))
        self.target_transform = "identity"

    def fit(self, features: np.ndarray, targets: np.ndarray) -> LinearErrorModel:
        self.x_scale = _Scale().fit(features)
        scaled = self.x_scale.transform(features)
        design = np.column_stack([scaled, np.ones(len(scaled))])
        self.coef, *_ = np.linalg.lstsq(design, targets, rcond=None)
        self.target_transform = "identity"
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        width = len(self.x_scale.mean)
        if features.ndim != 2 or features.shape[1] != width:
            received = features.shape[1] if features.ndim == 2 else "a different rank"
            raise SchedulerError(f"this linear model was fit on {width} inputs and received {received}")
        scaled = self.x_scale.transform(features)
        design = np.column_stack([scaled, np.ones(len(scaled))])
        predicted = design @ self.coef
        if self.target_transform == "log1p":
            return np.maximum(np.expm1(predicted), 0.0)
        if self.target_transform != "identity":
            raise SchedulerError(f"unknown target transform {self.target_transform}")
        return predicted

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.name,
            "history": False,
            "target_transform": self.target_transform,
            "x_scale": self.x_scale.to_dict(),
            "coef": self.coef.tolist(),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> LinearErrorModel:
        model = cls()
        model.x_scale = _Scale.from_dict(raw["x_scale"])
        model.coef = np.asarray(raw["coef"], dtype=float)
        model.target_transform = str(raw.get("target_transform", "identity"))
        if len(model.x_scale.mean) != len(model.x_scale.std):
            raise SchedulerError("feature scale mean and std must have the same length")
        feature_names_for_model(raw)
        if model.coef.shape not in ((len(model.x_scale.mean) + 1, len(menu))
                                   for menu in (LEGACY_LENGTHS, LENGTHS)):
            raise SchedulerError("linear coef must cover the feature scale, an intercept, and a supported error menu")
        return model


def fit_weighted_log_linear(features: np.ndarray, targets: np.ndarray) -> LinearErrorModel:
    """Fit the six log-errors, giving huge scenes less pull than ordinary ones.

    Predictions are returned in meters. A scene whose six errors are thousands of
    meters no longer sets the scale for a scene whose errors are near one meter.
    """

    model = LinearErrorModel()
    model.x_scale = _Scale().fit(features)
    design = np.column_stack([model.x_scale.transform(features), np.ones(len(features))])
    logged = np.log1p(np.maximum(targets, 0.0))
    scale = np.maximum(np.median(targets, axis=1), 0.05)
    weight = np.sqrt(1.0 / np.sqrt(scale))
    coefs = []
    for column in range(targets.shape[1]):
        coef, *_ = np.linalg.lstsq(design * weight[:, None], logged[:, column] * weight, rcond=None)
        coefs.append(coef)
    model.coef = np.column_stack(coefs)
    model.target_transform = "log1p"
    return model


class MlpErrorModel:
    """One ReLU hidden layer, trained by full-batch gradient descent."""

    name = "mlp"

    def __init__(
        self,
        hidden: int = 16,
        steps: int = 800,
        learning_rate: float = 0.05,
        seed: int = 0,
        history: bool = False,
    ) -> None:
        self.hidden = hidden
        self.steps = steps
        self.learning_rate = learning_rate
        self.seed = seed
        self.history = history
        self.x_scale = _Scale()
        self.y_scale = _Scale()
        self.w1 = np.zeros((1, hidden))
        self.b1 = np.zeros(hidden)
        self.w2 = np.zeros((hidden, len(LENGTHS)))
        self.b2 = np.zeros(len(LENGTHS))

    def fit(self, features: np.ndarray, targets: np.ndarray) -> MlpErrorModel:
        self.x_scale = _Scale().fit(features)
        self.y_scale = _Scale().fit(targets)
        scaled_x = self.x_scale.transform(features)
        scaled_y = self.y_scale.transform(targets)
        count, width = scaled_x.shape
        generator = np.random.default_rng(self.seed)
        self.w1 = generator.normal(0.0, np.sqrt(2.0 / width), size=(width, self.hidden))
        self.b1 = np.zeros(self.hidden)
        self.w2 = generator.normal(0.0, np.sqrt(1.0 / self.hidden), size=(self.hidden, targets.shape[1]))
        self.b2 = np.zeros(targets.shape[1])
        rate = self.learning_rate
        for _ in range(self.steps):
            hidden_in = scaled_x @ self.w1 + self.b1
            activated = np.maximum(hidden_in, 0.0)
            predicted = activated @ self.w2 + self.b2
            delta = (predicted - scaled_y) / count
            grad_w2 = activated.T @ delta
            grad_b2 = delta.sum(axis=0)
            grad_hidden = delta @ self.w2.T
            grad_in = grad_hidden * (hidden_in > 0.0)
            grad_w1 = scaled_x.T @ grad_in
            grad_b1 = grad_in.sum(axis=0)
            self.w2 -= rate * grad_w2
            self.b2 -= rate * grad_b2
            self.w1 -= rate * grad_w1
            self.b1 -= rate * grad_b1
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        width = len(self.x_scale.mean)
        if features.ndim != 2 or features.shape[1] != width:
            received = features.shape[1] if features.ndim == 2 else "a different rank"
            raise SchedulerError(f"this network was fit on {width} inputs and received {received}")
        scaled_x = self.x_scale.transform(features)
        activated = np.maximum(scaled_x @ self.w1 + self.b1, 0.0)
        scaled = activated @ self.w2 + self.b2
        return self.y_scale.inverse(scaled)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "history_mlp" if self.history else self.name,
            "history": self.history,
            "hidden": self.hidden,
            "steps": self.steps,
            "learning_rate": self.learning_rate,
            "seed": self.seed,
            "x_scale": self.x_scale.to_dict(),
            "y_scale": self.y_scale.to_dict(),
            "w1": self.w1.tolist(),
            "b1": self.b1.tolist(),
            "w2": self.w2.tolist(),
            "b2": self.b2.tolist(),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> MlpErrorModel:
        model = cls(
            hidden=int(raw["hidden"]),
            steps=int(raw["steps"]),
            learning_rate=float(raw["learning_rate"]),
            seed=int(raw["seed"]),
            history=bool(raw["history"]),
        )
        model.x_scale = _Scale.from_dict(raw["x_scale"])
        model.y_scale = _Scale.from_dict(raw["y_scale"])
        model.w1 = np.asarray(raw["w1"], dtype=float)
        model.b1 = np.asarray(raw["b1"], dtype=float)
        model.w2 = np.asarray(raw["w2"], dtype=float)
        model.b2 = np.asarray(raw["b2"], dtype=float)
        if len(model.x_scale.mean) != len(model.x_scale.std):
            raise SchedulerError("feature scale mean and std must have the same length")
        feature_names_for_model(raw)
        return model


class DecisionTreeErrorModel:
    """Shallow regression tree on the current chunk and the two before it.

    Each leaf stores the mean 3D error of the rows that reach it. Splits
    minimize the sum of squared errors across the six lengths. Depth 3 keeps
    the rule readable on a small table.
    """

    name = "history_tree"

    def __init__(self, max_depth: int = 3, min_leaf: int = 1) -> None:
        self.history = True
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.root: dict[str, Any] = {
            "leaf": True,
            "value": [0.0] * len(LENGTHS),
            "count": 0,
        }

    def fit(self, features: np.ndarray, targets: np.ndarray) -> DecisionTreeErrorModel:
        if self.max_depth < 1:
            raise SchedulerError("tree depth must be at least 1")
        if self.min_leaf < 1:
            raise SchedulerError("min_leaf must be at least 1")
        self.root = self._split(features, targets, np.arange(len(features)), depth=0)
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.vstack([self._walk(self.root, row) for row in features])

    def _split(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        indices: np.ndarray,
        depth: int,
    ) -> dict[str, Any]:
        leaf = {
            "leaf": True,
            "value": targets[indices].mean(axis=0).tolist(),
            "count": int(len(indices)),
        }
        if depth >= self.max_depth or len(indices) < 2 * self.min_leaf:
            return leaf
        best_gain = 0.0
        best: tuple[int, float, np.ndarray, np.ndarray] | None = None
        parent = _squared_error(targets[indices])
        for feature in range(features.shape[1]):
            column = features[indices, feature]
            order = np.argsort(column, kind="mergesort")
            ordered = column[order]
            for position in range(self.min_leaf - 1, len(indices) - self.min_leaf):
                if ordered[position] == ordered[position + 1]:
                    continue
                threshold = float((ordered[position] + ordered[position + 1]) / 2.0)
                left = indices[column <= threshold]
                right = indices[column > threshold]
                gain = parent - _squared_error(targets[left]) - _squared_error(targets[right])
                if gain > best_gain:
                    best_gain = gain
                    best = (feature, threshold, left, right)
        if best is None:
            return leaf
        feature, threshold, left, right = best
        return {
            "leaf": False,
            "feature": int(feature),
            "threshold": threshold,
            "left": self._split(features, targets, left, depth + 1),
            "right": self._split(features, targets, right, depth + 1),
        }

    def _walk(self, node: dict[str, Any], row: np.ndarray) -> np.ndarray:
        if node["leaf"]:
            return np.asarray(node["value"], dtype=float)
        feature = int(node["feature"])
        if feature < 0 or feature >= len(row):
            raise SchedulerError(f"tree split {feature} is outside the {len(row)}-input feature vector")
        child = node["left"] if row[feature] <= node["threshold"] else node["right"]
        return self._walk(child, row)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.name,
            "history": True,
            "max_depth": self.max_depth,
            "min_leaf": self.min_leaf,
            "root": self.root,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> DecisionTreeErrorModel:
        model = cls(max_depth=int(raw["max_depth"]), min_leaf=int(raw["min_leaf"]))
        model.root = raw["root"]
        return model


def _squared_error(targets: np.ndarray) -> float:
    centered = targets - targets.mean(axis=0)
    return float(np.sum(centered ** 2))


def load_model(raw: dict[str, Any]) -> LinearErrorModel | MlpErrorModel | DecisionTreeErrorModel:
    if raw["kind"] == "linear":
        return LinearErrorModel.from_dict(raw)
    if raw["kind"] in {"mlp", "history_mlp"}:
        return MlpErrorModel.from_dict(raw)
    if raw["kind"] == "history_tree":
        return DecisionTreeErrorModel.from_dict(raw)
    raise SchedulerError(f"unknown model kind {raw['kind']}")


def hindsight_lengths(errors: np.ndarray, memory: np.ndarray, penalty: float) -> np.ndarray:
    scores = errors + float(penalty) * memory
    lengths = LENGTHS if errors.shape[1] == len(LENGTHS) else LEGACY_LENGTHS
    if errors.shape[1] != len(lengths):
        raise SchedulerError("unsupported output width")
    return np.asarray(lengths, dtype=int)[np.argmin(scores, axis=1)]


def menu_columns(menu: Any | None) -> list[int]:
    """Columns of the six-length prediction that a live choice may use.

    ``None`` keeps the full menu. A list is a subset, so 80, 96, and 128 can
    be left out without refitting the model that predicted them.
    """

    if menu is None:
        return list(range(len(LENGTHS)))
    if isinstance(menu, (str, bytes)):
        raise SchedulerError("menu must be a subset of the six lengths")
    try:
        chosen = tuple(int(length) for length in menu)
    except (TypeError, ValueError) as exc:
        raise SchedulerError("menu must be a subset of the six lengths") from exc
    allowed = set(LENGTHS)
    if not chosen or len(set(chosen)) != len(chosen) or any(length not in allowed for length in chosen):
        raise SchedulerError(f"menu must be a non-empty subset of {LENGTHS}")
    return [index for index, length in enumerate(LENGTHS) if length in set(chosen)]


def choose_from_prediction(
    predicted: np.ndarray,
    memory: np.ndarray,
    penalty: float,
    menu: Any | None = None,
) -> int:
    columns = menu_columns(menu)
    scores = predicted[columns] + float(penalty) * memory[columns]
    return int(LENGTHS[columns[int(np.argmin(scores))]])


def _split_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train, validation = [], []
    for row in rows:
        split = row.get("split")
        if split == "test":
            raise SchedulerError("test rows cannot be read by the trainer")
        if split == "train":
            train.append(row)
        elif split == "val":
            validation.append(row)
        else:
            raise SchedulerError("each row split must be train or val")
    if len(train) < 2:
        raise SchedulerError("at least two train rows are required")
    return train, validation


def _mean_squared_error(model: Any, rows: list[dict[str, Any]]) -> float | None:
    if not rows:
        return None
    history = bool(getattr(model, "history", False))
    predicted = model.predict(feature_matrix(rows, history))
    return float(np.mean((predicted - target_matrix(rows)) ** 2))


def select_penalty(validation: list[dict[str, Any]], grid: tuple[float, ...] = LAMBDA_GRID) -> float:
    """Smallest grid penalty whose validation labels use more than one length."""

    if not validation:
        raise SchedulerError("pass --lambda, or include validation rows so the penalty can be chosen")
    errors = target_matrix(validation)
    memory = row_memory(validation)
    varied = [value for value in grid if len(set(hindsight_lengths(errors, memory, value).tolist())) > 1]
    if not varied:
        raise SchedulerError("every validation boundary prefers one length on the penalty grid")
    return float(min(varied))


def evidence_labels(rows: list[dict[str, Any]], penalty: float) -> list[int]:
    if not rows:
        return []
    return hindsight_lengths(target_matrix(rows), row_memory(rows), penalty).astype(int).tolist()


def fit_availability(
    rows: list[dict[str, Any]],
    *,
    penalty: float,
    penalty_source: str,
    measured: bool,
    allow_constant_label: bool,
    hidden: int = 16,
    steps: int = 800,
    learning_rate: float = 0.05,
    seed: int = 0,
    tree_depth: int = 3,
) -> dict[str, Any]:
    """Fit all four models on one availability table."""

    train, validation = _split_rows(rows)
    gate_rows = validation if validation else train
    labels = evidence_labels(gate_rows, penalty)
    passed = len(set(labels)) > 1
    if not passed and not allow_constant_label:
        raise SchedulerError(
            "the evidence gate failed: every checked boundary prefers one length. "
            "Refusing to write a scheduler. Pass --allow-constant-label to save a "
            "diagnostic fit marked measured false."
        )
    linear = LinearErrorModel().fit(feature_matrix(train, False), target_matrix(train))
    mlp = MlpErrorModel(
        hidden=hidden, steps=steps, learning_rate=learning_rate, seed=seed, history=False
    ).fit(feature_matrix(train, False), target_matrix(train))
    history = MlpErrorModel(
        hidden=hidden, steps=steps, learning_rate=learning_rate, seed=seed, history=True
    ).fit(feature_matrix(train, True), target_matrix(train))
    tree = DecisionTreeErrorModel(max_depth=tree_depth).fit(
        feature_matrix(train, True), target_matrix(train)
    )
    models: list[Any] = [linear, mlp, history, tree]
    selected = None
    if validation:
        scores = {model.to_dict()["kind"]: _mean_squared_error(model, validation) for model in models}
        selected = min(scores, key=scores.get)
    else:
        scores = {}
    return {
        "scheduler_version": SCHEDULER_VERSION,
        "device": "cpu",
        "measured": bool(measured and passed),
        "evidence_gate": "passed" if passed else "failed",
        "evidence_split": "val" if validation else "train",
        "evidence_label_counts": {str(length): labels.count(length) for length in action_menu(rows)},
        "lengths": list(action_menu(rows)),
        "lambda_m_per_gib": float(penalty),
        "lambda_source": penalty_source,
        "lambda_grid": list(LAMBDA_GRID),
        "default_memory_gib": {str(key): value for key, value in DEFAULT_MEMORY_GIB.items()},
        "selected_model": selected,
        "validation_mse": scores,
        "train_mse": {model.to_dict()["kind"]: _mean_squared_error(model, train) for model in models},
        "models": {model.to_dict()["kind"]: model.to_dict() for model in models},
        "notes": (
            "Weights predict 3D error. The saved lambda is applied after prediction. "
            "previous_chunks.chosen_length is the length the tracker already ran, "
            "not the hindsight label."
        ),
    }


def train_payload(
    payload: dict[str, Any],
    *,
    penalty: float | None = None,
    allow_constant_label: bool = False,
    hidden: int = 16,
    steps: int = 800,
    learning_rate: float = 0.05,
    seed: int = 0,
    tree_depth: int = 3,
) -> dict[str, dict[str, Any]]:
    """Fit one scheduler per availability present in the table."""

    rows = payload.get("rows")
    if not isinstance(rows, list) or not rows:
        raise SchedulerError("the training file needs a non-empty rows list")
    if payload.get("automatic_lambda_selection_allowed") is False and penalty is None:
        raise SchedulerError("audited labels forbid automatic lambda selection; resolve the objective and pass an explicit penalty")
    if payload.get("failures"):
        raise SchedulerError("collection has failed boundaries; review failures before training")
    action_menu(rows)
    measured = bool(payload.get("measured", False))
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        availability = row.get("availability", "previous_accepted")
        if availability not in AVAILABILITIES:
            raise SchedulerError(f"availability must be one of {AVAILABILITIES}")
        grouped.setdefault(availability, []).append(row)
    trained = {}
    for availability, group in grouped.items():
        _, validation = _split_rows(group)
        if penalty is None:
            chosen = select_penalty(validation)
            source = "validation_grid"
        else:
            chosen = float(penalty)
            source = "argument"
        trained[availability] = fit_availability(
            group,
            penalty=chosen,
            penalty_source=source,
            measured=measured,
            allow_constant_label=allow_constant_label,
            hidden=hidden,
            steps=steps,
            learning_rate=learning_rate,
            seed=seed,
            tree_depth=tree_depth,
        )
        trained[availability]["availability"] = availability
    return trained


def save_schedulers(trained: dict[str, dict[str, Any]], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for availability, payload in trained.items():
        directory = output / availability
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "scheduler.json").write_text(json.dumps(payload, indent=2) + "\n")


def load_scheduler(path: Path | str) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text())
    if payload.get("scheduler_version") != SCHEDULER_VERSION:
        raise SchedulerError("unsupported scheduler version")
    return payload


def choose_length(
    saved: dict[str, Any],
    row: dict[str, Any],
    model_name: str | None = None,
    menu: Any | None = None,
    *,
    cost: str = "memory",
    penalty: float | None = None,
    memory_limit_gib: float | None = None,
    require_measured: bool = False,
) -> int:
    """Pick a length. ``menu`` restricts the choice; the model still predicts six errors.

    The default cost is peak memory in GiB, using the penalty stored in the
    fit. ``cost="zero"`` ignores that penalty. ``cost`` may also be a runtime
    key from ``cost_chooser``. A memory limit drops lengths that do not fit
    before the penalty is applied.
    """

    if saved.get("evidence_gate") != "passed":
        raise SchedulerError("this fit failed the evidence gate and cannot choose a length")
    name = model_name or saved.get("selected_model")
    if name not in saved["models"]:
        raise SchedulerError(
            "name a model to use. Validation did not select one."
            if saved.get("selected_model") is None
            else f"unknown model {name}"
        )
    raw = saved["models"][name]
    names = _names_for_choice(saved, name)
    model = load_model(raw)
    history = bool(raw["history"])
    predicted = model.predict(
        feature_matrix([row], history, names, require_measured=require_measured)
    )[0]
    if saved.get('lengths') == list(LEGACY_LENGTHS):
        if predicted.shape != (len(LEGACY_LENGTHS),):
            raise SchedulerError('saved menu/output width mismatch')
        if cost != 'memory' or memory_limit_gib is not None:
            raise SchedulerError('three-length historical models support the legacy memory selector only')
        allowed = LEGACY_LENGTHS if menu is None else tuple(menu)
        if not allowed or len(set(allowed)) != len(allowed) or any(n not in LEGACY_LENGTHS for n in allowed):
            raise SchedulerError('menu must be a non-empty subset of the saved three lengths')
        columns = [i for i, n in enumerate(LEGACY_LENGTHS) if n in allowed]
        memory = memory_vector(row.get('memory_gib'), LEGACY_LENGTHS)
        weight = float(saved['lambda_m_per_gib'] if penalty is None else penalty)
        scores = predicted[columns] + weight * memory[columns]
        return int(LEGACY_LENGTHS[columns[int(np.argmin(scores))]])
    memory = memory_vector(row.get("memory_gib"))
    if cost == "memory" and penalty is None and memory_limit_gib is None:
        return choose_from_prediction(
            predicted,
            memory,
            float(saved["lambda_m_per_gib"]),
            menu,
        )
    from adaptive_point4d.cost_chooser import choose_with_cost

    return choose_with_cost(
        predicted,
        row,
        menu=menu,
        cost=cost,
        penalty=float(saved["lambda_m_per_gib"] if penalty is None else penalty),
        memory_gib=memory,
        memory_limit_gib=memory_limit_gib,
    )


def runtime_vector(values):
    """Frozen per-candidate runtime in seconds; no memory substitution."""
    if not isinstance(values, dict) or set(values) != set(map(str, LENGTHS)):
        raise SchedulerError('runtime_s must contain all six candidate lengths')
    result = np.array([values[str(n)] for n in LENGTHS], dtype=float)
    if not np.isfinite(result).all() or (result <= 0).any():
        raise SchedulerError('runtime_s must be finite positive seconds')
    return result

def choose_runtime_length(saved, row, config):
    """Deployment rule: predicted metres + frozen lambda (m/s) * seconds.

    Legacy memory-penalized selectors remain available for old diagnostic tests,
    but cannot be deployed through learned_direct.
    """
    if saved.get('evidence_gate') != 'passed' or saved.get('lengths') != list(LENGTHS):
        raise SchedulerError('learned_direct requires a passed six-length scheduler')
    if float(saved.get('lambda_m_per_gib', 0)) != 0:
        raise SchedulerError('retrain with lambda zero; memory penalties cannot be deployed')
    name = config.get('model_name')
    if name not in saved['models']:
        raise SchedulerError('explicit model_name required; label MSE cannot select deployment')
    penalty = float(config.get('lambda_m_per_second', 0))
    if not np.isfinite(penalty) or penalty < 0:
        raise SchedulerError('runtime lambda must be finite and nonnegative')
    costs = runtime_vector(config.get('runtime_s')) if penalty or 'runtime_s' in config else np.zeros(6)
    raw = saved['models'][name]
    predicted = load_model(raw).predict(feature_matrix([row], raw['history'], _names_for_choice(saved, name)))[0]
    if predicted.shape != (6,) or not np.isfinite(predicted).all():
        raise SchedulerError('scheduler predictions must be six finite errors')
    return int(LENGTHS[int(np.argmin(predicted + penalty * costs))])
