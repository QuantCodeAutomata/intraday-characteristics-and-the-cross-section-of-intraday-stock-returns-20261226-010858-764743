"""The thirteen forecasting models and three median ensembles (Sections 3.5.1 and IA2).

Every model is tuned on the validation month and refitted on training plus validation data.
"""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numba as nb
import numpy as np
import torch

from src import config as cfg

LINEAR = ("AR1", "LS", "RID", "LAS", "EN", "PCR")
NONLINEAR = ("RF", "GBT", "NN1", "NN2", "NN3", "NN4", "NN5")
MODELS = LINEAR + NONLINEAR
ENSEMBLES = {"LMED": LINEAR, "NLMED": NONLINEAR, "MED": MODELS}
ALL_FORECASTS = MODELS + tuple(ENSEMBLES)
Selected = dict[str, Any]
Moments = tuple[np.ndarray, np.ndarray]
SMALL_NODE = 24  # rows below which a tree node is sorted instead of binned


def huber_threshold(y: np.ndarray) -> float:
    """Huber threshold: the 0.999 quantile of the training target."""
    return float(np.quantile(y, cfg.HUBER_QUANTILE))


def huber_loss(error: np.ndarray, delta: float) -> float:
    """Mean Huber loss."""
    a = np.abs(error)
    return float(np.mean(np.where(a <= delta, 0.5 * a * a, delta * (a - 0.5 * delta))))


# ------------------------------------------------------------------ penalized linear models

@nb.njit(cache=True)
def _coordinate_descent(gram: np.ndarray, xy: np.ndarray, l1: float, l2: float, beta: np.ndarray
                        ) -> np.ndarray:
    """Minimize b'Gb/2 - b'c + l1 |b|_1 + l2 |b|_2^2 by cyclic coordinate descent."""
    beta = beta.copy()
    gradient = xy - gram @ beta
    scale = np.sqrt(np.max(np.diag(gram)))
    for _ in range(2000):
        largest = 0.0
        for j in range(beta.size):
            old = beta[j]
            if gram[j, j] <= 0:
                continue
            z = gradient[j] + gram[j, j] * old
            new = np.sign(z) * max(abs(z) - l1, 0.0) / (gram[j, j] + 2 * l2)
            if new != old:
                gradient -= gram[:, j] * (new - old)
                beta[j] = new
                largest = max(largest, abs(new - old) * np.sqrt(gram[j, j]))
        if largest < 1e-9 * max(scale, 1.0):
            break
    return beta


def cross_moments(x: np.ndarray, y: np.ndarray) -> Moments:
    """Second moments of (1, x) and their cross moments with y, summed over rows."""
    gram, xy = np.zeros((x.shape[1] + 1,) * 2), np.zeros(x.shape[1] + 1)
    for lo in range(0, y.size, 50_000):
        z = np.column_stack([np.ones(len(y[lo:lo + 50_000])), x[lo:lo + 50_000]]).astype(np.float64)
        gram += z.T @ z
        xy += z.T @ y[lo:lo + 50_000]
    return gram, xy


def _centred(gram: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Covariance sums and means implied by the moments of (1, x)."""
    total = gram[0, 0]
    mean_x, mean_y = gram[0, 1:] / total, float(xy[0] / total)
    return (gram[1:, 1:] - total * np.outer(mean_x, mean_x), xy[1:] - total * mean_x * mean_y,
            mean_x, mean_y)


def fit_huber_linear(x: np.ndarray, y: np.ndarray, moments: Moments, l1: float = 0.0,
                     l2: float = 0.0) -> tuple[float, np.ndarray]:
    """Intercept and slopes that minimize the mean Huber loss plus l1 |b|_1 + l2 |b|_2^2.

    The Huber loss is minimized exactly by iteratively reweighted least squares, which needs
    no learning-rate schedule.  Only errors beyond the threshold have a weight below one, so
    every step corrects ``moments`` (from ``cross_moments``) for those rows.
    """
    # Custom implementation: scikit-learn has no Huber loss with an l1 penalty.
    delta = huber_threshold(y)
    beta = np.zeros(x.shape[1])
    intercept = 0.0
    error = y
    for _ in range(cfg.HUBER_ITERATIONS):
        far = np.flatnonzero(np.abs(error) > delta)
        excess = 1 - delta / np.abs(error[far]).astype(np.float64)
        z = np.column_stack([np.ones(far.size), x[far]]).astype(np.float64)
        gram, xy, mean_x, mean_y = _centred(moments[0] - (z.T * excess) @ z,
                                            moments[1] - z.T @ (excess * y[far]))
        gram, xy = gram / y.size, xy / y.size
        if l1 > 0:
            new = _coordinate_descent(gram, xy, l1, l2, beta)
        else:
            new = np.linalg.lstsq(gram + 2 * l2 * np.eye(gram.shape[0]), xy, rcond=1e-9)[0]
        intercept = mean_y - float(mean_x @ new)
        error = y - _predict_linear((intercept, new), x)
        change = float(np.max(np.abs(new - beta)))
        beta = new
        if change <= 1e-4 * (np.max(np.abs(beta)) + 1e-12):
            break
    return intercept, beta


def _predict_linear(model: tuple[float, np.ndarray], x: np.ndarray) -> np.ndarray:
    return model[0] + x @ model[1].astype(np.float32)


def _penalties(name: str, strength: float) -> dict[str, float]:
    share = {"RID": 0.0, "LAS": 1.0, "EN": cfg.ELASTIC_NET_ALPHA}[name]
    return {"l1": share * strength, "l2": (1 - share) * strength}


def fit_pcr(moments: Moments, components: tuple[int, ...]) -> dict[int, tuple[float, np.ndarray]]:
    """OLS on the leading principal components, as intercept and slopes on the predictors.

    The loadings are the exact leading eigenvectors that a randomized SVD approximates.
    """
    gram, xy, mean_x, mean_y = _centred(*moments)
    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(values)[::-1][: max(components)]
    loadings, variances = vectors[:, order], values[order]
    gamma = (loadings.T @ xy) / variances
    out = {}
    for k in components:
        beta = loadings[:, :k] @ gamma[:k]
        out[k] = (mean_y - float(mean_x @ beta), beta)
    return out


# ------------------------------------------------------------------ trees

@nb.njit(cache=True)
def _grow_tree(bins: np.ndarray, y: np.ndarray, count: int, depth: int, candidates: int, seed: int,
               min_leaf: int) -> np.ndarray:
    """One regression tree on a bootstrap sample, as rows (feature, cut, left, right, value).

    Every split takes the largest reduction of the squared error over ``candidates`` randomly
    drawn features and leaves at least ``min_leaf`` rows on both sides.  Leaves
    have feature -1; rows with a bin up to ``cut`` go left.
    """
    np.random.seed(seed)
    n, p = bins.shape
    rows = np.random.randint(0, n, n)
    nodes = np.zeros((2 * n, 5))
    stack = np.zeros((2 * n, 4), np.int64)  # node, first row, end row, depth
    stack[0, 2] = n
    waiting, created = 1, 1
    features = np.arange(p)
    total, number = np.zeros((candidates, count)), np.zeros((candidates, count))
    key, held = np.zeros(SMALL_NODE, np.int64), np.zeros(SMALL_NODE)
    while waiting:
        waiting -= 1
        node, lo, hi, level = stack[waiting]
        size, node_sum = hi - lo, 0.0
        for i in range(lo, hi):
            node_sum += y[rows[i]]
        nodes[node, 0], nodes[node, 4] = -1, node_sum / size
        if level == depth or size < 2 * min_leaf:
            continue
        for k in range(candidates):
            swap = np.random.randint(k, p)
            features[k], features[swap] = features[swap], features[k]
        best, feature, cut = node_sum * node_sum / size + 1e-9, -1, 0
        if size <= SMALL_NODE:  # sorting is faster than filling and scanning histograms
            for k in range(candidates):
                for i in range(size):
                    b, value = bins[rows[lo + i], features[k]], y[rows[lo + i]]
                    j = i
                    while j > 0 and key[j - 1] > b:
                        key[j], held[j] = key[j - 1], held[j - 1]
                        j -= 1
                    key[j], held[j] = b, value
                left_sum = 0.0
                for i in range(size - 1):
                    left_sum += held[i]
                    if key[i] == key[i + 1] or i + 1 < min_leaf or size - i - 1 < min_leaf:
                        continue
                    gain = left_sum**2 / (i + 1) + (node_sum - left_sum) ** 2 / (size - i - 1)
                    if gain > best:
                        best, feature, cut = gain, features[k], key[i]
        else:
            total[:], number[:] = 0.0, 0.0
            for i in range(lo, hi):
                r = rows[i]
                for k in range(candidates):
                    b = bins[r, features[k]]
                    total[k, b] += y[r]
                    number[k, b] += 1
            for k in range(candidates):
                left_sum, left = 0.0, 0.0
                for b in range(count - 1):
                    if number[k, b] == 0:
                        continue
                    left_sum += total[k, b]
                    left += number[k, b]
                    if size - left < min_leaf:
                        break
                    if left < min_leaf:
                        continue
                    gain = left_sum**2 / left + (node_sum - left_sum) ** 2 / (size - left)
                    if gain > best:
                        best, feature, cut = gain, features[k], b
        if feature < 0:
            continue
        i, j = lo, hi - 1
        while i <= j:
            if bins[rows[i], feature] <= cut:
                i += 1
            else:
                rows[i], rows[j] = rows[j], rows[i]
                j -= 1
        nodes[node, 0], nodes[node, 1] = feature, cut
        nodes[node, 2], nodes[node, 3] = created, created + 1
        for child, first, end in ((created, lo, i), (created + 1, i, hi)):
            stack[waiting, 0], stack[waiting, 1] = child, first
            stack[waiting, 2], stack[waiting, 3] = end, level + 1
            waiting += 1
        created += 2
    return nodes[:created].copy()


@nb.njit(cache=True)
def _add_tree(nodes: np.ndarray, bins: np.ndarray, out: np.ndarray) -> None:
    """Add the forecasts of one tree to ``out``."""
    feature, cut = nodes[:, 0].astype(np.int64), nodes[:, 1]
    left, right = nodes[:, 2].astype(np.int64), nodes[:, 3].astype(np.int64)
    for r in range(bins.shape[0]):
        node = 0
        while feature[node] >= 0:
            node = left[node] if bins[r, feature[node]] <= cut[node] else right[node]
        out[r] += nodes[node, 4]


def bin_edges(x: np.ndarray) -> list[np.ndarray]:
    """Cut points of at most ``TREE_MAX_BIN`` quantile bins per predictor."""
    levels = np.linspace(0, 1, cfg.TREE_MAX_BIN + 1)[1:-1]
    return [np.unique(np.quantile(x[:, j], levels, method="higher")) for j in range(x.shape[1])]


def _binned(x: np.ndarray, edges: list[np.ndarray]) -> np.ndarray:
    return np.column_stack([np.searchsorted(e, x[:, j], side="right").astype(np.uint8)
                            for j, e in enumerate(edges)])


def forest_forecast(x: np.ndarray, y: np.ndarray, x_new: np.ndarray, depth: int, trees: int,
                    min_leaf: int = cfg.RF_MIN_LEAF) -> np.ndarray:
    """Random forest forecast: bootstrap rows and sqrt(p) candidate features at every split."""
    # Custom implementation: LightGBM scans all p features at each node before drawing sqrt(p).
    edges = bin_edges(x)
    bins, bins_new = _binned(x, edges), _binned(x_new, edges)
    candidates = max(int(np.sqrt(x.shape[1])), 1)
    unit, out = float(np.std(y)), np.zeros(x_new.shape[0])
    scaled = (y / unit).astype(np.float64)
    for tree in range(trees):
        nodes = _grow_tree(bins, scaled, cfg.TREE_MAX_BIN, depth, candidates, cfg.SEED + tree,
                           min_leaf)
        _add_tree(nodes, bins_new, out)
    return out / trees * unit


def gbt_dataset(x: np.ndarray, y: np.ndarray) -> tuple[lgb.Dataset, np.ndarray, float]:
    """Binned predictors, the target in standard deviations, and the standard deviation.

    The target is rescaled because LightGBM stops splitting on gradients of the size of
    five-minute returns; the Huber threshold scales with it.
    """
    unit = float(np.std(y))
    data = lgb.Dataset(x, y / unit, params={"max_bin": cfg.TREE_MAX_BIN, "verbosity": -1,
                                            "feature_pre_filter": False,
                                            "num_threads": cfg.MODEL_THREADS})
    return data.construct(), y / unit, unit


def fit_gbt(data: tuple[lgb.Dataset, np.ndarray, float], setting: Selected) -> tuple[lgb.Booster, float]:
    """LightGBM Huber gradient boosting, and the unit of its target."""
    dataset, scaled, unit = data
    leaves = max(min(2 ** setting["depth"], scaled.size // cfg.GBT_MIN_LEAF), 2)  # no tree is larger
    parameters = {
        "objective": "huber", "alpha": huber_threshold(scaled), "learning_rate": setting["lr"],
        "max_depth": setting["depth"], "num_leaves": leaves, "lambda_l2": cfg.GBT_L2,
        "min_data_in_leaf": cfg.GBT_MIN_LEAF, "bagging_fraction": cfg.GBT_ROW_FRACTION,
        "bagging_freq": 1, "feature_fraction": cfg.GBT_COLUMN_FRACTION,
        "max_bin": cfg.TREE_MAX_BIN, "feature_pre_filter": False, "force_col_wise": True,
        "num_threads": cfg.MODEL_THREADS, "seed": cfg.SEED, "verbosity": -1}
    return lgb.train(parameters, dataset, num_boost_round=cfg.GBT_TREES), unit


# ------------------------------------------------------------------ neural networks

class NetworkBatch:
    """Several feedforward networks of one architecture trained at once on the same data.

    Each member has its own seed, learning rate and l2 penalty.  Layers are ReLU followed by
    batch normalization, trained with Adam on the Huber loss.
    """

    def __init__(self, inputs: int, hidden: tuple[int, ...], seeds: list[int], lr: list[float],
                 l2: list[float]) -> None:
        self.members = len(seeds)
        sizes = (inputs, *hidden, 1)
        self.weights, self.biases = [], []
        generators = [torch.Generator().manual_seed(s) for s in seeds]
        for a, b in zip(sizes[:-1], sizes[1:]):
            bound = float(np.sqrt(6.0 / a)) if b != 1 else float(np.sqrt(1.0 / a))
            self.weights.append(torch.stack([
                (torch.rand(a, b, generator=g) * 2 - 1) * bound for g in generators]))
            self.biases.append(torch.zeros(self.members, 1, b))
        self.scales = [torch.ones(self.members, 1, h) for h in hidden]
        self.shifts = [torch.zeros(self.members, 1, h) for h in hidden]
        self.means = [torch.zeros(self.members, 1, h) for h in hidden]
        self.variances = [torch.ones(self.members, 1, h) for h in hidden]
        self.parameters = self.weights + self.biases + self.scales + self.shifts
        for q in self.parameters:
            q.requires_grad_(True)
        self.first = [torch.zeros_like(q) for q in self.parameters]
        self.second = [torch.zeros_like(q) for q in self.parameters]
        self.lr = torch.tensor(lr, dtype=torch.float32).view(-1, 1, 1)
        self.l2 = torch.tensor(l2, dtype=torch.float32)
        self.steps = 0

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        """Forecasts (member, row)."""
        z = x
        for j in range(len(self.scales)):
            z = torch.relu(torch.matmul(z, self.weights[j]) + self.biases[j])
            if training:
                mean = z.mean(dim=1, keepdim=True)
                variance = z.var(dim=1, keepdim=True, unbiased=False)
                with torch.no_grad():
                    self.means[j].lerp_(mean, cfg.BATCH_NORM_MOMENTUM)
                    self.variances[j].lerp_(variance, cfg.BATCH_NORM_MOMENTUM)
            else:
                mean, variance = self.means[j], self.variances[j]
            z = (z - mean) / torch.sqrt(variance + 1e-5) * self.scales[j] + self.shifts[j]
        return (torch.matmul(z, self.weights[-1]) + self.biases[-1]).squeeze(-1)

    def step(self, x: torch.Tensor, y: torch.Tensor, delta: float) -> None:
        """One Adam update of every member."""
        error = self.forward(x, True) - y
        loss = torch.nn.functional.huber_loss(error, torch.zeros_like(error), delta=delta,
                                              reduction="none").mean(dim=1)
        penalty = sum((w * w).sum(dim=(1, 2)) for w in self.weights)
        gradients = torch.autograd.grad((loss + self.l2 * penalty).sum(), self.parameters)
        self.steps += 1
        with torch.no_grad():
            for q, g, m, v in zip(self.parameters, gradients, self.first, self.second):
                m.lerp_(g, 0.1)
                v.lerp_(g * g, 0.001)
                scale = np.sqrt(1 - 0.999**self.steps) / (1 - 0.9**self.steps)
                q -= self.lr * scale * m / (torch.sqrt(v) + 1e-8)

    def epoch(self, x: torch.Tensor, y: torch.Tensor, delta: float, generator: torch.Generator) -> None:
        """One pass over the data in random batches."""
        order = torch.randperm(y.numel(), generator=generator)
        batches = max(int(np.ceil(y.numel() / cfg.NN_BATCH)), 1)
        for rows in torch.tensor_split(order, batches):
            self.step(x[rows], y[rows], delta)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Forecasts (member, row) with the running normalization statistics."""
        with torch.no_grad():
            return torch.cat([self.forward(part, False) for part in x.split(50_000)], dim=1)


def tune_networks(hidden: tuple[int, ...], x: torch.Tensor, y: torch.Tensor, xv: torch.Tensor,
                  yv: torch.Tensor, delta: float, seeds: int) -> list[Selected]:
    """Penalty, learning rate and stopping epoch of every seed with the lowest validation loss."""
    grid = [(s, lr, l2) for s in range(seeds) for lr in cfg.NN_LR for l2 in cfg.NN_L2]
    nets = NetworkBatch(x.shape[1], hidden, [g[0] for g in grid], [g[1] for g in grid],
                        [g[2] for g in grid])
    generator = torch.Generator().manual_seed(cfg.SEED)
    best, epoch_of = np.full(len(grid), np.inf), np.zeros(len(grid), int)
    for epoch in range(1, cfg.NN_EPOCHS + 1):
        nets.epoch(x, y, delta, generator)
        error = nets.predict(xv) - yv
        loss = torch.nn.functional.huber_loss(error, torch.zeros_like(error), delta=delta,
                                              reduction="none").mean(dim=1).numpy()
        better = loss < best
        best[better], epoch_of[better] = loss[better], epoch
        if (epoch - epoch_of >= cfg.NN_PATIENCE).all():
            break
    chosen = []
    for s in range(seeds):
        members = [i for i, g in enumerate(grid) if g[0] == s]
        i = members[int(np.argmin(best[members]))]
        chosen.append({"seed": s, "lr": grid[i][1], "l2": grid[i][2], "epochs": int(epoch_of[i])})
    return chosen


def refit_networks(hidden: tuple[int, ...], chosen: list[Selected], x: torch.Tensor,
                   y: torch.Tensor, x_test: torch.Tensor, delta: float) -> np.ndarray:
    """Average forecast of the seeds, each trained for its own number of epochs."""
    nets = NetworkBatch(x.shape[1], hidden, [c["seed"] for c in chosen], [c["lr"] for c in chosen],
                        [c["l2"] for c in chosen])
    generator = torch.Generator().manual_seed(cfg.SEED)
    total = np.zeros(x_test.shape[0])
    stops = [c["epochs"] for c in chosen]
    for epoch in range(1, max(stops) + 1):
        nets.epoch(x, y, delta, generator)
        if epoch in stops:
            forecast = nets.predict(x_test).numpy()
            total += forecast[[i for i, e in enumerate(stops) if e == epoch]].sum(axis=0)
    return total / len(chosen)


# ------------------------------------------------------------------ one estimation window

def _tune(name: str, x: np.ndarray, y: np.ndarray, xv: np.ndarray, yv: np.ndarray,
          moments: Moments, seeds: int, trees: int) -> Selected:
    """Setting of ``name`` with the lowest validation loss."""
    delta = huber_threshold(y)
    if name in ("AR1", "LS"):
        return {}
    if name in ("RID", "LAS", "EN"):
        losses = {s: huber_loss(yv - _predict_linear(
            fit_huber_linear(x, y, moments, **_penalties(name, s)), xv), delta) for s in cfg.PENALTY_GRID}
        return {"strength": min(losses, key=losses.get)}
    if name == "PCR":
        fits = fit_pcr(moments, cfg.PCR_COMPONENTS)
        losses = {k: float(np.mean((yv - _predict_linear(f, xv)) ** 2)) for k, f in fits.items()}
        return {"components": min(losses, key=losses.get)}
    if name == "RF":
        losses = {d: float(np.mean((yv - forest_forecast(x, y, xv, d, trees)) ** 2))
                  for d in cfg.RF_DEPTH}
        return {"depth": min(losses, key=losses.get)}
    if name == "GBT":
        data = gbt_dataset(x, y)
        best, setting = np.inf, {}
        for depth in cfg.GBT_DEPTH:
            for lr in cfg.GBT_LR:
                booster, unit = fit_gbt(data, {"depth": depth, "lr": lr})
                loss = huber_loss(yv - booster.predict(xv, num_threads=cfg.MODEL_THREADS) * unit, delta)
                if loss < best:
                    best, setting = loss, {"depth": depth, "lr": lr}
        return setting
    unit = float(np.std(y))
    return {"members": tune_networks(
        cfg.NN_LAYERS[: int(name[2:])], torch.from_numpy(x), torch.from_numpy(y / unit),
        torch.from_numpy(xv), torch.from_numpy(yv / unit), delta / unit, seeds)}


def forecast_window(train: tuple[np.ndarray, np.ndarray], valid: tuple[np.ndarray, np.ndarray],
                    x_test: np.ndarray, lag_column: int, seeds: int, trees: int,
                    names: tuple[str, ...] = MODELS, selected: dict[str, Selected] | None = None
                    ) -> tuple[dict[str, np.ndarray], dict[str, Selected], tuple[lgb.Booster, float] | None]:
    """Tune, refit and forecast every model for one estimation window.

    Args:
        train: Predictors (float32, no missing values) and targets of the training months.
        valid: The same for the validation month.
        x_test: Predictors of the test period.
        lag_column: Position of ``lagRet1``, the only predictor of AR1.
        seeds: Number of network seeds averaged.
        trees: Number of trees of the random forest.
        names: Models to run.
        selected: Settings to reuse; models without an entry are tuned.

    Returns:
        Forecasts by model, the settings used, and the GBT booster with its target unit.
    """
    torch.set_num_threads(cfg.MODEL_THREADS)
    x, y = train[0], train[1].astype(np.float32)
    xv, yv = valid[0], valid[1].astype(np.float32)
    assert np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(yv).all()
    x_all, y_all = np.concatenate([x, xv]), np.concatenate([y, yv])
    delta = huber_threshold(y_all)
    linear = bool(set(names) & set(LINEAR[1:]))
    train_moments = cross_moments(x, y) if linear else None
    moments = None
    if linear:
        added = cross_moments(xv, yv)
        moments = (train_moments[0] + added[0], train_moments[1] + added[1])
    forecasts, settings, booster = {}, {}, None
    for name in names:
        setting = (selected or {}).get(name)
        if setting is None:
            setting = _tune(name, x, y, xv, yv, train_moments, seeds, trees)
        settings[name] = setting
        if name == "AR1":
            column = [lag_column]
            lagged = x_all[:, column]
            model = fit_huber_linear(lagged, y_all, cross_moments(lagged, y_all))
            forecast = _predict_linear(model, x_test[:, column])
        elif name in ("LS", "RID", "LAS", "EN"):
            penalties = _penalties(name, setting["strength"]) if name != "LS" else {}
            forecast = _predict_linear(fit_huber_linear(x_all, y_all, moments, **penalties), x_test)
        elif name == "PCR":
            k = setting["components"]
            forecast = _predict_linear(fit_pcr(moments, (k,))[k], x_test)
        elif name == "RF":
            forecast = forest_forecast(x_all, y_all, x_test, setting["depth"], trees)
        elif name == "GBT":
            booster = fit_gbt(gbt_dataset(x_all, y_all), setting)
            forecast = booster[0].predict(x_test, num_threads=cfg.MODEL_THREADS) * booster[1]
        else:
            unit = float(np.std(y_all))
            forecast = unit * refit_networks(
                cfg.NN_LAYERS[: int(name[2:])], setting["members"], torch.from_numpy(x_all),
                torch.from_numpy(y_all / unit), torch.from_numpy(x_test), delta / unit)
        forecasts[name] = np.asarray(forecast, np.float32)
    return forecasts, settings, booster


def add_ensembles(forecasts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Forecasts plus the medians of the linear, the nonlinear and all models."""
    out = dict(forecasts)
    for name, members in ENSEMBLES.items():
        out[name] = np.median(np.stack([forecasts[m] for m in members]), axis=0)
    return out
