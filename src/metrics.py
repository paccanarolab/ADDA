import numpy as np
from sklearn.metrics import r2_score
from scipy.stats import spearmanr, kendalltau


def get_mse(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean((y_true - y_pred) ** 2))


def get_rmse(y_true, y_pred):
    return float(np.sqrt(get_mse(y_true, y_pred)))


def get_r2(y_true, y_pred):
    """Coefficient of determination, 1 - SS_res/SS_tot.

    Distinct from the squared Pearson correlation used inside rm² below.
    """
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    if len(yt) < 2 or np.all(yt == yt[0]):
        return float("nan")
    return float(r2_score(yt, yp))


def get_cindex(y_true, y_pred):
    """Order-independent CI, O(n log n), half credit for predicted ties."""
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    n = len(yt)
    if n < 2:
        return float("nan")
    def comparable(v):
        counts = np.unique(v, return_counts=True)[1].astype(np.int64)
        return n*(n-1)//2 - int(np.sum(counts*(counts-1)//2))
    cy, cp = comparable(yt), comparable(yp)
    if cy == 0:
        return float("nan")
    if cp == 0:
        return 0.5
    tau = kendalltau(yt, yp, variant="b").statistic
    return float(np.clip(0.5 + 0.5*tau*np.sqrt(cp/cy), 0, 1))


def _r_squared_error(y_obs, y_pred):
    # Squared Pearson correlation. Used internally by rm² — NOT the same as R².
    y_obs = np.asarray(y_obs)
    y_pred = np.asarray(y_pred)

    y_obs_mean = np.mean(y_obs)
    y_pred_mean = np.mean(y_pred)

    mult = np.sum((y_pred - y_pred_mean) * (y_obs - y_obs_mean))
    mult = mult * mult
    y_obs_sq = np.sum((y_obs - y_obs_mean)*(y_obs - y_obs_mean))
    y_pred_sq = np.sum((y_pred - y_pred_mean)*(y_pred - y_pred_mean))

    return mult / float(y_obs_sq * y_pred_sq + 1e-8)


def _get_k(y_obs, y_pred):
    y_obs = np.asarray(y_obs)
    y_pred = np.asarray(y_pred)
    return np.sum(y_obs * y_pred) / float(np.sum(y_pred * y_pred) + 1e-8)


def _squared_error_zero(y_obs, y_pred):
    k = _get_k(y_obs, y_pred)
    y_obs = np.asarray(y_obs)
    y_pred = np.asarray(y_pred)
    y_mean = np.mean(y_obs)
    upp = np.sum((y_obs - (k*y_pred)) *(y_obs - (k*y_pred)))
    down = np.sum((y_obs - y_mean)*(y_obs - y_mean))
    return 1 - (upp / float(down + 1e-8))


def get_rm2(y_true, y_pred):
    """rm^2 = r^2 * (1 - sqrt(|r^2 - r0^2|))."""
    if len(y_true) < 2 or np.all(np.asarray(y_true) == y_true[0]):
        return float("nan")
    r2 = _r_squared_error(y_true, y_pred)
    r02 = _squared_error_zero(y_true, y_pred)
    return r2 * (1 - np.sqrt(np.abs(r2 - r02)))




def compute_enantiomer_metrics(y_true, y_pred, pair_indices):
    if not pair_indices:
        return {}

    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    idx_bar = np.array(
        [i for i, _ in pair_indices], dtype=np.int64
    )
    idx_under = np.array(
        [j for _, j in pair_indices], dtype=np.int64
    )

    delta_true = y_true[idx_bar] - y_true[idx_under]
    delta_pred = y_pred[idx_bar] - y_pred[idx_under]

    pair_mse = get_mse(delta_true, delta_pred)
    pair_mae = float(np.mean(np.abs(delta_true - delta_pred)))

    if (
        len(delta_true) > 1
        and np.std(delta_true) > 0
        and np.std(delta_pred) > 0
    ):
        pearson_r = float(
            np.corrcoef(delta_true, delta_pred)[0, 1]
        )
        spearman_r = float(
            spearmanr(delta_true, delta_pred).statistic
        )
    else:
        pearson_r = float("nan")
        spearman_r = float("nan")

    nonzero = np.abs(delta_true) > 0
    null_mask = delta_true == 0

    sign_acc = (
        float(np.mean(
            np.sign(delta_pred[nonzero])
            == np.sign(delta_true[nonzero])
        ))
        if nonzero.any() else float("nan")
    )


    null_mae = (
        float(np.mean(np.abs(delta_pred[null_mask])))
        if null_mask.any() else float("nan")
    )

    def accuracy(mask):
        return float(np.mean((delta_pred[mask] * delta_true[mask]) > 0)) if mask.any() else float("nan")

    return {
        "pair_weak_sign_acc": accuracy(nonzero & (np.abs(delta_true) < 1)),
        "pair_strong_sign_acc": accuracy(np.abs(delta_true) >= 1),
        "pair_count": int(len(delta_true)),
        "pair_delta_mse": pair_mse,
        "pair_delta_rmse": float(np.sqrt(pair_mse)),
        "pair_delta_mae": pair_mae,
        "pair_delta_pearson_r": pearson_r,
        "pair_delta_spearman": spearman_r,
        "pair_sign_acc": sign_acc,
        "pair_null_mae": null_mae,
    }

def regression_metrics(y_true, y_pred, pairs):
    y_true, y_pred = np.asarray(y_true, dtype=np.float64), np.asarray(y_pred, dtype=np.float64)

    metrics = {
        "mse": get_mse(y_true, y_pred),
        "rmse": get_rmse(y_true, y_pred),
        "ci": get_cindex(y_true, y_pred),
        "r2": get_r2(y_true, y_pred),
        "rm2": get_rm2(y_true, y_pred),
    }

    metrics.update(
        compute_enantiomer_metrics(y_true, y_pred, pairs)
    )

    return metrics