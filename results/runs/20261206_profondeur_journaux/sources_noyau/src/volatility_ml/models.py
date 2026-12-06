"""Estimator fitting, positive retransformation and matched forecast scores."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def qlike(y, forecast):
    y = np.asarray(y, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    if y.shape != forecast.shape or not (np.isfinite(y) & np.isfinite(forecast)).all():
        raise ValueError("QLIKE requires finite matched arrays")
    if not ((y > 0) & (forecast > 0)).all():
        raise ValueError("QLIKE requires positive levels")
    ratio = y / forecast
    return ratio - np.log(ratio) - 1


def fit_multiplier(train_y, train_forecast):
    """Minimizer of mean QLIKE along a fixed positive forecast direction."""
    qlike(train_y, train_forecast)
    return float(np.mean(train_y / train_forecast))


def estimator(family, parameter, seed):
    if family == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=float(parameter)))
    if family == "ols":
        return make_pipeline(StandardScaler(), LinearRegression())
    if family == "rf":
        return RandomForestRegressor(n_estimators=150, min_samples_leaf=int(parameter),
                                     max_features=1.0, n_jobs=1, random_state=seed)
    if family == "hgb":
        return HistGradientBoostingRegressor(max_iter=120, learning_rate=0.05,
                                            max_leaf_nodes=int(parameter), min_samples_leaf=30,
                                            l2_regularization=1.0, early_stopping=False, random_state=seed)
    raise ValueError(f"Unknown estimator {family}")


def fit_log_model(model, train, columns, hybrid=True):
    offset = train.ewma.to_numpy() if hybrid else np.ones(len(train))
    features = train[columns]
    target = np.log(train.y.to_numpy() / offset)
    fitted = model.fit(features, target)
    smearing = float(np.mean(np.exp(target - fitted.predict(features))))
    return fitted, smearing


def forecast_log(fitted, smearing, evaluation, columns, hybrid=True):
    offset = evaluation.ewma.to_numpy() if hybrid else np.ones(len(evaluation))
    return offset * smearing * np.exp(fitted.predict(evaluation[columns]))


def metrics(y, forecast, ewma):
    losses = qlike(y, forecast)
    error = y - forecast
    mse = np.mean(error ** 2)
    target_var = np.mean((y - y.mean()) ** 2)
    ewma_mse = np.mean((y - ewma) ** 2)
    return dict(QLIKE=float(losses.mean()), MAE=float(np.abs(error).mean()), RMSE=float(np.sqrt(mse)),
                R2=float(1 - mse / target_var) if target_var > 0 else None,
                R2_vs_EWMA=float(1 - mse / ewma_mse) if ewma_mse > 0 else None,
                ann_MAE_pp=float(100 * np.mean(np.abs(np.sqrt(252 * y) - np.sqrt(252 * forecast)))),
                calibration_ratio=float(forecast.mean() / y.mean()))
