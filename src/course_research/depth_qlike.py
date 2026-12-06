"""Numerical recovery for the existing strongly convex profiled QLIKE problem."""
import numpy as np
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler

from .qlike_ridge import QlikeRidge, _positive_log, _profile, fit_qlike_ridge


def recover_profiled_qlike(features, target, baseline, penalty, primary_error):
    """Use the exact Hessian after a failed L-BFGS-B. Keep the original acceptance checks."""
    scaler = StandardScaler()
    x = scaler.fit_transform(features)
    z = _positive_log(target, len(x), "target") - _positive_log(baseline, len(x), "baseline")

    def derivatives(beta):
        return _profile(x, z, beta, penalty)

    origin = np.zeros(x.shape[1])
    start_value = derivatives(origin)[0]
    result = minimize(lambda beta: derivatives(beta)[:2], origin, jac=True,
                      hess=lambda beta: derivatives(beta)[2], method="trust-exact",
                      options={"maxiter": 500, "gtol": 1e-8})
    value, gradient, hessian, intercept = derivatives(result.x)
    gradient_max = float(np.max(np.abs(gradient)))
    min_curvature = float(np.linalg.eigvalsh(hessian)[0])
    if (not result.success or not np.isfinite(value) or gradient_max > 1e-6
            or not np.isfinite(gradient_max) or min_curvature < penalty - 1e-12
            or value > start_value + 1e-12):
        raise RuntimeError(f"{primary_error}; trust-exact rejeté: {result.message}; gradient={gradient_max:.3g}")
    receipt = {"primaire": str(primary_error), "reprise": "trust-exact", "message": str(result.message),
               "iterations": int(result.nit), "objectif": value, "objectif_initial": start_value,
               "courbure_min": min_curvature}
    return QlikeRidge(scaler, result.x.copy(), intercept, gradient_max), receipt


def depth_qlike(features, target, baseline, penalty, *, previous_error=None):
    if previous_error is None:
        try:
            return fit_qlike_ridge(features, target, baseline, penalty=penalty), None
        except RuntimeError as error:
            previous_error = str(error)
    return recover_profiled_qlike(features, target, baseline, penalty, previous_error)
