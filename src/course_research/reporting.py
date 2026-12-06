"""Names and subtraction order used in the notebook and presentation."""

MODEL_LABELS = {
    "rv20": "Carrés passés sur 20 séances",
    "ewma": "EWMA brute",
    "ewma_calibrated": "EWMA recalibrée",
    "garch": "GARCH(1,1)",
    "vix_raw": "VIX retardé brut",
    "vix_calibrated": "VIX recalibré seul",
    "ridge_h0": "Ridge hybride, trois amplitudes",
    "ridge_h0_vix": "Ridge hybride, trois amplitudes et VIX",
    "ridge_no_signed": "Ridge hybride, amplitudes et part baissière",
    "ridge_h1": "Ridge hybride sans VIX",
    "ridge_h1_vix": "Ridge hybride avec VIX",
    "ridge_direct_h1_vix": "Ridge direct avec VIX",
    "ols_h1_vix": "OLS hybride avec VIX",
    "rf_h1_vix": "Forêt hybride avec VIX",
    "hgb_h1_vix": "Boosting hybride avec VIX",
}

PAIRED_MODELS = {
    "VIX_increment": ("ridge_h1", "ridge_h1_vix"),
    "Ridge_direct_vs_VIX_calibrated": ("vix_calibrated", "ridge_direct_h1_vix"),
    "GARCH_vs_EWMA": ("ewma", "garch"),
}


def subtraction_label(reference, challenger):
    """Write the minuend first, even if an old archive key uses another order."""
    return f"{MODEL_LABELS[reference]} − {MODEL_LABELS[challenger]}"
