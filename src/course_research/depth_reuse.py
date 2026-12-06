"""Read sealed stage outputs in order to recover a missing fit without replay."""
from hashlib import sha256
import json

import pandas as pd

from volatility_ml.data import digest


def read_previous(directory, seal, matrix, updated_sources):
    manifest = json.loads(seal.read_text())
    if not manifest or any(digest(directory / name) != checksum for name, checksum in manifest.items()):
        raise ValueError("Le sceau de l’archive précédente diffère.")
    if json.loads((directory / "matrice_avant_fit.json").read_text()) != json.loads(json.dumps(matrix)):
        raise ValueError("La matrice précédente ne correspond pas au programme attendu.")
    result = json.loads((directory / "resultat.json").read_text())
    previous_sources = result["provenance"]["sources_sha256"]
    amended = {"run.py", "src/course_research/depth.py", "src/course_research/depth_input.py"}
    if (not result["provenance"]["sources_stables"] or not result["provenance"]["captures_stables"]
            or any(updated_sources.get(key) != value for key, value in previous_sources.items() if key not in amended)):
        raise ValueError("Une source commune à l’estimation précédente a changé.")
    ledger = json.loads((directory / "ajustements.json").read_text())
    files = [directory / name for name in manifest if name.endswith(("_validation.csv", "_evaluation.csv"))]
    parsed = pd.concat([pd.read_csv(file, float_precision="round_trip", parse_dates=["origine"])
                        for file in files], ignore_index=True)
    if parsed.duplicated(["contrat", "origine"]).any():
        raise ValueError("Clé de prévision précédente dupliquée.")
    forecasts = {key: frame.set_index("origine")["0"] for key, frame in parsed.groupby("contrat", sort=False)}
    return ledger, forecasts, {"lot_source": directory.name, "sceau_sha256": digest(seal),
                               "resultat_source_sha256": manifest["resultat.json"]}


def forecast_digest(values):
    return sha256(values.to_numpy().astype("<f8").tobytes()).hexdigest()
