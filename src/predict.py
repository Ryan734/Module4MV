"""Local-only demonstration: advisory failure score, not a safety control."""
from __future__ import annotations
import argparse
from pathlib import Path
import joblib
from .schema import validate_prediction_row

TRUSTED_MODEL = Path("models/ai4i_model.joblib")

def predict(values: dict, model_path: Path = TRUSTED_MODEL) -> dict:
    row = validate_prediction_row(values)
    # Loading joblib is unsafe for untrusted model files. Use only local artefacts we built.
    artifact = joblib.load(model_path)
    probability = float(artifact["pipeline"].predict_proba(row)[0, 1])
    return {
        "score": round(probability, 4),
        "alert": probability >= artifact["threshold"],
        "threshold": artifact["threshold"],
        "model": artifact["model_name"],
        "note": "Advisory classification, not a validated future-failure forecast",
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--type", choices=["L", "M", "H"], required=True)
    parser.add_argument("--air", type=float, required=True, help="Air temperature in K")
    parser.add_argument("--process", type=float, required=True, help="Process temperature in K")
    parser.add_argument("--speed", type=float, required=True, help="RPM")
    parser.add_argument("--torque", type=float, required=True, help="Nm")
    parser.add_argument("--wear", type=float, required=True, help="minutes")
    args = parser.parse_args()
    row = {
        "Type": args.type,
        "Air temperature [K]": args.air,
        "Process temperature [K]": args.process,
        "Rotational speed [rpm]": args.speed,
        "Torque [Nm]": args.torque,
        "Tool wear [min]": args.wear,
    }
    print(predict(row))
