"""Predict a role category for a resume text file.

Usage:
    python ml/predict_resume.py path/to/resume.txt
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.models import TinyNet


ARTIFACT_DIR = Path("ml/artifacts")
MODEL_NAME = "all-MiniLM-L6-v2"


def load_trained_model():
    metadata_path = ARTIFACT_DIR / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(
            "No trained model found. Run python ml/train.py first."
        )
    metadata = json.loads(metadata_path.read_text())
    name = metadata["model_name"]
    class_names = metadata["class_names"]

    if name == "pytorch":
        payload = torch.load(ARTIFACT_DIR / "pytorch_model.pt", map_location="cpu")
        net = TinyNet(payload["input_dim"], len(payload["class_names"]))
        net.load_state_dict(payload["state_dict"])
        net.eval()
        return name, class_names, net

    model = joblib.load(ARTIFACT_DIR / "sklearn_model.joblib")
    return name, class_names, model


def predict_label(text, model_name, class_names, model, encoder):
    vector = encoder.encode([text], convert_to_numpy=True).astype("float32")
    if model_name == "pytorch":
        with torch.no_grad():
            index = int(model(torch.tensor(vector)).argmax(dim=1).item())
        return class_names[index]
    return str(model.predict(vector)[0])


def main():
    parser = argparse.ArgumentParser(description="Predict a role category from resume text.")
    parser.add_argument("resume_path", help="Path to a plain-text resume file")
    args = parser.parse_args()

    resume_path = Path(args.resume_path)
    text = resume_path.read_text(encoding="utf-8")
    model_name, class_names, model = load_trained_model()
    encoder = SentenceTransformer(MODEL_NAME)
    label = predict_label(text, model_name, class_names, model, encoder)
    print(label)


if __name__ == "__main__":
    main()
