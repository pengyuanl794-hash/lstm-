from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.data.preprocess import build_feature_matrix, build_sequences, transform_scaler
from src.models.lstm_autoencoder import LSTMAutoEncoder
from src.utils.io_utils import load_json, load_pickle


@dataclass
class DetectionResult:
    threshold: float
    seq_len: int
    rows: List[Dict]

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


class LogAnomalyDetector:
    def __init__(self, checkpoints_dir: str = "checkpoints", device: str | None = None) -> None:
        self.checkpoints_dir = Path(checkpoints_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        meta_path = self.checkpoints_dir / "threshold.json"
        scaler_path = self.checkpoints_dir / "scaler.pkl"
        vocab_path = self.checkpoints_dir / "vocab.pkl"
        model_path = self.checkpoints_dir / "lstm_ae.pt"

        self.meta = load_json(str(meta_path))
        self.scaler = load_pickle(str(scaler_path))
        self.vocab = load_pickle(str(vocab_path))
        self.threshold = float(self.meta["threshold"])
        self.default_seq_len = int(self.meta["seq_len"])

        self.model = LSTMAutoEncoder(
            input_dim=int(self.meta["input_dim"]),
            hidden_dim=int(self.meta["hidden_dim"]),
            latent_dim=int(self.meta["latent_dim"]),
            num_layers=int(self.meta["num_layers"]),
            dropout=float(self.meta["dropout"]),
        ).to(self.device)
        self.model.load_state_dict(torch.load(str(model_path), map_location=self.device))
        self.model.eval()

    def detect(self, lines: List[str], seq_len: int | None = None) -> DetectionResult:
        valid_lines = [line.strip() for line in lines if line.strip()]
        if not valid_lines:
            raise ValueError("日志内容为空。")

        actual_seq_len = seq_len or self.default_seq_len
        features = build_feature_matrix(valid_lines, self.vocab)
        features_scaled = transform_scaler(features, self.scaler)
        seqs = build_sequences(features_scaled, seq_len=actual_seq_len)

        dataset = TensorDataset(torch.tensor(seqs, dtype=torch.float32))
        loader = DataLoader(dataset, batch_size=128, shuffle=False)

        errors: List[float] = []
        with torch.no_grad():
            for (batch_x,) in loader:
                batch_x = batch_x.to(self.device)
                err = self.model.reconstruction_error(batch_x)
                errors.extend(err.cpu().tolist())

        rows = []
        for idx, err in enumerate(errors):
            rows.append(
                {
                    "window_index": idx,
                    "reconstruction_error": float(err),
                    "threshold": self.threshold,
                    "is_anomaly": 1 if err > self.threshold else 0,
                }
            )
        return DetectionResult(threshold=self.threshold, seq_len=actual_seq_len, rows=rows)
