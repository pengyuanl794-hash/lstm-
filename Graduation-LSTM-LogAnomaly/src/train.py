import argparse
import os
from typing import List

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.config import TrainConfig
from src.data.preprocess import (
    build_feature_matrix,
    build_sequences,
    build_vocab,
    fit_transform_scaler,
)
from src.models.lstm_autoencoder import LSTMAutoEncoder
from src.utils.io_utils import ensure_dir, save_json, save_pickle, set_seed


def read_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_file", type=str, required=True)
    parser.add_argument("--seq_len", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--threshold_quantile", type=float, default=0.98)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainConfig(
        seq_len=args.seq_len,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        threshold_quantile=args.threshold_quantile,
    )
    set_seed(cfg.seed)

    lines = read_lines(args.log_file)
    vocab = build_vocab(lines, max_vocab_size=cfg.max_vocab_size, min_freq=cfg.min_freq)
    features = build_feature_matrix(lines, vocab)
    features_scaled, scaler = fit_transform_scaler(features)
    seqs = build_sequences(features_scaled, seq_len=cfg.seq_len)

    dataset = TensorDataset(torch.tensor(seqs, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True)

    model = LSTMAutoEncoder(
        input_dim=seqs.shape[-1],
        hidden_dim=cfg.hidden_dim,
        latent_dim=cfg.latent_dim,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
    ).to(args.device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = torch.nn.MSELoss()

    model.train()
    for epoch in range(cfg.epochs):
        losses = []
        pbar = tqdm(loader, desc=f"Epoch {epoch + 1}/{cfg.epochs}")
        for (batch_x,) in pbar:
            batch_x = batch_x.to(args.device)
            recon = model(batch_x)
            loss = criterion(recon, batch_x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.6f}")
        print(f"[Train] epoch={epoch + 1}, mean_loss={np.mean(losses):.6f}")

    model.eval()
    all_err = []
    with torch.no_grad():
        infer_loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False)
        for (batch_x,) in infer_loader:
            batch_x = batch_x.to(args.device)
            err = model.reconstruction_error(batch_x)
            all_err.append(err.cpu().numpy())
    all_err = np.concatenate(all_err, axis=0)
    threshold = float(np.quantile(all_err, cfg.threshold_quantile))

    ensure_dir("checkpoints")
    torch.save(model.state_dict(), os.path.join("checkpoints", "lstm_ae.pt"))
    save_pickle(scaler, os.path.join("checkpoints", "scaler.pkl"))
    save_pickle(vocab, os.path.join("checkpoints", "vocab.pkl"))
    save_json(
        {
            "threshold": threshold,
            "seq_len": cfg.seq_len,
            "input_dim": int(seqs.shape[-1]),
            "hidden_dim": cfg.hidden_dim,
            "latent_dim": cfg.latent_dim,
            "num_layers": cfg.num_layers,
            "dropout": cfg.dropout,
            "threshold_quantile": cfg.threshold_quantile,
        },
        os.path.join("checkpoints", "threshold.json"),
    )
    print(f"[Done] model saved to checkpoints/lstm_ae.pt, threshold={threshold:.6f}")


if __name__ == "__main__":
    main()
