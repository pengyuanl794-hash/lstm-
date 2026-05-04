from dataclasses import dataclass


@dataclass
class TrainConfig:
    seq_len: int = 20
    embedding_dim: int = 64
    hidden_dim: int = 128
    latent_dim: int = 64
    num_layers: int = 1
    dropout: float = 0.1
    batch_size: int = 64
    epochs: int = 15
    lr: float = 1e-3
    weight_decay: float = 1e-5
    threshold_quantile: float = 0.98
    max_vocab_size: int = 10000
    min_freq: int = 1
    seed: int = 42
