import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler


def normalize_line(line: str) -> str:
    line = line.strip().lower()
    line = re.sub(r"\d{2,}", "<num>", line)
    line = re.sub(r"0x[0-9a-f]+", "<hex>", line)
    line = re.sub(r"\s+", " ", line)
    return line


def tokenize(line: str) -> List[str]:
    return re.findall(r"[a-zA-Z_<>\-/\.]+", line)


@dataclass
class Vocab:
    token_to_id: Dict[str, int]
    id_to_token: Dict[int, str]
    pad_token: str = "<pad>"
    unk_token: str = "<unk>"

    @property
    def pad_id(self) -> int:
        return self.token_to_id[self.pad_token]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[self.unk_token]

    def encode(self, tokens: List[str]) -> List[int]:
        return [self.token_to_id.get(t, self.unk_id) for t in tokens]


def build_vocab(lines: List[str], max_vocab_size: int = 10000, min_freq: int = 1) -> Vocab:
    counter: Counter = Counter()
    for line in lines:
        counter.update(tokenize(normalize_line(line)))

    base_tokens = ["<pad>", "<unk>"]
    most_common = [
        t for t, c in counter.most_common(max_vocab_size - len(base_tokens)) if c >= min_freq
    ]
    all_tokens = base_tokens + most_common
    token_to_id = {t: i for i, t in enumerate(all_tokens)}
    id_to_token = {i: t for t, i in token_to_id.items()}
    return Vocab(token_to_id=token_to_id, id_to_token=id_to_token)


def line_to_feature(line: str, vocab: Vocab, token_cap: int = 12) -> np.ndarray:
    tokens = tokenize(normalize_line(line))[:token_cap]
    ids = vocab.encode(tokens)
    if not ids:
        ids = [vocab.pad_id]
    feature = np.array(
        [
            len(tokens),
            float(np.mean(ids)),
            float(np.std(ids)) if len(ids) > 1 else 0.0,
            float(np.max(ids)),
            float(np.min(ids)),
        ],
        dtype=np.float32,
    )
    return feature


def build_feature_matrix(lines: List[str], vocab: Vocab) -> np.ndarray:
    feats = [line_to_feature(line, vocab) for line in lines]
    return np.vstack(feats).astype(np.float32)


def build_sequences(features: np.ndarray, seq_len: int) -> np.ndarray:
    if len(features) < seq_len:
        raise ValueError(f"样本不足，至少需要 {seq_len} 行日志。")
    seqs = [features[i : i + seq_len] for i in range(len(features) - seq_len + 1)]
    return np.stack(seqs).astype(np.float32)


def fit_transform_scaler(features: np.ndarray) -> Tuple[np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features).astype(np.float32)
    return scaled, scaler


def transform_scaler(features: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    return scaler.transform(features).astype(np.float32)
