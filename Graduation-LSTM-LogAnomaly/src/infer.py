import argparse
import os
from typing import List

from src.detector import LogAnomalyDetector
from src.utils.io_utils import ensure_dir


def read_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_file", type=str, required=True)
    parser.add_argument("--seq_len", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    lines = read_lines(args.log_file)
    detector = LogAnomalyDetector(checkpoints_dir="checkpoints", device=args.device)
    result = detector.detect(lines=lines, seq_len=args.seq_len)
    df = result.to_dataframe()
    ensure_dir("reports")
    out_file = os.path.join("reports", "infer_result.csv")
    df.to_csv(out_file, index=False, encoding="utf-8")
    print(f"[Done] saved inference result: {out_file}")
    print(df.head(10))


if __name__ == "__main__":
    main()
