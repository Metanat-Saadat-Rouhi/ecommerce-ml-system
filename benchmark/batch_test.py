import argparse
import time
from pathlib import Path

import requests


def main() -> None:
    parser = argparse.ArgumentParser(description="Approximate batching impact by sending sequential bursts.")
    parser.add_argument("--endpoint", choices=["fraud", "recommend"], default="fraud")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--batch_sizes", nargs="+", type=int, default=[1, 8, 32, 64])
    args = parser.parse_args()

    input_file = Path(f"sample_inputs/{args.endpoint}.json")
    payload = input_file.read_text(encoding="utf-8")
    full_url = f"{args.url}/fraud/predict" if args.endpoint == "fraud" else f"{args.url}/recommend"

    print(f"Endpoint: {args.endpoint}")
    for batch_size in args.batch_sizes:
        start = time.perf_counter()
        for _ in range(batch_size):
            response = requests.post(full_url, data=payload, headers={"Content-Type": "application/json"}, timeout=10)
            response.raise_for_status()
        end = time.perf_counter()
        total_ms = (end - start) * 1000
        avg_per_request = total_ms / batch_size
        print(f"Batch size {batch_size:<4} | total {total_ms:>8.2f} ms | avg/request {avg_per_request:>7.2f} ms")


if __name__ == "__main__":
    main()
