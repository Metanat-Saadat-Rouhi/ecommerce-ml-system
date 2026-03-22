import argparse
import statistics
import time
from pathlib import Path

import requests


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure single-request API latency.")
    parser.add_argument("--endpoint", choices=["fraud", "recommend"], default="fraud")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--runs", type=int, default=50)
    args = parser.parse_args()

    input_file = Path(f"sample_inputs/{args.endpoint}.json")
    payload = input_file.read_text(encoding="utf-8")
    full_url = f"{args.url}/fraud/predict" if args.endpoint == "fraud" else f"{args.url}/recommend"

    times = []
    for _ in range(args.runs):
        start = time.perf_counter()
        response = requests.post(full_url, data=payload, headers={"Content-Type": "application/json"}, timeout=10)
        end = time.perf_counter()
        response.raise_for_status()
        times.append((end - start) * 1000)

    print(f"Endpoint: {args.endpoint}")
    print(f"Average latency: {statistics.mean(times):.2f} ms")
    print(f"Median latency:  {statistics.median(times):.2f} ms")
    print(f"Min latency:     {min(times):.2f} ms")
    print(f"Max latency:     {max(times):.2f} ms")


if __name__ == "__main__":
    main()
