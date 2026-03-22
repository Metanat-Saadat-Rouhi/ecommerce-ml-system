import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure concurrent throughput.")
    parser.add_argument("--endpoint", choices=["fraud", "recommend"], default="fraud")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    input_file = Path(f"sample_inputs/{args.endpoint}.json")
    payload = input_file.read_text(encoding="utf-8")
    full_url = f"{args.url}/fraud/predict" if args.endpoint == "fraud" else f"{args.url}/recommend"

    def send_once() -> int:
        response = requests.post(full_url, data=payload, headers={"Content-Type": "application/json"}, timeout=15)
        response.raise_for_status()
        return response.status_code

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(send_once) for _ in range(args.requests)]
        for future in as_completed(futures):
            future.result()
    end = time.perf_counter()

    total = end - start
    print(f"Endpoint: {args.endpoint}")
    print(f"Requests: {args.requests}")
    print(f"Workers:  {args.workers}")
    print(f"Total time: {total:.2f} s")
    print(f"Requests/sec: {args.requests / total:.2f}")


if __name__ == "__main__":
    main()
