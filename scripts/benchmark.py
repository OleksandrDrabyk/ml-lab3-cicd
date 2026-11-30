import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import requests


def main() -> None:
    parser = argparse.ArgumentParser(description="Latency benchmark for KWS API")
    parser.add_argument("--url", required=True, help="Base URL of the API")
    parser.add_argument("--sample", default="samples/yes.wav", help="Path to sample audio")
    parser.add_argument("--n", type=int, default=100, help="Number of benchmark requests")
    parser.add_argument("--warmup", type=int, default=10, help="Number of warmup requests")
    parser.add_argument("--out", required=True, help="Output JSON path")
    args = parser.parse_args()

    predict_url = f"{args.url.rstrip('/')}/predict"
    with open(args.sample, "rb") as f:
        audio_bytes = f.read()

    print(f"Warming up ({args.warmup} requests)...")
    for _ in range(args.warmup):
        resp = requests.post(
            predict_url,
            files={"file": ("sample.wav", audio_bytes, "audio/wav")},
            timeout=10,
        )
        resp.raise_for_status()

    print(f"Running benchmark ({args.n} requests)...")
    latencies = []
    for _ in range(args.n):
        t0 = time.perf_counter()
        resp = requests.post(
            predict_url,
            files={"file": ("sample.wav", audio_bytes, "audio/wav")},
            timeout=10,
        )
        resp.raise_for_status()
        latencies.append((time.perf_counter() - t0) * 1000.0)

    metrics = {
        "mean": round(float(np.mean(latencies)), 2),
        "p50": round(float(np.percentile(latencies, 50)), 2),
        "p95": round(float(np.percentile(latencies, 95)), 2),
    }

    os.makedirs(Path(args.out).parent, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Latency (ms): {metrics}")


if __name__ == "__main__":
    main()