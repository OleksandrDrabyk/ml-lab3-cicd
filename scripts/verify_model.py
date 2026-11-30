import argparse
import json
import os
import sys
from pathlib import Path

import requests


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify model on golden samples")
    parser.add_argument("--url", required=True, help="Base URL of the API")
    parser.add_argument("--expected", required=True, help="Path to expected.json")
    parser.add_argument("--out", required=True, help="Output JSON path")
    args = parser.parse_args()

    expected_path = Path(args.expected)
    samples_dir = expected_path.parent
    predict_url = f"{args.url.rstrip('/')}/predict"

    with open(expected_path, "r", encoding="utf-8") as f:
        expected = json.load(f)

    results = []
    passed = 0

    for filename, exp_label in expected.items():
        file_path = samples_dir / filename
        with open(file_path, "rb") as audio:
            resp = requests.post(
                predict_url,
                files={"file": (filename, audio, "audio/wav")},
                timeout=10,
            )
        resp.raise_for_status()
        data = resp.json()
        pred_label = data.get("label")
        ok = pred_label == exp_label
        if ok:
            passed += 1
        results.append(
            {
                "file": filename,
                "expected": exp_label,
                "predicted": pred_label,
                "confidence": data.get("confidence"),
                "passed": ok,
            }
        )

    summary = {
        "passed": passed,
        "total": len(expected),
        "details": results,
    }

    os.makedirs(Path(args.out).parent, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Golden samples passed: {passed}/{len(expected)}")
    if passed < len(expected):
        sys.exit(1)


if __name__ == "__main__":
    main()