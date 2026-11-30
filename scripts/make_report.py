import argparse
import json
import os
from pathlib import Path


def load_json(path: Path) -> dict:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Markdown report from metrics")
    parser.add_argument("--metrics", required=True, help="Directory with verify/latency JSONs")
    parser.add_argument("--artifacts", default="artifacts", help="Directory with train metrics.json")
    parser.add_argument("--out", required=True, help="Output Markdown file path")
    args = parser.parse_args()

    m_dir = Path(args.metrics)
    a_dir = Path(args.artifacts)

    train_m = load_json(a_dir / "metrics.json")
    verify_m = load_json(m_dir / "verify.json")
    latency_m = load_json(m_dir / "latency.json")

    commit = os.getenv("GITHUB_SHA", "local")[:7]
    event = os.getenv("GITHUB_EVENT_NAME", "local")

    lines = [
        "## ML Pipeline Report",
        "",
        f"- **Commit:** `{commit}`",
        f"- **Event:** `{event}`",
        f"- **Epochs:** `{train_m.get('epochs', 'N/A')}`",
        f"- **Accuracy:** `{train_m.get('accuracy', 'N/A')}%`",
        f"- **Model size:** `{train_m.get('model_size_kb', 'N/A')} KB`",
        "",
        "### Verification & Latency",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Golden samples | {verify_m.get('passed', 'N/A')} / {verify_m.get('total', 'N/A')} |",
        f"| Latency mean | {latency_m.get('mean', 'N/A')} ms |",
        f"| Latency p50 | {latency_m.get('p50', 'N/A')} ms |",
        f"| Latency p95 | {latency_m.get('p95', 'N/A')} ms |",
    ]

    os.makedirs(Path(args.out).parent, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()