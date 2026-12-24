"""Run on the user's laptop with StudyVault's M1 server running."""
import json
from pathlib import Path
import statistics

import httpx

MODELS = ("qwen3:4b", "qwen3.5:4b")
PROMPTS = (
    "Explain paging versus segmentation in 100 words or less; include one advantage of each.",
    "In a BST, insert 50, 30, 70, 20 and 40. Give the inorder traversal and explain its order.",
    "Explain TCP slow start in 100 words or less and distinguish it from congestion avoidance.",
)


def main():
    results = {}
    with httpx.Client(base_url="http://127.0.0.1:8000", timeout=190, trust_env=False) as client:
        for model in MODELS:
            print(f"Warming up {model}...", flush=True)
            warmup = client.post("/api/model-test", json={"model":model, "prompt":"Reply with OK."})
            warmup.raise_for_status()
            rows = []
            for prompt in PROMPTS:
                response = client.post("/api/model-test", json={"model":model, "prompt":prompt})
                response.raise_for_status()
                item = {"prompt":prompt, **response.json()}
                rows.append(item)
                print(f"{model}: {item['wall_seconds']}s, {item['generation_tokens_per_second']} tokens/s", flush=True)
            results[model] = {"warmup":warmup.json(), "runs":rows,
                              "median_wall_seconds":statistics.median(row["wall_seconds"] for row in rows)}
    Path("benchmark-results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved benchmark-results.json. Review response accuracy manually; latency alone is not quality.")


if __name__ == "__main__":
    main()
