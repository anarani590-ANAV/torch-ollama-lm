"""Smoke-test a locally served Ollama model over its generate API."""

import json
import os
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def main() -> int:
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    model = os.environ.get("OLLAMA_MODEL", "torch-ollama-lm")
    request = Request(
        f"{host}/api/generate",
        data=json.dumps(
            {
                "model": model,
                "prompt": "In one sentence, what does PyTorch do?",
                "stream": False,
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=120) as response:
            result = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError) as error:
        print(f"Ollama request failed: {error}", file=sys.stderr)
        return 1

    text = result.get("response")
    if not isinstance(text, str) or not text.strip():
        print("Ollama returned an empty or invalid response", file=sys.stderr)
        return 1
    print(text.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
