"""Python application for the bundled Rust tokenizer and consciousness module."""
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
BINARY = pathlib.Path(os.environ.get("VRE_MODULE_BIN", ROOT / "target" / "debug" / "vre-tokenizer-consciousness"))


def run(text="", concepts=(), query=None, relations=()):
    request = {"text": text, "concepts": list(concepts), "query": query, "relations": list(relations)}
    result = subprocess.run([str(BINARY)], input=json.dumps(request, ensure_ascii=False),
                            text=True, capture_output=True, check=True)
    return json.loads(result.stdout)


if __name__ == "__main__":
    text = sys.argv[1] if len(sys.argv) > 1 else "amber fox"
    print(json.dumps(run(text, [text, "blue moon"], text), indent=2, ensure_ascii=False))
