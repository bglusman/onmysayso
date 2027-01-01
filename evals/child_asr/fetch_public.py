"""Fetch the small public child-speech samples used in the replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import requests

SIAK_API = "https://huggingface.co/api/datasets/rkarhila/SIAK/tree/main/flac/train"
SIAK_FILE = "https://huggingface.co/datasets/rkarhila/SIAK/resolve/main/"
OCEAN_API = "https://datasets-server.huggingface.co/rows"


def get_json(url: str, *, params: dict | None = None) -> dict | list:
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def save_audio(url: str, path: Path) -> None:
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    path.write_bytes(response.content)


def fetch_siak(directory: Path) -> list[dict[str, str]]:
    rows = []
    for speaker in ("train00", "train06", "train07"):
        entries = get_json(f"{SIAK_API}/{speaker}", params={"limit": 1000})
        seen = set()
        for item in entries:
            source = item["path"]
            target = source.rsplit("_", 1)[-1].removesuffix(".flac").replace("-", " ")
            if target in seen or item.get("size", 0) < 9000:
                continue
            seen.add(target)
            path = directory / f"word_{len(rows):02d}.flac"
            save_audio(SIAK_FILE + source, path)
            rows.append({"audio": str(path), "reference": target})
            if len(seen) == 4:
                break
    return rows


def fetch_ocean(directory: Path) -> list[dict[str, str]]:
    rows = []
    counts = {6: 0, 7: 0}
    for offset in range(0, 500, 100):
        page = get_json(OCEAN_API, params={
            "dataset": "mispeech/speechocean762", "config": "default", "split": "test",
            "offset": offset, "length": 100,
        })
        assert isinstance(page, dict)
        for entry in page["rows"]:
            item = entry["row"]
            age = item.get("age")
            if age not in counts or counts[age] >= 10 or len(item["text"].split()) < 3:
                continue
            path = directory / f"phrase_{len(rows):02d}.wav"
            save_audio(item["audio"][0]["src"], path)
            rows.append({"audio": str(path), "reference": item["text"]})
            counts[age] += 1
        if all(n == 10 for n in counts.values()):
            break
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new directory outside the repository")
    args = parser.parse_args()
    directory = args.out.expanduser().resolve()
    if directory.is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error("public audio samples must stay outside the repository")
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, rows in (("siak", fetch_siak(directory)), ("phrases", fetch_ocean(directory))):
        if len(rows) != {"siak": 12, "phrases": 20}[name]:
            raise RuntimeError(f"expected sample count changed for {name}: {len(rows)}")
        (directory / f"{name}.json").write_text(json.dumps(rows, indent=2))
        print(f"{name}: {len(rows)} clips")


if __name__ == "__main__":
    main()
