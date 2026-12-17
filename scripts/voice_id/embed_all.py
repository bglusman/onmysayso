"""Embed every test/enroll clip of the synthetic family under every condition. Cache: RUN/emb/<model>.npz.

Run with ~/onmysayso-data/venv-speech/bin/python (PYTHONPATH=libs/librarian-voice/src). One model per invocation.
"""

from __future__ import annotations

import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
import augment  # noqa: E402
from family import RUN  # noqa: E402

from librarian_voice.speakerid.embedders import load_embedder  # noqa: E402


LIGHT = ["clean", "far_field", "tv_10db", "living_room", *augment.CROPS]  # model comparison under load


def main(model: str, light: bool = False) -> None:
    rows = [json.loads(line) for line in (RUN / "manifest.jsonl").open()]
    pool = [sf.read(r["file"], dtype="float32")[0] for r in rows if r["role"] == "tv"]
    emb = load_embedder(model)
    out = RUN / "emb" / f"{model}{'_light' if light else ''}.npz"
    keys, vecs, durs, ms = [], [], [], []
    for r in rows:
        if r["role"] == "tv":
            continue
        x = sf.read(r["file"], dtype="float32")[0]
        conds = ["clean"] if r["split"] == "enroll" else (LIGHT if light else augment.CONDITIONS)
        for c in conds:
            rng = np.random.default_rng(zlib.crc32(f'{r["spk"]}|{r["split"]}|{r["i"]}|{c}'.encode()))
            y = augment.apply(c, x, pool, rng)
            t0 = time.perf_counter()
            v = emb(y)
            ms.append((time.perf_counter() - t0) * 1000)
            keys.append(f'{r["spk"]}|{r["split"]}|{r["i"]}|{c}')
            vecs.append(v)
            durs.append(len(y) / 16000)
    np.savez(out, keys=np.array(keys), vecs=np.stack(vecs), durs=np.array(durs), ms=np.array(ms))
    print(model, len(keys), "embeds; mean ms", round(float(np.mean(ms)), 1), "p95", round(float(np.percentile(ms, 95)), 1))


if __name__ == "__main__":
    main(sys.argv[1], light="--light" in sys.argv)
