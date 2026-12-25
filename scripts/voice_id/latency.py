"""Median embedding latency per model on 1 s and 2.5 s of audio, one CPU thread. Noisy on a loaded host: run alone."""

import statistics
import sys
import time

import numpy as np

from onmysayso_voice.speakerid.embedders import MODELS, load_embedder

rng = np.random.default_rng(0)
for m in sys.argv[1:] or list(MODELS):
    emb = load_embedder(m)
    out = []
    for secs in (1.0, 2.5):
        x = (rng.standard_normal(int(16000 * secs)) * 0.05).astype(np.float32)
        emb(x)
        ts = []
        for _ in range(15):
            t0 = time.perf_counter()
            emb(x)
            ts.append((time.perf_counter() - t0) * 1000)
        out.append(f"{statistics.median(ts):.0f} ms @ {secs} s")
    print(m, *out, flush=True)
