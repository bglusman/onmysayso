# Child speech audio replay (2026-12-19)

This is an **offline experiment** against the same Wyoming STT endpoint used by the calls in use then. It does not alter live recognition, speaker identification, or stored call audio. The aim is to compare the *same* utterance at its original pitch and with controlled changes before deciding whether a second live decode would help.

## First results

| Corpus and reference | Clips | Original WER | Pitch −2 semitones | Pitch −4 semitones | 10% slower, pitch held | 10% resampling down |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [SIAK](https://huggingface.co/datasets/rkarhila/SIAK), ages 4, 5, 7, prompted single words | 12 | 58.3% | 75.0% | 108.3% | 125.0% | 58.3% |
| [SpeechOcean762](https://huggingface.co/datasets/mispeech/speechocean762), ages 6–7, prompted phrases | 20 | 37.0% | 56.8% | 61.7% | 55.6% | 39.5% |

These are tiny, scripted, mostly non-native English samples; SIAK labels are words children were *asked* to repeat, not verified verbatim utterances. WER can exceed 100% when the recognizer inserts words. The pitch-only changes made that recognizer worse here. On the phrase set, median Wyoming transcription time was about 0.25 seconds per variant, and preparing all four variants took about 0.03 seconds per clip after warmup. This measures STT service time, not call capture, VAD, network playout, or end-to-end response latency. No family recordings were used.

The [public-sample fetcher](fetch_public.py) reproduces the selection: four distinct prompted words each from SIAK speakers aged 5, 7 and 4, then the first ten three-word-or-longer SpeechOcean test phrases for each age 6 and 7. It writes two manifests and the audio outside the repository:

```sh
.venv/bin/python evals/child_asr/fetch_public.py --out /private/public-child-replay
```

The result is model- and recording-specific. [Recent Wav2Vec2 work](https://www.isca-archive.org/interspeech_2025/sinha25_interspeech.pdf) found little benefit from conventional pitch changes in one setup, while [formant modification](https://www.sciencedirect.com/science/article/pii/S0167639321001278) helped adult-trained models in another. Neither predicts the effect on a given child.

## Re-run with labelled clips

The [replay script](replay.py) reads WAV or FLAC clips. Keep the manifest, clips and detailed output **outside this repository**. A manifest is a JSON list:

```json
[
  {"audio": "/private/clip-01.wav", "reference": "words an adult heard"}
]
```

Use a reference based on what was actually said, with `unclear` clips kept separate from WER scoring. The script outputs aggregate WER, character error rate and median STT time. `--output` writes per-clip transcripts to a new mode-600 JSON file. It refuses to put the manifest or detailed output inside the repository.

```sh
uv pip install --python .venv/bin/python librosa==1.0.1
.venv/bin/python evals/child_asr/replay.py \
  --manifest /private/child-manifest.json \
  --host STT_HOST --port 10300 \
  --output /private/child-replay.json
```

`librosa` 1.0.1 was released November 12, 2026 and supports the trial's Python 3.12. The newer 1.1.0 requires Python 3.13. This is an optional evaluation dependency, not a live service dependency.

To collect clips of your own, see [the collection protocol](../../docs/voice-id-collection-protocol.md). They can enter this manifest after a person checked the words. Pair each clip with the original call transcript, speaker, microphone distance, whether another voice overlapped, and whether the assistant was speaking. Recordings and labels stay outside the repository.

## Next live evaluation

1. Inspect the full-call recording first: did the child's words reach the microphone, and did VAD split or truncate them? Count capture/segmentation misses separately from recognition errors.
2. Compare original and modified audio on the **same** clips, including clips that the current model got right. Report word error and intended-meaning accuracy by child, age, distance and noise. Include adult clips to catch regressions.
3. Measure an actual two-decode call: time from end of speech to transcript, response start and audible reply. Two serial decodes may add about one STT call; parallel decodes may compete for the same server.
4. If a second decode helps on held-out family clips, design a selector without access to the reference transcript. Agreement and domain plausibility are possible signals; disagreement on device actions or identity should prompt clarification. Keep speaker checks on the **unaltered** audio.

Do not use the public-sample WER above to pick a live pitch setting. Only real clips that parents agreed to can decide it.

## Research follow-up (2026-12-19)

The most promising next comparison is **a child-trained recognizer on the original audio**, rather than another transform of the current recognizer's input. [DrivenData's pasketti-word](https://huggingface.co/drivendata/pasketti-word) is a child-speech fine-tune of Qwen3-ASR-1.7B. Its publisher reports 17% overall WER on its held-out set versus 34% for the Whisper model it compared on the same clips; reported age-specific WER is 31% at ages 3–4 and 11% at ages 5–7. Those results cannot be compared directly with the trial's SpeechOcean numbers or assumed for a given household. The published inference recipe is tested on Linux/NVIDIA with vLLM, so an offline GPU-host replay is the first integration step. The model is an utterance recognizer, not a speaker detector or VAD.

An earlier study of ours already found Qwen3-ASR-1.7B better than Whisper on its child set (21.8% versus about 38% WER). Replay the same family clips through current Wyoming Whisper, regular Qwen3-ASR-1.7B and pasketti-word, then compare transcript, intended meaning, missed speech and latency. These comparisons must use identical audio and labels.

Other useful experiments, in order:

1. Measure capture and VAD first. Preserve the full recording and mark words missed, cut, merged with adult speech or spoken during assistant playback. A more accurate recognizer cannot recover uncaptured words.
2. Test short, relevant vocabulary hints for names and familiar words. The earlier model study found Qwen3-ASR hotwords and Whisper initial prompts helped invented names on a six-item set. Also count false insertions caused by the hint.
3. For hard child-specific pronunciations, compare [pasketti-phonetic](https://huggingface.co/drivendata/pasketti-phonetic) with the parent-confirmed intended words. A sound-level transcript may reveal a repeatable pronunciation pattern; it should not silently rewrite what the child said.
4. Keep a small formant-adjustment experiment as a lower-priority acoustic question. Published adult-trained ASR work found benefits, but modern model and household effects remain unmeasured here.

If two recognizers are run in parallel later, select between them only after a held-out family evaluation of a selector that sees no reference transcript. Preserve the original audio and both hypotheses. Test the real end-of-speech-to-reply time and adult errors, and ask for clarification when conflicting outputs would change an action.
