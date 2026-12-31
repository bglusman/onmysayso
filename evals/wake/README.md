# Wake-word false-wake evaluation

Measures how often the microWakeWord models fire on WAV folders of speech, music, and noise that are not meant for the device.

## What this measures (and what it does not)

- Needs a folder of microWakeWord models (`NAME.json` with `NAME.tflite`): pass it with `--models-dir`. None is in this repository; see `deploy/voice-pe-firmware/README.md`.
- Measures the Mac Python run of each `.tflite` model (`pymicro_wakeword`, optional dependency installed separately).
- Reports two counts per cutoff when `--vad-model` is passed:
  - **The wake word alone**: 5-step floating-point mean above the cutoff, with a 2 s cooldown.
  - **As the device counts**: the Voice PE firmware rule — integer cutoff (`int(cutoff * 255)`), 5-step sum strictly above `int(cutoff * 255) * 5`, the voice model also above its cutoff at the same step, and 100 model steps below the cutoff before the next wake (the tool waits 3 s, longer than the firmware's pause of about 1 s, so two wakes within 3 s count as one here).
- Without `--vad-model`, the report prints a warning that counts are for the wake word alone and are higher than on a device.
- Controls passed with `--control` must fire by the device's rule at the model's device cutoff.
- Reports wakes per hour with exact 95% Poisson intervals (zero wakes gives an upper bound, never `0`), and how many files stayed quieter because of the peak limit when normalizing to `--level-dbfs`.
- Does **not** measure the Voice PE's microphone, enclosure, AEC, AGC, room acoustics, or ESPHome firmware timing.

## Voice model (`--vad-model`)

The voice model used on Voice PE is `vad` from <https://github.com/esphome/micro-wake-word-models>. Check the licence in that repository before downloading or using it; the model is not kept in this repository.

## Running with MUSAN

Download MUSAN (CC BY 4.0) from <https://www.openslr.org/17/> and unpack it outside the repository:

```bash
python -m evals.wake.run \
  --models-dir /path/to/models \
  --set speech=/path/to/musan/speech \
  --set music=/path/to/musan/music \
  --set noise=/path/to/musan/noise \
  --vad-model /path/to/vad.json \
  --control on_my_say_so=/path/to/control.wav \
  --output-json /tmp/wake-report.json \
  --output-md /tmp/wake-report.md
```

- Pass `--extra-model stop=/path/to/stop.json` to include another model.
- Pass `--limit-hours H` and `--seed S` for a quick reproducible sample.
- Pass `--dump-wakes /tmp/wakes.jsonl` only for your own listening; paths inside the repository (including another letter case) or any git repository/worktree are refused. Each row includes `device_counted` when `--vad-model` is passed.

## Privacy

- Recordings of a home stay out of the repository. Only aggregate counts leave the machine.
