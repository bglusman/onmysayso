# Child voice training and evaluation

## What it is for

The distinction that matters is **child or adult**, also when a child speaks through an adult's account or several people share one
microphone. Understanding what a child says is the other aim. Telling one child from another is optional. A child's voice must never get
an adult's rights because it came through an adult's account, and an uncertain voice stays unknown.

Without a voice check (`voice_check = "off"` in the call agent) an account alone says who is speaking, so a child who uses an adult's phone counts as
that adult. Nothing measured on synthetic voices or on public recordings of children says how well it works for a given child.

## Collecting examples

In a Matrix call, say "Start child training." The assistant asks for the child's first name, confirms what it heard, and runs five short prompts. After each attempt, an adult says "yes," "no," "unclear," or "skip." After "no," the adult can speak what they believe the child said or meant. "Skip" also works when the child does not respond. "Stop child training" exits at any point. Keep the phone microphone close to the child and wait until the assistant finishes speaking before each attempt.

The mode records each attempt as a WAV clip, the original automatic transcript, the prompt, and the adult's response inside the private full-call recording. It is a collection and labeling mode. It does not yet enroll a voice model or change recognition for later calls. The parent confirmation comes from the same authenticated microphone, so the label is a parental claim for later review, not verified speaker identity.

Use a short set of familiar words, names, ordinary requests, yes/no responses, and a few questions. Include a few pairs that may sound similar for this child. Vary distance and background sound only after a clear near-microphone sample.

After each attempt, the parent can confirm one of three outcomes: the child said the target, said something else (with the parent's best transcription and intended meaning), or did not speak clearly. Preserve the audio and the original ASR result. Parent confirmations are labels for evaluation, not proof that the child produced every target sound. Avoid repeating a target until the transcript happens to match.

Do not force a guessed intended phrase into a transcript. Keep any child-specific pronunciation-to-meaning entries as parent-confirmed, contextual candidates. Ask for clarification when alternatives could change a device action, a person's identity, or a game score. Keep the confirmed child lexicon separate from adult speech.

## Evaluation before enabling live correction

1. Label each recording with speaker, exact words if known, target prompt, microphone distance, and whether the assistant was speaking. Mark unintelligible clips explicitly.
2. Measure capture and speech detection first. Count child utterances audible in raw audio, missed entirely, cut short, or merged with adult speech. A recognizer cannot repair missing audio.
3. Replay identical clips through the current speech service with no prompt and with a short, relevant vocabulary prompt. Compare word error rate, missed words, invented words, and whether the intended meaning or action was correct. Include spontaneous speech and clips held out from the tuning. With more than one child, look at each of them, not only at the sum.
4. Evaluate voice classification separately using real child, adult, and overlapping clips from the household. Measure child-as-adult errors, adult-as-child errors, unknown rates, and missed child speech. The required classifier may output child, adult, mixed, or unknown. Treat an uncertain result as unknown. Do not use a transcript or a parent's prompt as evidence of speaker identity. Distinguishing one child from the other is an optional later experiment.
5. Enable any correction only if it improves held-out results and does not increase confident wrong actions. Preserve raw transcript and a reason for every correction.

Potential prompt vocabulary includes the household's actual names, room names, and devices. Child-specific substitutions must come from confirmed recordings. General developmental patterns such as cluster reduction, final-consonant deletion, and gliding can suggest test pairs, but they are not a substitute for an individual child's evidence.

## Research

- ASHA documents common phonological patterns and variation by age, language, and dialect. https://www.asha.org/practice-portal/clinical-topics/articulation-and-phonology/selected-phonological-patterns/
- A 2024 child speech benchmark found that adult-trained foundation models have substantial performance variation on child speech, and that adaptation can help. https://www.seas.ucla.edu/spapl/paper/Ruchao_IS_2024.pdf
- The Wyoming MLX Whisper server accepts `Transcribe(context={"initial_prompt": ...})`. This is a recognition hint, not a guaranteed dictionary or a correction rule. https://github.com/basnijholt/wyoming-mlx-whisper/releases
