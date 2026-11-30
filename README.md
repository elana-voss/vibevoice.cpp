# vibevoice.cpp

A C++ runtime on [ggml](https://github.com/ggml-org/ggml) for Microsoft's
[VibeVoice](https://github.com/microsoft/VibeVoice) text-to-speech models,
with a command-line tool and a flat C API. No Python at build or run time.

This repository is derived from
[mudler/vibevoice.cpp](https://github.com/mudler/vibevoice.cpp) by Ettore Di
Giacinto (MIT licence, kept in [LICENSE](LICENSE); its history is kept here up
to commit `000e372`). The changes since then: the Python conversion and
reference tooling is removed, the speech decoder and the diffusion head are
faster on CUDA, it reads the VibeVoice-1.5B file published for audio.cpp and
clones a voice with it, the 1.5B generates speech as Microsoft's code does,
both models default to 5 diffusion steps at cfg 1.5 with seed 1234, and a
render's length limit is each model's own. Models are taken ready-made as GGUF
files; there is no conversion step.

## Models

It reads both GGUF file formats in use for VibeVoice, so each of these files
loads as downloaded:

- VibeVoice-Realtime-0.5B, `vibevoice-realtime-0.5B-q8_0.gguf` from
  [huggingface.co/mudler/vibevoice.cpp-models](https://huggingface.co/mudler/vibevoice.cpp-models),
  with a voice file from the same place (the figures below use
  `voice-en-Emma.gguf`)
- VibeVoice-1.5B, `VibeVoice-1.5B-GGUF/vibevoice-1.5b-q8_0.gguf` from
  [huggingface.co/audio-cpp/audio.cpp-gguf](https://huggingface.co/audio-cpp/audio.cpp-gguf),
  which clones a voice from a short recording (`--ref-audio`)
- `tokenizer.gguf` from
  [huggingface.co/mudler/vibevoice.cpp-models](https://huggingface.co/mudler/vibevoice.cpp-models),
  needed by both

All figures below were measured with these files on an 8 GB GPU (CUDA).

## Default settings

Both models default to `--steps 5 --cfg 1.5 --seed 1234`; these are the
settings for proper rendering out of the box. 5 steps at cfg 1.5 are the
settings of Microsoft's own realtime demo.

What Whisper heard with the defaults, on the English passage below (a time,
a date, a sum in pounds, a percentage, page numbers):

- Realtime-0.5B, voice en-Emma: every number right, word match 0.72
  (Whisper wrote this render's numbers out in words, which the match counts
  as misses).
- 1.5B, a 3.5 s reference recording: every number right, word match 0.96.
  Over ten earlier 1.5B renders with other seeds (seeds 1 to 6 at 5 steps, cfg 1.5;
  seeds 1234, 1 and 2 at 20 steps, cfg 1.3), "4.5%" came out as "4-5%" once
  (20 steps, cfg 1.3, seed 1) and "pages 214 to 219" as "pages 2119" once
  (5 steps, cfg 1.5, seed 6); the time "10:45" was right in all ten.

A render ends when the model ends its speech, at the latest at the length
limit Microsoft's code sets for the model: for the Realtime-0.5B its positions
less the prompt; for the 1.5B also at most twice the prompt. `--max-frames N`
overrides that limit; for the 1.5B it counts generation steps, its speech
start and end markers included.

## Flaws found in upstream

- At the upstream default of 20 diffusion steps, the realtime model garbles
  numbers when cfg changes slightly (1.2999 against 1.3001, 1.4999 against
  1.5001). At 5 steps the numbers came out right in 8 of 8 such runs.
- The bundled ggml's CUDA `conv_transpose_1d` scanned every input sample for
  each output sample; the speech decoder alone took 204 s per minute of
  audio. This repository moves ggml to the upstream commit with the fix
  (`af684904`) and computes the decoder's transposed convolutions as one
  matrix product plus an overlap-add.
- Upstream stops every render after 200 speech frames by default, about 27
  seconds of audio, where Microsoft's code sets a limit per model
  ([issue 11](https://github.com/localai-org/vibevoice.cpp/issues/11)).
- Upstream's 1.5B generation differs from Microsoft's: the prompt's lines
  are not written as Microsoft's processor writes them, the reference voice
  is not sampled and scaled as Microsoft's, the guidance branch without the
  text is not Microsoft's, the next token is not chosen among the same
  four, and each new frame is fed back without being decoded and encoded
  again. With the 1.5B file above and that generation, the time "10:45" was
  heard wrong in 5 of 10 renders and "4.5%" in 3 of 10; generating as
  Microsoft's does, 0 of 10 and 1 of 10.

## Speed

One English passage of 114 words (two sentences of prose, then a time, a
date, a sum in pounds, a percentage and page numbers), each run once on the
GPU above. Seconds of wall time per minute of audio, model load included;
word match is the share of the passage's words that Whisper large-v3-turbo
heard in the result. Realtime-0.5B with the voice en-Emma; 1.5B with a 3.5 s
reference recording. The upstream rows and the first two of this repository
ran with `--seed 1 --max-frames 2000`, the others with the defaults' seed
1234 to the model's own limit.

| Build | Model | Steps / cfg | s per minute of audio | Word match |
|---|---|---|---:|---:|
| upstream `000e372` | Realtime-0.5B | 20 / 1.3 | 207.0 | 0.93 |
| upstream `000e372` | Realtime-0.5B | 5 / 1.5 | 188.3 | 0.79 |
| this repository | Realtime-0.5B | 20 / 1.3 | 10.9 | 0.96 |
| this repository | Realtime-0.5B | 5 / 1.5 | 9.2 | 0.73 |
| this repository | Realtime-0.5B | 5 / 1.5 (default) | 9.2 | 0.72 |
| this repository | 1.5B | 5 / 1.5 (default) | 22.8 | 0.96 |
| this repository | 1.5B | 20 / 1.3 | 24.2 | 0.91 |

In this repository's rows, a word match under 0.8 comes from Whisper writing
the numbers out in words, which the match counts as misses; the numbers
themselves were read right. The card's memory peaked at 2302 MiB for the Realtime-0.5B default
and at 3718 MiB for the 1.5B default. audio.cpp, with the same 1.5B file at
5 steps, cfg 1.5, took 22.9 s per minute and 3796 MiB.

## Build

Needs CMake 3.18 or newer, a C++17 compiler and, for the GPU, the CUDA
toolkit.

```bash
git clone --recursive <this repository> vibevoice.cpp
cd vibevoice.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DVIBEVOICE_GGML_CUDA=ON
cmake --build build -j 4
```

Without `-DVIBEVOICE_GGML_CUDA=ON` it builds for the CPU.

## Usage

```bash
mudler=https://huggingface.co/mudler/vibevoice.cpp-models/resolve/main
mkdir -p models
for f in vibevoice-realtime-0.5B-q8_0.gguf tokenizer.gguf voice-en-Emma.gguf; do
  curl -fL -o "models/$f" "$mudler/$f"
done

./build/bin/vibevoice-cli tts \
  --model models/vibevoice-realtime-0.5B-q8_0.gguf \
  --tokenizer models/tokenizer.gguf \
  --voice models/voice-en-Emma.gguf \
  --text "Hello, this is a short test of the speech system." \
  --out hello.wav
```

Cloning a voice with the 1.5B: `--ref-audio` takes a WAV of a few seconds
of the voice to clone (another sample rate is converted to 24 kHz, stereo
mixed to mono).

```bash
curl -fL -o models/vibevoice-1.5b-q8_0.gguf \
  https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VibeVoice-1.5B-GGUF/vibevoice-1.5b-q8_0.gguf

./build/bin/vibevoice-cli tts \
  --model models/vibevoice-1.5b-q8_0.gguf \
  --tokenizer models/tokenizer.gguf \
  --ref-audio my_voice.wav \
  --text-file chapter.txt \
  --out chapter.wav
```

With several `--ref-audio` files, one per speaker, the text gives each line
as `Speaker 0: ...`, `Speaker 1: ...`. `vibevoice-cli help` lists every
option.

From another program, the C API in
[`include/vibevoice_capi.h`](include/vibevoice_capi.h) does the same:
`vv_capi_load` once, then `vv_capi_tts` (a WAV file), `vv_capi_tts_wav_buffer`
(the same WAV in memory) or `vv_capi_tts_stream` (16-bit PCM handed to a
callback window by window).

## Tests

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DVIBEVOICE_GGML_CUDA=ON \
  -DVIBEVOICE_BUILD_TESTS=ON -DVIBEVOICE_TEST_LARGE=ON
cmake --build build -j 4
VIBEVOICE_TTS_MODEL=models/vibevoice-realtime-0.5B-q8_0.gguf \
VIBEVOICE_TOKENIZER=models/tokenizer.gguf \
VIBEVOICE_VOICE=models/voice-en-Emma.gguf \
VIBEVOICE_VOICE_B=models/voice-en-Carter_man.gguf \
VIBEVOICE_TTS_15B_MODEL=models/vibevoice-1.5b-q8_0.gguf \
VIBEVOICE_REF_WAV=voice.wav \
  ctest --test-dir build --output-on-failure
```

`VIBEVOICE_VOICE_B` is a second voice, `VIBEVOICE_REF_WAV` the 1.5B's
reference voice (a WAV). A test whose files are not set skips, naming them.

## Licence

MIT, see [LICENSE](LICENSE): Copyright 2026 Ettore Di Giacinto, the author of
the upstream project. The model weights stay under Microsoft's licence for
[VibeVoice](https://huggingface.co/microsoft/VibeVoice-Realtime-0.5B).
The build fetches [libsoxr](https://sourceforge.net/projects/soxr/) 0.1.3, which
converts a reference voice to 24 kHz; it stays a separate shared library under
its own licence, the LGPL 2.1. It also fetches
[nlohmann/json](https://github.com/nlohmann/json) 3.12.0 (MIT), compiled into
the library, which reads the configuration inside audio.cpp's model files.
