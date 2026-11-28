# vibevoice.cpp

A C++ runtime on [ggml](https://github.com/ggml-org/ggml) for Microsoft's
[VibeVoice](https://github.com/microsoft/VibeVoice) text-to-speech models,
with a command-line tool and a flat C API. No Python at build or run time.

This repository is derived from
[mudler/vibevoice.cpp](https://github.com/mudler/vibevoice.cpp) by Ettore Di
Giacinto (MIT licence, kept in [LICENSE](LICENSE); its history is kept here up
to commit `000e372`). The changes since then: the Python conversion and
reference tooling is removed, the speech decoder and the diffusion head are
faster on CUDA, and the defaults for VibeVoice-Realtime-0.5B are 5 diffusion
steps at cfg 1.5. Models are taken ready-made as GGUF files; this repository
does not convert them.

## Model used

All figures below were measured with:

- VibeVoice-Realtime-0.5B, the `q8_0` GGUF `vibevoice-realtime-0.5B-q8_0.gguf`
  with `tokenizer.gguf` and the voice `voice-en-Emma.gguf`, all from
  [huggingface.co/mudler/vibevoice.cpp-models](https://huggingface.co/mudler/vibevoice.cpp-models)
- an 8 GB GPU (CUDA)

The 1.5B and ASR models were not measured here; the 1.5B defaults are
unchanged (20 steps, cfg 1.3).

## Recommended settings

For VibeVoice-Realtime-0.5B: `--steps 5 --cfg 1.5`. These are the defaults,
and the settings of Microsoft's own realtime demo.

## Flaws found in upstream

- At the upstream default of 20 diffusion steps, the realtime model garbles
  numbers when cfg changes slightly (1.2999 against 1.3001, 1.4999 against
  1.5001). At 5 steps the numbers came out right in 8 of 8 such runs.
- The bundled ggml's CUDA `conv_transpose_1d` scanned every input sample for
  each output sample; the speech decoder alone took 204 s per minute of
  audio. This repository moves ggml to the upstream commit with the fix
  (`af684904`) and computes the decoder's transposed convolutions as one
  matrix product plus an overlap-add.

## Speed

One English passage of 114 words, voice en-Emma, `--seed 1 --max-frames
2000`, each run once on the GPU above. Seconds of wall time per minute of
audio, model load included; word match is the share of the passage's words
that Whisper large-v3-turbo heard in the result.

| Build | Steps / cfg | s per minute of audio | Word match |
|---|---|---:|---:|
| upstream `000e372` | 20 / 1.3 | 207.0 | 0.93 |
| upstream `000e372` | 5 / 1.5 | 188.3 | 0.79 |
| this repository | 20 / 1.3 | 19.3 | 0.93 |
| this repository | 5 / 1.5 | 15.6 | 0.94 |

Besides the ggml fix: the speech decoder runs in pieces of 12 frames when
the whole audio is returned, the language model's key/value cache is kept in
F16 when flash attention is available, the diffusion head computes its
conditioning once per frame and reuses its step graphs, and CUDA graphs are
on.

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
base=https://huggingface.co/mudler/vibevoice.cpp-models/resolve/main
mkdir -p models
for f in vibevoice-realtime-0.5B-q8_0.gguf tokenizer.gguf voice-en-Emma.gguf; do
  curl -fL -o "models/$f" "$base/$f"
done

./build/bin/vibevoice-cli tts \
  --model models/vibevoice-realtime-0.5B-q8_0.gguf \
  --tokenizer models/tokenizer.gguf \
  --voice models/voice-en-Emma.gguf \
  --text "Hello, this is a short test of the speech system." \
  --out hello.wav
```

`--max-frames` caps the length (default 200 frames, about 27 seconds of
audio); raise it for longer text. `vibevoice-cli help` lists every option.

From another program, the C API in
[`include/vibevoice_capi.h`](include/vibevoice_capi.h) does the same:
`vv_capi_load` once, then `vv_capi_tts` (a WAV file) or `vv_capi_tts_stream`
(16-bit PCM handed to a callback window by window).

## Tests

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DVIBEVOICE_GGML_CUDA=ON \
  -DVIBEVOICE_BUILD_TESTS=ON -DVIBEVOICE_TEST_LARGE=ON
cmake --build build -j 4
VIBEVOICE_TTS_MODEL=models/vibevoice-realtime-0.5B-q8_0.gguf \
VIBEVOICE_MODEL=models/vibevoice-realtime-0.5B-q8_0.gguf \
VIBEVOICE_TOKENIZER=models/tokenizer.gguf \
VIBEVOICE_VOICE=models/voice-en-Emma.gguf \
  ctest --test-dir build --output-on-failure
```

A test whose model is not set skips.

## Licence

MIT, see [LICENSE](LICENSE): Copyright 2026 Ettore Di Giacinto, the author of
the upstream project. The model weights stay under Microsoft's licence for
[VibeVoice](https://huggingface.co/microsoft/VibeVoice-Realtime-0.5B).
