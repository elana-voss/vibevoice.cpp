#!/usr/bin/env python3
"""Render the 0.5B's and the 1.5B's default CLI output, or compare two renders.

A refactor that must not change what the user hears is checked with it:
render once before ("render before"), once after ("render after"), then
"compare before after" says whether every sample is equal.

  render_compare.py render <tag>  [--out DIR]
  render_compare.py compare <tag_a> <tag_b> [--out DIR]

Inputs come from the environment, as the model tests read them, or flags:
  VIBEVOICE_CLI            vibevoice-cli executable  (--cli)
  VIBEVOICE_TOKENIZER      tokenizer.gguf            (--tokenizer)
  VIBEVOICE_TTS_MODEL      0.5B realtime model gguf  (--model)
  VIBEVOICE_VOICE          0.5B voice gguf           (--voice)
  VIBEVOICE_TTS_15B_MODEL  1.5B model gguf           (--model-15b)
  VIBEVOICE_REF_WAV        1.5B reference voice wav  (--ref-wav)
  VIBEVOICE_RENDER_OUT     output folder             (--out)

A render writes 05b_<tag>.wav, 15b_<tag>.wav and their logs into the output
folder. A compare writes compare_<a>_<b>.txt (one row per model: samples,
rate, differing samples, largest difference) and prints one line per model;
it exits 0 only when both pairs are equal sample for sample.
"""
import argparse
import os
import subprocess
import sys
import wave

TEXT = "The old lighthouse keeper climbed the stairs before dawn."
MODELS = ("05b", "15b")


def need(value, name):
    if not value:
        sys.exit(f"missing {name}: set it in the environment or pass its flag")
    return value


def render(a, tag):
    cli = need(a.cli, "VIBEVOICE_CLI")
    tok = need(a.tokenizer, "VIBEVOICE_TOKENIZER")
    runs = {
        "05b": ["--model", need(a.model, "VIBEVOICE_TTS_MODEL"),
                "--voice", need(a.voice, "VIBEVOICE_VOICE")],
        "15b": ["--model", need(a.model_15b, "VIBEVOICE_TTS_15B_MODEL"),
                "--ref-audio", need(a.ref_wav, "VIBEVOICE_REF_WAV")],
    }
    for name in MODELS:
        wav = os.path.join(a.out, f"{name}_{tag}.wav")
        log = os.path.join(a.out, f"{name}_{tag}.log")
        cmd = [cli, "tts", "--tokenizer", tok, *runs[name],
               "--text", TEXT, "--out", wav]
        with open(log, "w", encoding="utf-8") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
        if rc != 0 or not os.path.isfile(wav):
            sys.exit(f"{name}: render failed (exit {rc}), see {log}")
        print(f"{name}: {wav}")
    return 0


def samples(path):
    with wave.open(path, "rb") as w:
        return w.getframerate(), w.getsampwidth(), w.readframes(w.getnframes())


def compare_pair(pa, pb):
    ra, wa, da = samples(pa)
    rb, wb, db = samples(pb)
    if (ra, wa) != (rb, wb):
        return f"format differs: {ra} Hz/{wa} B vs {rb} Hz/{wb} B", False
    n = min(len(da), len(db)) // wa
    diff, top = 0, 0
    for i in range(n):
        x = int.from_bytes(da[i * wa:(i + 1) * wa], "little", signed=True)
        y = int.from_bytes(db[i * wa:(i + 1) * wa], "little", signed=True)
        if x != y:
            diff += 1
            top = max(top, abs(x - y))
    la, lb = len(da) // wa, len(db) // wa
    ok = diff == 0 and la == lb
    return f"samples {la}/{lb} rate {ra} differing {diff} max_diff {top}", ok


def compare(a, ta, tb):
    rows, all_ok = [], True
    for name in MODELS:
        pa = os.path.join(a.out, f"{name}_{ta}.wav")
        pb = os.path.join(a.out, f"{name}_{tb}.wav")
        text, ok = compare_pair(pa, pb)
        all_ok &= ok
        rows.append(f"{name}\t{'EQUAL' if ok else 'DIFFERENT'}\t{text}")
    table = os.path.join(a.out, f"compare_{ta}_{tb}.txt")
    with open(table, "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    for r in rows:
        print(r)
    return 0 if all_ok else 1


def main():
    env = os.environ.get
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("action", choices=("render", "compare"))
    p.add_argument("tags", nargs="+")
    p.add_argument("--cli", default=env("VIBEVOICE_CLI"))
    p.add_argument("--tokenizer", default=env("VIBEVOICE_TOKENIZER"))
    p.add_argument("--model", default=env("VIBEVOICE_TTS_MODEL"))
    p.add_argument("--voice", default=env("VIBEVOICE_VOICE"))
    p.add_argument("--model-15b", default=env("VIBEVOICE_TTS_15B_MODEL"))
    p.add_argument("--ref-wav", default=env("VIBEVOICE_REF_WAV"))
    p.add_argument("--out", default=env("VIBEVOICE_RENDER_OUT"))
    a = p.parse_args()
    need(a.out, "VIBEVOICE_RENDER_OUT")
    os.makedirs(a.out, exist_ok=True)
    if a.action == "render":
        if len(a.tags) != 1:
            p.error("render takes one tag")
        return render(a, a.tags[0])
    if len(a.tags) != 2:
        p.error("compare takes two tags")
    return compare(a, *a.tags)


if __name__ == "__main__":
    sys.exit(main())
