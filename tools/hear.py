#!/usr/bin/env python3
"""Hear a render: whisper.cpp's whisper-server transcribes a WAV and the heard
words are matched against the text that was to be spoken.

  hear.py --wav FILE --text TEXT --whisper URL [--threshold 0.8] [--language auto]

The server is started by the caller (whisper-server -m <model> --port <port>);
the request is POST <URL>/inference, multipart `file`, response_format=json,
temperature=0. Words: letters and digits only, case-folded, a number 0-12
spelt out (Whisper writes either). Match share: 2 x the longest common word
sequence / (sent words + heard words), so a word left out, added or out of
order lowers it; the same measure as the SillyTavern extension's
tools/testbed/hear.mjs. Prints the share and both texts; exits 0 when the
share reaches the threshold, 1 below it, 2 when the server cannot be asked
or its reply is no JSON object (tests/test_hear.py).
"""
import argparse
import http.client
import json
import re
import sys
import urllib.error
import urllib.request
import uuid

NUMBERS = ["zero", "one", "two", "three", "four", "five", "six", "seven",
           "eight", "nine", "ten", "eleven", "twelve"]


def words(text):
    """A text's words: letters and digits only, case-folded, 0-12 as words."""
    out = []
    for w in re.findall(r"[^\W_]+", text.lower()):
        out.append(NUMBERS[int(w)] if w.isdecimal() and int(w) <= 12 else w)
    return out


def match_share(sent, heard):
    """2 x the longest common subsequence over the summed lengths; 1 for two empty lists."""
    if not sent and not heard:
        return 1.0
    prev = [0] * (len(heard) + 1)
    for s in sent:
        row = [0]
        for j, h in enumerate(heard):
            row.append(prev[j] + 1 if s == h else max(prev[j + 1], row[j]))
        prev = row
    return 2.0 * prev[-1] / (len(sent) + len(heard))


def transcribe(url, wav_bytes, language):
    """whisper-server's text for the WAV; raises OSError (URLError) when it cannot be asked."""
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in (("response_format", "json"), ("temperature", "0"), ("language", language)):
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="render.wav"\r\n'
                 'Content-Type: audio/wav\r\n\r\n'.encode() + wav_bytes + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(url.rstrip("/") + "/inference", data=b"".join(parts), method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=300) as r:
        reply = json.loads(r.read().decode("utf-8"))
    if not isinstance(reply, dict):
        raise ValueError(f"reply is no JSON object: {reply!r:.80}")
    return str(reply.get("text", "")).strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--wav", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--whisper", required=True, help="whisper-server's address, e.g. http://127.0.0.1:8180")
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--language", default="auto")
    a = ap.parse_args()
    # Whisper may write a character the console's code page lacks (a music note).
    sys.stdout.reconfigure(errors="replace")
    try:
        with open(a.wav, "rb") as f:
            wav = f.read()
        heard = transcribe(a.whisper, wav, a.language)
    except (OSError, ValueError, http.client.HTTPException) as e:
        # URLError is an OSError; a bad JSON reply a ValueError; a cut-off one an HTTPException.
        print(f"hear: cannot transcribe {a.wav}: {e}")
        return 2
    share = match_share(words(a.text), words(heard))
    print(f"hear: share {share:.3f} (threshold {a.threshold})")
    print(f"  sent:  {a.text}")
    print(f"  heard: {heard}")
    return 0 if share >= a.threshold else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # a crash would exit 1, which means "not heard"
        print(f"hear: failed: {e!r}")
        sys.exit(2)
