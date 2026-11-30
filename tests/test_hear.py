#!/usr/bin/env python3
"""tools/hear.py against a fake whisper-server (no model): exit 1 means only
"not heard", never a crash. A reply with a character the output's code page
lacks (Whisper's music note, stdout in cp1252) still exits 0 on a full match;
a reply that is JSON but no object exits 2 (cannot transcribe)."""
import http.server
import os
import subprocess
import sys
import tempfile
import threading

HEAR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "hear.py")
REPLY = {"body": b""}


class Fake(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(REPLY["body"])

    def log_message(self, *args):
        pass  # no request log in the test's output


def hear_rc(url, wav, body, text):
    REPLY["body"] = body
    env = dict(os.environ, PYTHONIOENCODING="cp1252")
    r = subprocess.run([sys.executable, HEAR, "--wav", wav, "--text", text, "--whisper", url],
                       env=env, capture_output=True)
    return r.returncode, r.stdout.decode("cp1252", "replace") + r.stderr.decode("cp1252", "replace")


def main():
    srv = http.server.HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(b"RIFF")
    failed = 0
    cases = [('{"text": "\\u266a Hello there. \\u266a"}'.encode(), 0, "music note, full match"),
             (b"[]", 2, "JSON but no object")]
    for body, want, name in cases:
        rc, out = hear_rc(url, f.name, body, "Hello there.")
        if rc != want:
            failed += 1
            print(f"FAIL: {name}: exit {rc}, want {want}\n{out}")
    srv.shutdown()
    os.unlink(f.name)
    print("test_hear: " + ("FAIL" if failed else "ok"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
