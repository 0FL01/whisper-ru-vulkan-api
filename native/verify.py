#!/usr/bin/env python3
"""Compare native stdout against the stock /asr/raw endpoint with local PCM."""

import argparse
import json
from pathlib import Path
import subprocess
import time
import urllib.request


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("bundle", type=Path)
    p.add_argument("ort", type=Path)
    p.add_argument("pcm", type=Path, nargs="+")
    p.add_argument("--server", default="http://127.0.0.1:8001")
    args = p.parse_args()
    helper = Path(__file__).with_name("normalize.py")
    cmd = [args.binary.resolve(), args.bundle, args.ort, helper, "--preoptimized"]
    for path in args.pcm:
        data = path.read_bytes()
        req = urllib.request.Request(
            f"{args.server.rstrip('/')}/asr/raw", data=data,
            headers={"Content-Type": "application/octet-stream", "X-Sample-Rate": "16000", "X-Channels": "1"},
        )
        with urllib.request.urlopen(req, timeout=60) as response:
            expected = json.load(response)
        start = time.perf_counter()
        proc = subprocess.run(cmd, input=data, capture_output=True, timeout=60)
        elapsed = time.perf_counter() - start
        if proc.returncode != 0:
            p.exit(1, f"one-shot failed on {path.name}: {proc.stderr.decode(errors='replace')}\n")
        actual = json.loads(proc.stdout)
        if actual != expected:
            p.exit(1, f"text or timestamps differ for {path.name}\n")
        print(f"{path.name}: match ({elapsed:.3f} s including spawn and exit)")


if __name__ == "__main__":
    main()
