#!/usr/bin/env python
"""Content checksums of safetensors files: the same for two files that hold the same tensors.

Usage: packsum.py <file or directory> [...]

A file's SHA-256 does not serve for that. safetensors writes the entries of a file's metadata in an order that
changes from one run to the next, so two builds with identical tensors give files with different checksums.
This script hashes the header in a fixed order (tensor names, types, shapes, offsets and the metadata, keys
sorted) and then the tensor data as stored. It prints one line a file, in the format of sha256sum."""
import hashlib
import json
import os
import struct
import sys


def content_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h.update(json.dumps(json.loads(f.read(n)), sort_keys=True, separators=(",", ":")).encode())
        while True:
            b = f.read(1 << 24)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for arg in sys.argv[1:]:
        files = sorted(os.path.join(arg, f) for f in os.listdir(arg) if f.endswith(".safetensors")) if os.path.isdir(arg) else [arg]
        for p in files:
            print(f"{content_sha256(p)}  {os.path.basename(p)}", flush=True)


if __name__ == "__main__":
    main()
