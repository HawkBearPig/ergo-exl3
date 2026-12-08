#!/usr/bin/env python
"""Uploads a pack to the Hub as its files are completed: every layer file once it has its final name, then the
top file, config, tokenizer, license, report and checksums, the scripts, recipes and checksum lists beside this
script as tools/, and the model card if one is given. Keeps a record of what is up. Ends once the checksums and every
file are up, and when a card is given, once that card is marked final.

Usage: hfup.py <repository> <pack directory> [<record file> [<model card>]]

Creates the repository as private if it does not exist. Reads the token from /root/.secrets/hf_token when that
file exists and uses the Hub login otherwise."""
import json
import os
import sys
import time

from huggingface_hub import HfApi

REPO = sys.argv[1]
OUT = os.path.normpath(sys.argv[2])
TOKEN_FILE = "/root/.secrets/hf_token"
STATE = sys.argv[3] if len(sys.argv) > 3 else OUT + ".upload.json"
CARD = sys.argv[4] if len(sys.argv) > 4 else None
HERE = os.path.dirname(os.path.abspath(__file__))


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def main():
    api = HfApi(token=open(TOKEN_FILE).read().strip() if os.path.exists(TOKEN_FILE) else None)
    api.create_repo(REPO, repo_type="model", private=True, exist_ok=True)
    done = json.load(open(STATE)) if os.path.exists(STATE) else {}
    while True:
        todo = []
        for fn in sorted(os.listdir(OUT)):
            p = os.path.join(OUT, fn)
            # files still being written: the driver's own .tmp names and the hidden temporary file safetensors uses
            if fn.endswith(".tmp") or fn.startswith(".") or not os.path.isfile(p):
                continue
            todo.append((p, fn))
        for fn in sorted(os.listdir(HERE)):                # the scripts and recipes that built this pack
            if fn.endswith((".py", ".json", ".sh", ".txt")):
                todo.append((os.path.join(HERE, fn), "tools/" + fn))
        if CARD and os.path.exists(CARD):
            todo.append((CARD, "README.md"))
        failed = False
        for p, name in todo:
            sig = [os.path.getsize(p), int(os.path.getmtime(p))]
            if done.get(name) == sig:
                continue
            t0 = time.time()
            try:
                api.upload_file(path_or_fileobj=p, path_in_repo=name, repo_id=REPO, repo_type="model",
                                commit_message=f"Add {name}")
            except Exception as ex:  # retried later; one failed attempt a pass, then a long pause
                msg = " ".join(str(ex).split())
                log(f"UPLOAD FAILED {name}: {type(ex).__name__}: {msg[:160]} ... {msg[-240:]}")
                failed = True
                break
            done[name] = sig
            json.dump(done, open(STATE, "w"))
            dt = time.time() - t0
            log(f"uploaded {name}: {sig[0] / 1e9:.2f} GB in {dt:.0f}s ({sig[0] / 1e6 / max(dt, 1e-3):.0f} MB/s)")
        final_card = CARD is None or (os.path.exists(CARD) and "<!-- final -->" in open(CARD, encoding="utf8").read())
        sums = os.path.exists(os.path.join(OUT, "SHA256SUMS"))
        if final_card and sums and all(done.get(n) == [os.path.getsize(p), int(os.path.getmtime(p))] for p, n in todo):
            break
        time.sleep(900 if failed else 60)
    files = api.list_repo_files(REPO, repo_type="model")
    log(f"all uploaded: {len(files)} files in {REPO}")
    log("upload done")


if __name__ == "__main__":
    main()
