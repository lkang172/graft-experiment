"""Find packages in the active venv whose files are missing (e.g. after a network-filesystem
hiccup interrupted an install). Prints one package name per line; exit code 1 if any are broken.

    python pod/verify_venv.py
"""
import csv
import os
import re
import sys
import sysconfig

site = sysconfig.get_paths()["purelib"]
broken = []
for entry in sorted(os.listdir(site)):
    if not entry.endswith(".dist-info"):
        continue
    dist = os.path.join(site, entry)
    record = os.path.join(dist, "RECORD")
    name = re.sub(r"-[^-]+\.dist-info$", "", entry)
    meta = os.path.join(dist, "METADATA")
    if os.path.exists(meta):
        with open(meta, encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("Name:"):
                    name = line.split(":", 1)[1].strip()
                    break
    if not os.path.exists(record):
        broken.append(name)
        continue
    with open(record, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.reader(f):
            if not row:
                continue
            rel = row[0]
            if rel.endswith(".pyc") or "__pycache__" in rel or rel.startswith(".."):
                continue
            if not os.path.exists(os.path.join(site, rel)):
                broken.append(name)
                break

for b in broken:
    print(b)
sys.exit(1 if broken else 0)
