"""Stop only the identified TP service tree on the calibration host."""
import argparse
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument("model")
parser.add_argument("record", type=Path)
args = parser.parse_args()
listener = subprocess.check_output(["ss", "-Hlntp", "sport", "=", ":3875"], text=True)
pid = int(re.search(r'"vllm",pid=(\d+)', listener)[1])
all_procs = {}
for entry in Path("/proc").iterdir():
    if entry.name.isdigit():
        try:
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            all_procs[int(entry.name)] = (int(fields[1]), fields[19])
        except (FileNotFoundError, ProcessLookupError):
            pass
cmd = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
if args.model.encode() not in cmd or b"serve" not in cmd:
    raise SystemExit("Listener model differs from expected service")
tree = {pid}
while True:
    children = {i for i, (parent, _) in all_procs.items() if parent in tree}
    if children <= tree:
        break
    tree |= children
args.record.write_text(json.dumps(dict(model=args.model, leader=pid, pids=sorted(tree))))
os.kill(pid, signal.SIGTERM)
for delay, sig in [(8, signal.SIGTERM), (6, signal.SIGKILL)]:
    time.sleep(delay)
    for child in tree:
        try:
            stat = Path(f"/proc/{child}/stat").read_text().rsplit(")", 1)[1].split()
            if stat[0] != "Z" and stat[19] == all_procs[child][1]:
                os.kill(child, sig)
        except (FileNotFoundError, ProcessLookupError):
            pass
