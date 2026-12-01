#!/usr/bin/env python3
"""One generation in a fresh `qmc-engine --serve` process under `/usr/bin/time -l` (used by footprints.sh for the stableaudio3 and the
240 s ACE-Step rows). Prints one JSON object: wall time, engine seconds, the engine's own peak footprint (kernel lifetime peak of
phys_footprint, read at `done`), the same figure for the whole process from `/usr/bin/time -l`, MLX's allocator peak, load times.

  footprints_generate.py BIN TMPDIR NAME REQUEST_JSON
"""
import json, os, re, subprocess, sys, time

binary, tmp, name, req_json = sys.argv[1:5]
req = json.loads(req_json)
timelog_path = os.path.join(tmp, f"gen-{name}.time")
timelog = open(timelog_path, "w")
p = subprocess.Popen(["/usr/bin/time", "-l", binary, "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=timelog,
                     text=True, bufsize=1, env=dict(os.environ))
json.loads(p.stdout.readline())
out = os.path.join(tmp, f"gen-{name}.wav")
req["takes"] = [{"seed": 1234, "out": out}]
t0 = time.time()
p.stdin.write(json.dumps(req) + "\n"); p.stdin.flush()
loads = {}; done = None; stages = {}; written = None
while True:
    line = p.stdout.readline()
    if not line:
        raise SystemExit("engine died")
    e = json.loads(line)
    now = time.time() - t0
    if e["event"] == "stage":
        stages.setdefault(e["stage"], round(now, 2))
    if e["event"] == "loaded":
        loads[e["component"]] = e["seconds"]
    if e["event"] == "take":
        written = e["duration"]  # the audio actually written (HeartMuLa ends a song by itself, so it can be shorter than asked)
    if e["event"] in ("done", "error", "cancelled"):
        done = e
        break
wall = time.time() - t0
p.stdin.write(json.dumps({"cmd": "quit"}) + "\n"); p.stdin.flush(); p.wait(timeout=60)
timelog.close()
if done["event"] != "done":
    raise SystemExit(f"generate failed: {done}")
tl = open(timelog_path).read()
process_peak = int(re.search(r"(\d+)\s+peak memory footprint", tl).group(1)) / 1e9
size = os.path.getsize(out) if os.path.exists(out) else 0
os.remove(out) if os.path.exists(out) else None
print(json.dumps({
    "wallSeconds": round(wall, 2), "engineSeconds": round(done["seconds"], 2), "peakFootprintGB": round(done["peakFootprintGB"], 2),
    "peakMemoryGB": round(done["peakMemoryGB"], 2), "processPeakFootprintGB": round(process_peak, 2),
    "loadSeconds": {k: round(v, 2) for k, v in loads.items()}, "stageStartSeconds": stages, "audioSeconds": req["duration"], "audioSecondsWritten": written, "outputBytes": size,
}))
