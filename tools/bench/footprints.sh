#!/bin/bash
# Install-sheet footprints for ACE-Step XL (turbo, sft) at 8 and 6 bits: converted size on disk (dit, shared), conversion wall
# time and peak footprint, and a 30 s generation with the planner (wall time, peak footprint). One GPU job at a time.
#
#   tools/bench/footprints.sh [--out tools/bench/footprints-acestep.json] [--root $QUANTUM_DEV_DATA/QMC/converted/footprints] [--keep]
#
# Numbers: `/usr/bin/time -l` "peak memory footprint" (kernel lifetime peak of phys_footprint, bytes) for every conversion;
# for the generation the engine's own `done.peakFootprintGB` (the same kernel counter, read in the serving process at `done`) and,
# as a cross-check, the `/usr/bin/time -l` figure of the whole engine process (`processPeakFootprintGB`, read at exit). Both are
# kernel lifetime peaks of phys_footprint, not MLX's allocator peak (`peakMemoryGB`). Fresh engine process per measurement,
# converted weights just written (page cache warm), so `wallSeconds` includes the loads but not a cold disk.
# Environment: HF_HOME (default $QUANTUM_DEV_DATA/QMC/hf), QMC_MLX_METALLIB (optional).
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT_DIR/tools/bench/footprints-acestep.json"
WORK="$QUANTUM_DEV_DATA/QMC/converted/footprints"
KEEP=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT="$2"; shift 2 ;;
    --root) WORK="$2"; shift 2 ;;
    --keep) KEEP=1; shift ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
export HF_HOME="${HF_HOME:-$QUANTUM_DEV_DATA/QMC/hf}" QMC_HF_HOME="${HF_HOME:-$QUANTUM_DEV_DATA/QMC/hf}"
FREE_FLOOR_GB=60

free_gb() { df -g "$WORK/.." 2>/dev/null | awk 'NR==2 {print $4}'; }
mkdir -p "$WORK"
(cd "$ROOT_DIR/src/engine" && swift build -c release --product qmc-engine >&2)
BIN="$(cd "$ROOT_DIR/src/engine" && swift build -c release --product qmc-engine --show-bin-path)/qmc-engine"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

for variant in turbo sft; do
  for bits in 8 6; do
    if (( $(free_gb) < FREE_FLOOR_GB + 25 )); then echo "less than $((FREE_FLOOR_GB + 25)) GB free: stopping" >&2; exit 3; fi
    dir="$WORK/${variant}${bits}"
    rm -rf "$dir"
    for part in dit shared; do
      echo "== convert $variant $bits-bit $part" >&2
      /usr/bin/time -l "$BIN" convert --variant "$variant" --part "$part" --bits "$bits" --out "$dir/$part" \
        > "$TMP/convert-${variant}${bits}-${part}.out" 2> "$TMP/convert-${variant}${bits}-${part}.time"
    done
    echo "== generate $variant $bits-bit (30 s, planner)" >&2
    python3 - "$BIN" "$dir" "$variant" "$bits" "$TMP" <<'PY'
import json, os, subprocess, sys, time, re
binary, d, variant, bits, tmp = sys.argv[1:6]
env = dict(os.environ)
timelog = open(os.path.join(tmp, f"gen-{variant}{bits}.time"), "w")
p = subprocess.Popen(["/usr/bin/time", "-l", binary, "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=timelog, text=True, bufsize=1, env=env)
json.loads(p.stdout.readline())
out = os.path.join(tmp, f"gen-{variant}{bits}.wav")
req = {
    "cmd": "generate", "id": "fp", "family": "acestep", "variant": variant,
    "weights": {"converted": f"{d}/dit", "shared": f"{d}/shared"},
    "prompt": "A cheerful and bouncy children's song with a bright xylophone melody, a simple drum machine beat and a friendly female lead vocal with a children's choir",
    "lyrics": "[Verse]\nOn lève les bras, on tape des mains\nOn tourne en rond, on danse enfin\n\n[Chorus]\nLa la la, tout le monde chante\nLa la la, la musique enchante\n",
    "duration": 30, "bpm": 115, "key": "C major", "language": "fr", "takes": [{"seed": 1234, "out": out}], "params": {"planner": True},
}
t0 = time.time()
p.stdin.write(json.dumps(req) + "\n"); p.stdin.flush()
stages = {}; last = {}; done = None; loads = {}
while True:
    line = p.stdout.readline()
    if not line:
        raise SystemExit("engine died")
    e = json.loads(line)
    now = time.time() - t0
    if e["event"] == "stage":
        stages[e["stage"]] = {"start": now}
    if e["event"] == "loaded":
        loads[e["component"]] = e["seconds"]
    if e["event"] in ("done", "error", "cancelled"):
        done = e
        break
wall = time.time() - t0
p.stdin.write(json.dumps({"cmd": "quit"}) + "\n"); p.stdin.flush(); p.wait(timeout=30)
timelog.close()
if done["event"] != "done":
    raise SystemExit(f"generate failed: {done}")
tl = open(os.path.join(tmp, f"gen-{variant}{bits}.time")).read()
process_peak = int(re.search(r"(\d+)\s+peak memory footprint", tl).group(1)) / 1e9
res = {
    "wallSeconds": round(wall, 2), "engineSeconds": round(done["seconds"], 2), "peakFootprintGB": round(done["peakFootprintGB"], 2),
    "peakMemoryGB": round(done["peakMemoryGB"], 2), "processPeakFootprintGB": round(process_peak, 2),
    "loadSeconds": {k: round(v, 2) for k, v in loads.items()}, "audioSeconds": 30,
}
json.dump(res, open(os.path.join(tmp, f"gen-{variant}{bits}.json"), "w"))
print(json.dumps(res), file=sys.stderr)
PY
    for part in dit shared; do du -sk "$dir/$part" | awk '{print $1 * 1024}' > "$TMP/size-${variant}${bits}-${part}.txt"; done
    if (( KEEP == 0 )); then rm -rf "$dir"; fi
  done
done

python3 - "$TMP" "$OUT" <<'PY'
import json, os, re, subprocess, sys, datetime
tmp, out = sys.argv[1:3]
def parse_time(path):
    t = open(path).read()
    real = float(re.search(r"([\d.]+)\s+real", t).group(1))
    rss = int(re.search(r"(\d+)\s+maximum resident set size", t).group(1))
    fp = int(re.search(r"(\d+)\s+peak memory footprint", t).group(1))
    return {"wallSeconds": real, "peakRSSGB": round(rss / 1e9, 2), "peakFootprintGB": round(fp / 1e9, 2)}
def converted_event(path):
    for line in open(path):
        e = json.loads(line)
        if e["event"] == "converted":
            return e
        if e["event"] == "error":
            raise SystemExit(f"convert failed: {e}")
res = {"family": "acestep", "variants": {}}
for variant in ("turbo", "sft"):
    prec = {}
    for bits in ("8", "6"):
        k = f"{variant}{bits}"
        entry = {"measured": True, "convertedBytes": {}, "convert": {}}
        for part in ("dit", "shared"):
            ev = converted_event(f"{tmp}/convert-{k}-{part}.out")
            t = parse_time(f"{tmp}/convert-{k}-{part}.time")
            entry["convertedBytes"][part] = ev["bytes"]
            entry["convert"][part] = {**t, "engineSeconds": round(ev["seconds"], 2), "mlxPeakGB": round(ev["peakMemoryGB"], 2), "bytesOnDiskDu": int(open(f"{tmp}/size-{k}-{part}.txt").read())}
        entry["convertedBytes"]["total"] = entry["convertedBytes"]["dit"] + entry["convertedBytes"]["shared"]
        entry["convert"]["wallSeconds"] = round(entry["convert"]["dit"]["wallSeconds"] + entry["convert"]["shared"]["wallSeconds"], 2)
        entry["convert"]["peakFootprintGB"] = max(entry["convert"]["dit"]["peakFootprintGB"], entry["convert"]["shared"]["peakFootprintGB"])
        entry["convert"]["peakRSSGB"] = max(entry["convert"]["dit"]["peakRSSGB"], entry["convert"]["shared"]["peakRSSGB"])
        entry["generate30s"] = json.load(open(f"{tmp}/gen-{k}.json"))
        prec[bits] = entry
    res["variants"][variant] = {"precisions": prec}
res["request"] = "30 s, planner on (4B, same bits as the DiT), 1 take, defaults of the variant (turbo 8 steps; sft 32 steps, guidance 4), fresh engine process, weights in the page cache"
res["machine"] = {
    "model": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip(),
    "memoryGB": round(int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30),
    "os": subprocess.run(["sw_vers", "-productVersion"], capture_output=True, text=True).stdout.strip(),
}
res["measuredAt"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
res["engine"] = "qmc-engine, swift build -c release (MLX Swift 0.33.0)"
json.dump(res, open(out, "w"), indent=2, sort_keys=True)
print(f"wrote {out}")
PY
