#!/bin/bash
# Install-sheet footprints for ACE-Step XL (turbo, sft) at 8 and 6 bits: converted size on disk (dit, shared), conversion wall
# time and peak footprint, and a 30 s generation with the planner (wall time, peak footprint). One GPU job at a time.
#
#   tools/bench/footprints.sh [--out tools/bench/footprints-acestep.json] [--root <scratch folder>]  (default $QUANTUM_DEV_DATA/QMC/converted/footprints) [--keep]
#   tools/bench/footprints.sh --family stableaudio3 [--out tools/bench/footprints-stableaudio3.json]   (8 and 6 bits: disk per part,
#                             convert time and peak, generate 30 s and 180 s: wall and peak footprint)
#   tools/bench/footprints.sh --family heartmula [--out tools/bench/footprints-heartmula.json]   (8 and 6 bits: disk per part (lm, codec),
#                             convert time and peak, generate 30 s and 120 s: wall and peak footprint; plus the 30 s run with LM and codec
#                             resident together (QMC_HEART_RESIDENCY=coexist) at 8 bits, the residency measurement)
#   tools/bench/footprints.sh --acestep-240s    (adds `generate240s` to variants.turbo.precisions.8 of footprints-acestep.json: turbo, 8 bit,
#                             planner on, 240 s: the long-duration footprint that was never measured)
#
# Numbers: `/usr/bin/time -l` "peak memory footprint" (kernel lifetime peak of phys_footprint, bytes) for every conversion;
# for the generation the engine's own `done.peakFootprintGB` (the same kernel counter, read in the serving process at `done`) and,
# as a cross-check, the `/usr/bin/time -l` figure of the whole engine process (`processPeakFootprintGB`, read at exit). Both are
# kernel lifetime peaks of phys_footprint, not MLX's allocator peak (`peakMemoryGB`). Fresh engine process per measurement,
# converted weights just written (page cache warm), so `wallSeconds` includes the loads but not a cold disk.
# Environment: QUANTUM_DEV_DATA (required unless --root is given and HF_HOME is set), HF_HOME (default $QUANTUM_DEV_DATA/QMC/hf),
# QMC_MLX_METALLIB (optional).
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT_DIR/tools/bench/footprints-acestep.json"
WORK=""
KEEP=0
FAMILY=acestep
MODE=full
OUT_SET=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --family) FAMILY="$2"; shift 2 ;;
    --acestep-240s) MODE=acestep240; shift ;;
    --out) OUT="$2"; OUT_SET=1; shift 2 ;;
    --root) WORK="$2"; shift 2 ;;
    --keep) KEEP=1; shift ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
if [[ -z "$WORK" ]]; then
  : "${QUANTUM_DEV_DATA:?set QUANTUM_DEV_DATA (or pass --root)}"
  WORK="$QUANTUM_DEV_DATA/QMC/converted/footprints"
fi
if [[ -z "${HF_HOME:-}" ]]; then
  : "${QUANTUM_DEV_DATA:?set QUANTUM_DEV_DATA (or HF_HOME)}"
  HF_HOME="$QUANTUM_DEV_DATA/QMC/hf"
fi
export HF_HOME QMC_HF_HOME="$HF_HOME"
FREE_FLOOR_GB=60

free_gb() { df -g "$WORK/.." 2>/dev/null | awk 'NR==2 {print $4}'; }
mkdir -p "$WORK"
(cd "$ROOT_DIR/src/engine" && swift build -c release --product qmc-engine >&2)
BIN="$(cd "$ROOT_DIR/src/engine" && swift build -c release --product qmc-engine --show-bin-path)/qmc-engine"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
GEN="$ROOT_DIR/tools/bench/footprints_generate.py"

machine_json() {
  python3 - <<'PY'
import json, subprocess
print(json.dumps({
    "model": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip(),
    "memoryGB": round(int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30),
    "os": subprocess.run(["sw_vers", "-productVersion"], capture_output=True, text=True).stdout.strip(),
}))
PY
}

if [[ "$MODE" == "acestep240" ]]; then
  if (( $(free_gb) < FREE_FLOOR_GB + 25 )); then echo "less than $((FREE_FLOOR_GB + 25)) GB free: stopping" >&2; exit 3; fi
  dir="$WORK/turbo8"
  rm -rf "$dir"
  for part in dit shared; do
    "$BIN" convert --variant turbo --part "$part" --bits 8 --out "$dir/$part" > /dev/null
  done
  echo "== generate turbo 8-bit (240 s, planner)" >&2
  req=$(python3 - "$dir" <<'PY'
import json, sys
d = sys.argv[1]
print(json.dumps({
    "cmd": "generate", "id": "fp", "family": "acestep", "variant": "turbo", "weights": {"converted": f"{d}/dit", "shared": f"{d}/shared"},
    "prompt": "A cheerful and bouncy children's song with a bright xylophone melody, a simple drum machine beat and a friendly female lead vocal with a children's choir",
    "lyrics": "[Verse]\nOn lève les bras, on tape des mains\nOn tourne en rond, on danse enfin\n\n[Chorus]\nLa la la, tout le monde chante\nLa la la, la musique enchante\n",
    "duration": 240, "bpm": 115, "key": "C major", "language": "fr", "params": {"planner": True},
}))
PY
)
  python3 "$GEN" "$BIN" "$TMP" ace240 "$req" > "$TMP/ace240.json"
  (( KEEP == 1 )) || rm -rf "$dir"
  python3 - "$OUT" "$TMP/ace240.json" <<'PY'
import datetime, json, sys
out, row = sys.argv[1:3]
d = json.load(open(out))
r = json.load(open(row))
d["variants"]["turbo"]["precisions"]["8"]["generate240s"] = r
d["generate240sRequest"] = "turbo, 8 bit, 240 s, planner on (4B, 8 bit), 1 take, 8 steps, same lyrics / bpm / key as the 30 s row, fresh engine process, weights in the page cache"
d["generate240sMeasuredAt"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
json.dump(d, open(out, "w"), indent=2, sort_keys=True)
print(json.dumps(r))
PY
  exit 0
fi

if [[ "$FAMILY" == "stableaudio3" ]]; then
  (( OUT_SET == 1 )) || OUT="$ROOT_DIR/tools/bench/footprints-stableaudio3.json"
  SNAP="$(ls -d "$HF_HOME"/hub/models--stabilityai--stable-audio-3-medium/snapshots/* | head -1)"
  for bits in 8 6; do
    if (( $(free_gb) < FREE_FLOOR_GB + 10 )); then echo "less than $((FREE_FLOOR_GB + 10)) GB free: stopping" >&2; exit 3; fi
    dir="$WORK/sa3-${bits}"
    rm -rf "$dir"
    for part in dit shared; do
      echo "== convert stableaudio3 $bits-bit $part" >&2
      /usr/bin/time -l "$BIN" convert --family stableaudio3 --snapshot "$SNAP" --part "$part" --bits "$bits" --out "$dir/$part" \
        > "$TMP/convert-sa3-${bits}-${part}.out" 2> "$TMP/convert-sa3-${bits}-${part}.time"
    done
    for sub in dit shared shared/text_encoder shared/decoder; do
      du -sk "$dir/$sub" | awk '{print $1 * 1024}' > "$TMP/size-sa3-${bits}-$(echo "$sub" | tr / _).txt"
    done
    for dur in 30 180; do
      echo "== generate stableaudio3 $bits-bit (${dur} s)" >&2
      req=$(python3 - "$dir" "$dur" <<'PY'
import json, sys
d, dur = sys.argv[1], float(sys.argv[2])
print(json.dumps({
    "cmd": "generate", "id": "fp", "family": "stableaudio3", "weights": {"converted": f"{d}/dit", "shared": f"{d}/shared"},
    "prompt": "A nostalgic synthwave instrumental for a night drive: warm analog pads, a pulsing bassline, gated-reverb drums and a soaring lead",
    "bpm": 118, "key": "A minor", "duration": dur,
}))
PY
)
      python3 "$GEN" "$BIN" "$TMP" "sa3-${bits}-${dur}" "$req" > "$TMP/gen-sa3-${bits}-${dur}.json"
    done
    (( KEEP == 1 )) || rm -rf "$dir"
  done
  python3 - "$TMP" "$OUT" "$SNAP" "$(machine_json)" <<'PY'
import datetime, json, os, re, sys
tmp, out, snap, machine = sys.argv[1:5]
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
def size(k):
    return int(open(f"{tmp}/size-{k}.txt").read())
prec = {}
for bits in ("8", "6"):
    entry = {"measured": True, "convertedBytes": {}, "convert": {}}
    for part in ("dit", "shared"):
        ev = converted_event(f"{tmp}/convert-sa3-{bits}-{part}.out")
        t = parse_time(f"{tmp}/convert-sa3-{bits}-{part}.time")
        entry["convertedBytes"][part] = ev["bytes"]
        entry["convert"][part] = {**t, "engineSeconds": round(ev["seconds"], 2), "mlxPeakGB": round(ev["peakMemoryGB"], 2), "bytesOnDiskDu": size(f"sa3-{bits}-{part}")}
    entry["convertedBytes"]["total"] = entry["convertedBytes"]["dit"] + entry["convertedBytes"]["shared"]
    entry["bytesOnDiskDuPerPart"] = {"dit": size(f"sa3-{bits}-dit"), "text_encoder": size(f"sa3-{bits}-shared_text_encoder"), "decoder": size(f"sa3-{bits}-shared_decoder")}
    entry["convert"]["wallSeconds"] = round(entry["convert"]["dit"]["wallSeconds"] + entry["convert"]["shared"]["wallSeconds"], 2)
    entry["convert"]["peakFootprintGB"] = max(entry["convert"]["dit"]["peakFootprintGB"], entry["convert"]["shared"]["peakFootprintGB"])
    entry["convert"]["peakRSSGB"] = max(entry["convert"]["dit"]["peakRSSGB"], entry["convert"]["shared"]["peakRSSGB"])
    entry["generate30s"] = json.load(open(f"{tmp}/gen-sa3-{bits}-30.json"))
    entry["generate180s"] = json.load(open(f"{tmp}/gen-sa3-{bits}-180.json"))
    prec[bits] = entry
src_bytes = {"model.safetensors": os.path.getsize(os.path.realpath(f"{snap}/model.safetensors")),
             "t5gemma-b-b-ul2/model.safetensors": os.path.getsize(os.path.realpath(f"{snap}/t5gemma-b-b-ul2/model.safetensors"))}
res = {
    "family": "stableaudio3", "variants": {"medium": {"precisions": prec}}, "sourceBytes": src_bytes,
    "request": "prompt of one sentence + bpm / key hints, 8 steps (the 0.3 default, no guidance), 1 take, fresh engine process, converted weights just written (page cache warm); durations 30 s and 180 s",
    "machine": json.loads(machine), "measuredAt": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    "engine": "qmc-engine, swift build -c release (MLX Swift 0.33.0)",
}
json.dump(res, open(out, "w"), indent=2, sort_keys=True)
print(f"wrote {out}")
PY
  exit 0
fi

if [[ "$FAMILY" == "heartmula" ]]; then
  (( OUT_SET == 1 )) || OUT="$ROOT_DIR/tools/bench/footprints-heartmula.json"
  MULA="$(ls -d "$HF_HOME"/hub/models--HeartMuLa--HeartMuLa-oss-3B-happy-new-year/snapshots/* | head -1)"
  CODEC="$(ls -d "$HF_HOME"/hub/models--HeartMuLa--HeartCodec-oss-20260123/snapshots/* | head -1)"
  HGEN="$(ls -d "$HF_HOME"/hub/models--HeartMuLa--HeartMuLaGen/snapshots/* | head -1)"
  for bits in 8 6; do
    if (( $(free_gb) < FREE_FLOOR_GB + 12 )); then echo "less than $((FREE_FLOOR_GB + 12)) GB free: stopping" >&2; exit 3; fi
    dir="$WORK/heart-${bits}"
    rm -rf "$dir"
    for part in lm codec; do
      echo "== convert heartmula $bits-bit $part" >&2
      /usr/bin/time -l "$BIN" convert --family heartmula --mula "$MULA" --codec "$CODEC" --gen "$HGEN" --part "$part" --bits "$bits" --out "$dir/$part" \
        > "$TMP/convert-heart-${bits}-${part}.out" 2> "$TMP/convert-heart-${bits}-${part}.time"
    done
    for sub in lm codec; do du -sk "$dir/$sub" | awk '{print $1 * 1024}' > "$TMP/size-heart-${bits}-${sub}.txt"; done
    variants=("sequential:30" "sequential:120")
    (( bits == 8 )) && variants+=("coexist:30")
    for v in "${variants[@]}"; do
      mode="${v%%:*}"; dur="${v##*:}"
      echo "== generate heartmula $bits-bit (${dur} s, $mode)" >&2
      req=$(python3 - "$dir" "$dur" <<'PY'
import json, sys
d, dur = sys.argv[1], float(sys.argv[2])
print(json.dumps({
    "cmd": "generate", "id": "fp", "family": "heartmula", "weights": {"converted": f"{d}/lm", "shared": f"{d}/codec"},
    "prompt": "piano,happy,wedding,synthesizer,romantic",
    "lyrics": "[Intro]\n\n[Verse]\nThe sun creeps in across the floor\nI hear the traffic outside the door\nThe coffee pot begins to hiss\nIt is another morning just like this\n\n[Chorus]\nEvery day the light returns\nEvery day the fire burns\nWe keep on walking down this street\nMoving to the same steady beat\n\n[Verse]\nThe hours tick deeply into noon\nChasing shadows, chasing the moon\n\n[Outro]\nJust another day\nEvery single day\n",
    "duration": dur,
}))
PY
)
      QMC_HEART_RESIDENCY="$mode" python3 "$GEN" "$BIN" "$TMP" "heart-${bits}-${mode}-${dur}" "$req" > "$TMP/gen-heart-${bits}-${mode}-${dur}.json"
    done
    (( KEEP == 1 )) || rm -rf "$dir"
  done
  python3 - "$TMP" "$OUT" "$MULA" "$CODEC" "$(machine_json)" <<'PY'
import datetime, json, os, re, sys
tmp, out, mula, codec, machine = sys.argv[1:6]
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
def size(k):
    return int(open(f"{tmp}/size-{k}.txt").read())
prec = {}
for bits in ("8", "6"):
    entry = {"measured": True, "convertedBytes": {}, "convert": {}}
    for part in ("lm", "codec"):
        ev = converted_event(f"{tmp}/convert-heart-{bits}-{part}.out")
        t = parse_time(f"{tmp}/convert-heart-{bits}-{part}.time")
        entry["convertedBytes"][part] = ev["bytes"]
        entry["convert"][part] = {**t, "engineSeconds": round(ev["seconds"], 2), "mlxPeakGB": round(ev["peakMemoryGB"], 2), "bytesOnDiskDu": size(f"heart-{bits}-{part}")}
    entry["convertedBytes"]["total"] = entry["convertedBytes"]["lm"] + entry["convertedBytes"]["codec"]
    entry["convert"]["wallSeconds"] = round(entry["convert"]["lm"]["wallSeconds"] + entry["convert"]["codec"]["wallSeconds"], 2)
    entry["convert"]["peakFootprintGB"] = max(entry["convert"]["lm"]["peakFootprintGB"], entry["convert"]["codec"]["peakFootprintGB"])
    entry["convert"]["peakRSSGB"] = max(entry["convert"]["lm"]["peakRSSGB"], entry["convert"]["codec"]["peakRSSGB"])
    entry["generate30s"] = json.load(open(f"{tmp}/gen-heart-{bits}-sequential-30.json"))
    entry["generate120s"] = json.load(open(f"{tmp}/gen-heart-{bits}-sequential-120.json"))
    if bits == "8":
        entry["generate30sCoexist"] = json.load(open(f"{tmp}/gen-heart-8-coexist-30.json"))
    prec[bits] = entry
sizes = lambda d: sum(os.path.getsize(os.path.realpath(os.path.join(d, f))) for f in os.listdir(d) if f.endswith(".safetensors"))
res = {
    "family": "heartmula", "variants": {"happy-new-year": {"precisions": prec}}, "sourceBytes": {"lm": sizes(mula), "codec": sizes(codec)},
    "request": "tags + a 16-line lyric, seed 1234, cfg 3, top-k 50, temperature 1, 1 take, fresh engine process, converted weights just written (page cache warm); durations 30 s and 120 s (audioSecondsWritten says how much the model wrote: it ends a song by itself)",
    "residency": "generate30s* are sequential (LM released before the codec loads); generate30sCoexist keeps both resident (QMC_HEART_RESIDENCY=coexist)",
    "machine": json.loads(machine), "measuredAt": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    "engine": "qmc-engine, swift build -c release (MLX Swift 0.33.0)",
}
json.dump(res, open(out, "w"), indent=2, sort_keys=True)
print(f"wrote {out}")
PY
  exit 0
fi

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
