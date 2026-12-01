#!/usr/bin/env python3
"""Independent count of the requests a QMC 0.3 library groups into (no Swift code is shared with the importer).

Rule (brief P2): tracks of one project, in creation order, belong to one request while consecutive tracks agree on
engine, model (untagged = the engine's 0.3 default) and every request field except `seed`.

Usage: count_requests.py <folder holding tracks/ or the tracks folder itself>
Prints one JSON object.
"""
import glob
import json
import os
import sys

DEFAULT_MODEL = {"acestep-1.5": "sft", "stable-audio-3": "medium", "heartmula-3b": "3B", "minimax-music-3": "music-3"}

root = sys.argv[1]
tracks_dir = os.path.join(root, "tracks") if os.path.isdir(os.path.join(root, "tracks")) else root

tracks = []
for path in glob.glob(os.path.join(tracks_dir, "*", "track.json")):
    with open(path) as f:
        tracks.append(json.load(f))

by_project = {}
for t in tracks:
    by_project.setdefault(t.get("project_id"), []).append(t)


def key(t):
    req = dict(t["request"])
    req.pop("seed", None)
    params = dict(req.get("params") or {})
    model = params.pop("model", None) or DEFAULT_MODEL.get(t["engine"], "?")
    req["params"] = params
    return json.dumps([t.get("project_id"), t["engine"], model, req], sort_keys=True, ensure_ascii=False)


requests = 0
sizes = []
for pid, ts in by_project.items():
    ts.sort(key=lambda t: (t["created_at"], t["id"]))
    previous = None
    size = 0
    for t in ts:
        k = key(t)
        if k == previous:
            size += 1
        else:
            if size:
                sizes.append(size)
            requests += 1
            size = 1
            previous = k
    sizes.append(size)

with_audio = [t for t in tracks if t.get("audio")]
audio_bytes = sum(os.path.getsize(os.path.join(tracks_dir, t["id"], t["audio"])) for t in with_audio)
print(json.dumps({
    "projects": len(by_project),
    "tracks": len(tracks),
    "requests": requests,
    "group_sizes": sorted(sizes, reverse=True),
    "favourites": sum(1 for t in tracks if t.get("favorite")),
    "with_audio": len(with_audio),
    "audio_bytes": audio_bytes,
    "statuses": {s: sum(1 for t in tracks if t["status"] == s) for s in sorted({t["status"] for t in tracks})},
}))
