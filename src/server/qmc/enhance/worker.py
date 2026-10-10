"""One rewrite, in a process of its own: `python -I worker.py JOB.json`, one JSON line out.

A child, like every other model here: it can be killed, and its memory goes back when it exits. The 2.3 GB load takes
a second or two, and nothing stays resident between two presses of the button. It imports nothing from `qmc`; the job
file carries the messages and the sampling, and the server has already put the weights on disk.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time


def _die_with_parent(parent: int) -> None:
    def watch() -> None:
        while True:
            time.sleep(2)
            if os.getppid() != parent:
                os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def main(path: str) -> int:
    _die_with_parent(os.getppid())
    job = json.load(open(path))
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(job["model_dir"])
    if getattr(tokenizer, "chat_template", None) is None:
        raise RuntimeError("the tokenizer has no chat template, so the messages cannot be rendered")
    text = tokenizer.apply_chat_template(job["messages"], add_generation_prompt=True, tokenize=False)
    reply = generate(
        model, tokenizer, prompt=text, max_tokens=job["max_tokens"],
        sampler=make_sampler(temp=job["temperature"], top_p=job["top_p"]),
    )
    print(json.dumps({"reply": reply}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
