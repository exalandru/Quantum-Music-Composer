"""The prompt enhancer: a small local model that turns a rough idea into the description an engine was trained on.

It sits beside the engines rather than among them: it makes no music, so it is not in `engines.all_engines()`, but the
dashboard lists its weights with theirs and downloads them the same way (`engines.sources()`).
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qmc import settings
from qmc.engines.base import ModelInfo
from qmc.engines.isolated import tree_size
from qmc.enhance import catalogue, prompt
from qmc.enhance.prompt import Context, Rejected

logger = logging.getLogger(__name__)

WORKER = Path(__file__).with_name("worker.py")
ATTEMPTS = 3


class NotInstalled(RuntimeError):
    """The weights are not on disk: the page says where to get them."""


class Failed(RuntimeError):
    """Every attempt was refused or the process failed. The user's text is untouched."""

    def __init__(self, message: str, reply: str = "") -> None:
        super().__init__(message)
        #: The last reply that was refused, for the log and for whoever is tuning the prompt.
        self.reply = reply


@dataclass(frozen=True)
class Enhanced:
    prompt: str
    #: False when the description was left as it was, and why.
    changed: bool
    note: str = ""


class PromptEnhancer:
    id = catalogue.ID
    label = catalogue.LABEL

    def __init__(self) -> None:
        self._lock = threading.Lock()  # one rewrite at a time: a second press waits for the first

    @property
    def _dir(self) -> Path:
        return settings.engine_dir(self.id) / catalogue.MODEL_ID

    # ── The catalogue the dashboard lists ──────────────────────────────────

    def availability(self) -> str | None:
        return None

    def _installed(self) -> bool:
        d = self._dir
        return (d / "config.json").is_file() and (d / "tokenizer.json").is_file() and any(d.glob("*.safetensors"))

    def models(self) -> list[ModelInfo]:
        installed = self._installed()
        return [ModelInfo(
            id=catalogue.MODEL_ID, label=catalogue.MODEL_LABEL, kind="assistant", description=catalogue.DESCRIPTION,
            installed=installed, size_bytes=self.disk_usage("") if installed else 0,
            expected_bytes=catalogue.EXPECTED_BYTES, removable=installed, loaded=False,
        )]

    def disk_usage(self, model_id: str) -> int:
        return tree_size(self._dir)

    def remove(self, model_id: str) -> None:
        with self._lock:  # a rewrite in progress is reading it
            shutil.rmtree(self._dir, ignore_errors=True)

    def install(self, model_id: str) -> None:
        from huggingface_hub import snapshot_download

        snapshot_download(catalogue.REPO, revision=catalogue.REVISION, local_dir=self._dir)

    # ── Rewriting ──────────────────────────────────────────────────────────

    def enhance(self, text: str, ctx: Context) -> Enhanced:
        text = text.strip()
        if len(text) >= prompt.FULL:
            return Enhanced(text, False, "The description is already as full as the limit allows.")
        if not self._installed():
            raise NotInstalled(
                f"The prompt enhancer is not installed. Download {catalogue.MODEL_LABEL} "
                f"(about {catalogue.EXPECTED_BYTES / 1e9:.1f} GB) from the Models tab of the dashboard."
            )
        with self._lock:
            failed: str | None = None
            broken: list[str] = []
            for attempt in range(ATTEMPTS):
                messages = prompt.build_messages(ctx, text, failed=failed, broken=broken)
                try:
                    reply = prompt.repair(prompt.clean(self._run(messages)), ctx.profile)
                except Rejected as exc:
                    failed, broken = "", [str(exc)]
                    continue
                broken = prompt.check(reply, text, ctx)
                if not broken:
                    return Enhanced(reply, reply != text)
                logger.info("enhancer attempt %d refused: %s", attempt + 1, "; ".join(broken))
                failed = reply
                # Cut back only when that is the sole fault and what is left is whole: a reply trimmed blindly is a
                # caption missing its last fields. Past the second attempt there is no other way to be under the limit.
                if attempt == ATTEMPTS - 1 and all(b.startswith("it is ") and "limit" in b for b in broken):
                    cut = prompt.trim(reply)
                    if not prompt.check(cut, text, ctx):
                        return Enhanced(cut, cut != text)
        logger.warning("enhancer refused twice; last reply: %r", failed)
        raise Failed(
            "The enhancer could not write a valid description this time: " + "; ".join(broken) + ".", failed or ""
        )

    def _run(self, messages: list[dict[str, str]]) -> str:
        with tempfile.TemporaryDirectory(prefix="qmc-enhance-") as tmp:
            job = Path(tmp) / "job.json"
            job.write_text(json.dumps({
                "model_dir": str(self._dir), "messages": messages, "max_tokens": catalogue.MAX_NEW_TOKENS,
                "temperature": catalogue.TEMPERATURE, "top_p": catalogue.TOP_P,
            }))
            try:
                done = subprocess.run(
                    [sys.executable, "-I", str(WORKER), str(job)], capture_output=True, text=True,
                    timeout=catalogue.TIMEOUT_S, start_new_session=True,
                )
            except subprocess.TimeoutExpired:
                raise Failed("The enhancer took too long and was stopped.") from None
        if done.returncode != 0:
            tail = " | ".join(done.stderr.strip().splitlines()[-3:]) or f"exit code {done.returncode}"
            raise Failed(f"The enhancer failed: {tail}")
        for line in reversed(done.stdout.strip().splitlines()):
            try:
                return str(json.loads(line)["reply"])
            except (ValueError, KeyError):
                continue
        raise Failed("The enhancer returned nothing.")


def context_for(engine: Any, *, instrumental: bool, has_lyrics: bool, language: str) -> Context:
    """What the rewriter has to know about the song, from the engine's own declaration of what it understands."""
    sings = "lyrics" in engine.fields
    return Context(
        engine_id=engine.id,
        instrumental=instrumental or not sings or not has_lyrics,
        tempo_field="bpm" in engine.fields, key_field="key" in engine.fields, language=language,
    )
