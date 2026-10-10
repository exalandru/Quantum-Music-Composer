"""ACE-Step 1.5 on Apple Silicon (MLX for the language model and the diffusion loop).

The model is heavy, so it is imported and loaded on the first generation and then kept: the second song does not pay
for the first one's startup. `unload()` gives the memory back (the dashboard's Free memory, and the idle timer).
"""

from __future__ import annotations

import gc
import os
import shutil
import threading
from pathlib import Path

from qmc import settings
from qmc.engines import acestep_patches
from qmc.engines.base import COMMON_FIELDS, Cancelled, ModelInfo, ParamSpec, Request, Result, Run
from qmc.engines.isolated import GB, Component, tree_size

#: The XL (4B) diffusion models only: the 2B ones and the smaller planners are not offered. The short ids are what a
#: track records and what the page's Model control holds.
#: What each model sounds best at. SFT was chosen by ear on one seed (32 steps, guidance 4 against 50 and 7, which adds
#: broadband noise above the model's 16 kHz cutoff); Base keeps ACE-Step's own numbers until it is measured too.
DEFAULTS_STEPS = {"turbo": 8, "sft": 32, "base": 50}
DEFAULTS_GUIDANCE = {"turbo": 1.0, "sft": 4.0, "base": 7.0}
DIT_MODELS = {"turbo": "acestep-v15-xl-turbo", "sft": "acestep-v15-xl-sft", "base": "acestep-v15-xl-base"}
PLANNER = "acestep-5Hz-lm-4B"
#: Where the vae and the text encoder live: the repository ACE-Step ships its bundle in, which also holds the 2B turbo
#: model and the 1.7B planner that we do not want. Pinned, and fetched by pattern.
MAIN_REPO = ("ACE-Step/Ace-Step1.5", "19671f406d603126926c1b7e2adc169acbcade22")
CORE_DIRS = ("vae", "Qwen3-Embedding-0.6B")
DEFAULT_MODEL = "sft"


#: Sizes are the Hugging Face repositories', measured. Core is what the app fetches at install (about 10 GB); a
#: diffusion model downloads when it is first chosen.
COMPONENTS = (
    Component("core", "ACE-Step 1.5 core", "core",
               "The audio VAE, the text encoder and the 4B planner. Required by everything.",
               (*CORE_DIRS, PLANNER), int((0.34 + 1.21 + 8.43) * GB), False),
    Component("turbo", "XL Turbo diffusion model", "diffusion",
               "The 4B model distilled to 8 steps: the fastest, with no guidance.",
               ("acestep-v15-xl-turbo",), int(19.95 * GB)),
    Component("sft", "XL SFT diffusion model", "diffusion",
               "Fine-tuned for quality: 32 steps with guidance 4. The best sound.",
               ("acestep-v15-xl-sft",), int(19.95 * GB)),
    Component("base", "XL Base diffusion model", "diffusion",
               "The undistilled model: the most controllable, and the slowest.",
               ("acestep-v15-xl-base",), int(19.95 * GB)),
)
BY_ID = {c.id: c for c in COMPONENTS}


class AceStep:
    id = "acestep-1.5"
    label = "ACE-Step 1.5"
    fields = COMMON_FIELDS
    prompt_label = "Style prompt"
    prompt_placeholder = "melancholic indie folk, fingerpicked guitar, warm female vocals, intimate"
    prompt_help = ""
    params = (
        ParamSpec("model", "Model", "choice", DEFAULT_MODEL, choices=tuple(DIT_MODELS),
                  help="All three are the XL (4B) model. The first use of one downloads about 20 GB.",
                  labels={"turbo": "XL Turbo", "sft": "XL SFT", "base": "XL Base"},
                  descriptions={"turbo": "8 steps: the fastest", "sft": "32 steps: the best sound",
                                "base": "50 steps: the most controllable"}),
        ParamSpec("steps", "Diffusion steps", "int", 32, "Turbo is distilled for 8; SFT and Base want 30–60. "
                  "More is not better: at 50 the guidance adds up and SFT starts to distort.",
                  1, 100, 1, by_model={"turbo": 8, "sft": 32, "base": 50}),
        ParamSpec("guidance", "Guidance (CFG)", "float", 4.0, "How strictly the prompt is followed. Turbo has none. "
                  "Above 5 SFT picks up artefacts; below 3 it gets plain.",
                  1, 15, 0.5, only_models=("sft", "base"), by_model={"sft": 4.0, "base": 7.0}),
        ParamSpec("adg", "Adaptive dual guidance", "bool", False, "Only the Base model supports it.",
                  only_models=("base",)),
        ParamSpec("shift", "Timestep shift", "float", 3.0, "ACE-Step's own default for every model. Higher favours "
                  "structure over fine detail.", 1, 5, 0.1),
        ParamSpec("thinking", "Plan with the language model", "bool", True,
                  "The LM drafts the song's structure first. Slower, usually better."),
        ParamSpec("lm_temperature", "LM temperature", "float", 0.85, "Variety of the plan.", 0, 2, 0.05),
        ParamSpec("format", "Output format", "choice", "wav", choices=("wav", "flac", "mp3")),
    )

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._dit = None
        self._dit_model: str | None = None
        self._llm = None

    # ── Availability and catalogue ──────────────────────────────────────────

    def availability(self) -> str | None:
        try:
            import acestep  # noqa: F401
        except ImportError:
            return "ace-step is not installed: run `make install`"
        return None

    @property
    def _checkpoints(self) -> Path:
        return settings.engine_dir(self.id) / "checkpoints"

    def _installed(self, component: Component) -> bool:
        if self.availability() is not None:
            return False
        from acestep.model_downloader import check_model_exists

        return all(check_model_exists(name, self._checkpoints) for name in component.dirs)

    def models(self) -> list[ModelInfo]:
        out = []
        for c in COMPONENTS:
            installed = self._installed(c)
            out.append(ModelInfo(
                id=c.id, label=c.label, kind=c.kind, description=c.description,  # type: ignore[arg-type]
                installed=installed, size_bytes=self.disk_usage(c.id) if installed else 0,
                expected_bytes=c.expected_bytes, removable=c.removable and installed, loaded=self._resident(c),
            ))
        return out

    def _resident(self, c: Component) -> bool:
        if c.id == "core":  # the planner is part of it
            return self._llm is not None
        return self._dit_model == c.id

    def disk_usage(self, model_id: str) -> int:
        component = BY_ID[model_id]
        return sum(tree_size(self._checkpoints / name) for name in component.dirs)

    def install(self, model_id: str) -> None:
        from acestep.model_downloader import check_model_exists, download_submodel
        from huggingface_hub import snapshot_download

        component = BY_ID[model_id]
        if component.id == "core":
            # The vae and the text encoder by pattern: the repository's other folders are the 2B model and the
            # 1.7B planner. Its root files (config.json) come with them.
            repo, revision = MAIN_REPO
            patterns = ["*.md", "config.json", *(f"{name}/*" for name in CORE_DIRS)]
            snapshot_download(repo, revision=revision, local_dir=self._checkpoints, allow_patterns=patterns)
        for name in component.dirs:
            if name in CORE_DIRS or check_model_exists(name, self._checkpoints):
                continue
            ok, msg = download_submodel(name, checkpoints_dir=self._checkpoints)
            if not ok:
                raise RuntimeError(f"download failed: {msg}")

    def remove(self, model_id: str) -> None:
        component = BY_ID[model_id]
        if not component.removable:
            raise ValueError(f"{component.label} is required and cannot be removed")
        with self._lock:
            if self._resident(component):
                raise RuntimeError(f"{component.label} is loaded: free memory first")
            for name in component.dirs:
                shutil.rmtree(self._checkpoints / name, ignore_errors=True)

    # ── Memory ──────────────────────────────────────────────────────────────

    def loaded(self) -> str | None:
        if self._dit is None and self._llm is None:
            return None
        parts = [f"XL {self._dit_model}" if self._dit_model else None, "planner 4B" if self._llm else None]
        return " · ".join(p for p in parts if p)

    def unload(self) -> None:
        with self._lock:
            self._dit = self._llm = None
            self._dit_model = None
            gc.collect()
            try:
                import mlx.core as mx

                mx.clear_cache()
            except ImportError:  # pragma: no cover - MLX is a hard dependency on this platform
                pass

    # ── Generation ──────────────────────────────────────────────────────────

    def _load(self, model: str, run: Run) -> None:
        """The planner stays; the diffusion model is swapped when the request asks for another."""
        if self._dit is not None and self._dit_model == model and self._llm is not None:
            return
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        acestep_patches.install()
        from acestep.handler import AceStepHandler
        from acestep.llm_inference import LLMHandler

        root = settings.engine_dir(self.id)
        name = DIT_MODELS[model]
        for component in (BY_ID["core"], BY_ID[model]):
            if not self._installed(component):
                run.stage(f"Downloading {component.label} (about {component.expected_bytes / GB:.0f} GB)")
                self.install(component.id)
                run.check()

        if self._dit is None or self._dit_model != model:
            run.stage(f"Loading the XL {model} diffusion model")
            self._dit = None  # release the previous weights before the next ones load
            dit = AceStepHandler()
            msg, ok = dit.initialize_service(
                project_root=str(root), config_path=name, device="auto", offload_to_cpu=False
            )
            if not ok:
                raise RuntimeError(f"DiT failed to load: {msg}")
            self._dit, self._dit_model = dit, model

        if self._llm is None:
            run.stage("Loading the 4B planner")
            llm = LLMHandler()
            msg, ok = llm.initialize(
                checkpoint_dir=str(self._checkpoints), lm_model_path=PLANNER,
                backend="mlx", device="auto", offload_to_cpu=False, dtype=None,
            )
            if not ok:
                raise RuntimeError(f"Language model failed to load: {msg}")
            self._llm = llm

    def generate(self, request: Request, out_dir: Path, run: Run) -> Result:
        from acestep.inference import GenerationConfig, GenerationParams, generate_music

        with self._lock:
            p = request.params
            model = str(p.get("model", DEFAULT_MODEL))
            if model not in DIT_MODELS:
                raise ValueError(f"unknown ACE-Step model {model!r}")
            self._load(model, run)
            turbo = model == "turbo"
            no_words = request.instrumental and not request.lyrics.strip()
            lyrics = "[Instrumental]" if no_words else request.lyrics
            params = GenerationParams(
                task_type="text2music",
                caption=request.prompt,
                lyrics=lyrics,
                instrumental=request.instrumental,
                vocal_language=request.language,
                bpm=request.bpm,
                keyscale=request.key,
                timesignature=request.time_signature,
                duration=request.duration if request.duration else -1.0,
                inference_steps=int(p.get("steps", 8 if turbo else DEFAULTS_STEPS[model])),
                shift=float(p.get("shift", 3.0)),
                guidance_scale=1.0 if turbo else float(p.get("guidance", DEFAULTS_GUIDANCE[model])),  # turbo: no CFG
                use_adg=model == "base" and bool(p.get("adg", False)),
                seed=request.seed,
                thinking=bool(p.get("thinking", True)),
                lm_temperature=float(p.get("lm_temperature", 0.85)),
            )
            config = GenerationConfig(
                batch_size=1, use_random_seed=False, seeds=[request.seed],
                audio_format=str(p.get("format", "wav")),
            )
            run.stage("Composing")
            acestep_patches.active_run = run
            try:
                result = generate_music(self._dit, self._llm, params=params, config=config, save_dir=str(out_dir))
            finally:
                acestep_patches.active_run = None
        if run.cancelled and not result.success:
            # The library runs the diffusion loop in a thread of its own that only forwards `Exception`, so our
            # `Cancelled` dies there and surfaces here as a bare failure (`KeyError: 'outputs'`). The flag is the truth.
            raise Cancelled
        if not result.success or not result.audios:
            raise RuntimeError(result.error or result.status_message or "generation failed")
        audio = result.audios[0]
        used = audio.get("params", {})
        meta = {k: used.get(k) for k in ("bpm", "keyscale", "timesignature", "duration", "caption", "lyrics")}
        return Result(audio=Path(audio["path"]), meta=meta)
