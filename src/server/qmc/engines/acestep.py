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

DIT_MODELS = {"turbo": "acestep-v15-turbo", "sft": "acestep-v15-sft", "base": "acestep-v15-base"}
LM_MODELS = {"1.7B": "acestep-5Hz-lm-1.7B", "0.6B": "acestep-5Hz-lm-0.6B", "4B": "acestep-5Hz-lm-4B"}


#: Sizes are the Hugging Face repositories', measured. The core bundle is what `ensure_main_model` fetches.
COMPONENTS = (
    Component("core", "ACE-Step 1.5 core", "core",
               "Turbo diffusion model, audio VAE, text encoder and the 1.7B language model. Required by everything.",
               ("acestep-v15-turbo", "vae", "Qwen3-Embedding-0.6B", "acestep-5Hz-lm-1.7B"), int(10.09 * GB), False),
    Component("sft", "SFT diffusion model", "diffusion",
               "Fine-tuned for quality: 50 steps, guidance. Slower than turbo, finer detail.",
               ("acestep-v15-sft",), int(4.79 * GB)),
    Component("base", "Base diffusion model", "diffusion",
               "The undistilled model: the most controllable, and the slowest.",
               ("acestep-v15-base",), int(4.79 * GB)),
    Component("lm-0.6B", "Language model 0.6B", "language",
               "Smaller planner: faster and lighter, less inventive.", ("acestep-5Hz-lm-0.6B",), int(1.37 * GB)),
    Component("lm-4B", "Language model 4B", "language",
               "Larger planner: the best structure and lyrics, and a lot of memory.",
               ("acestep-5Hz-lm-4B",), int(8.43 * GB)),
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
        ParamSpec("model", "Model", "choice", "turbo", choices=tuple(DIT_MODELS),
                  help="Turbo: fastest (8 steps). SFT: finer quality, slower. Base: slowest, most controllable. "
                       "The first use of SFT or Base downloads several GB."),
        ParamSpec("steps", "Diffusion steps", "int", 8, "Turbo is distilled for 8; SFT and Base want 30–60.",
                  1, 100, 1, by_model={"turbo": 8, "sft": 50, "base": 50}),
        ParamSpec("guidance", "Guidance (CFG)", "float", 7.0, "How strictly the prompt is followed. Turbo has none.",
                  1, 15, 0.5, only_models=("sft", "base")),
        ParamSpec("adg", "Adaptive dual guidance", "bool", False, "Only the Base model supports it.",
                  only_models=("base",)),
        ParamSpec("shift", "Timestep shift", "float", 1.0, "Higher favours structure over fine detail.",
                  1, 5, 0.1, by_model={"turbo": 3.0, "sft": 1.0, "base": 1.0}),
        ParamSpec("thinking", "Plan with the language model", "bool", True,
                  "The LM drafts the song's structure first. Slower, usually better."),
        ParamSpec("lm", "Language model", "choice", "1.7B", choices=tuple(LM_MODELS),
                  help="Which planner. 0.6B and 4B are installed from the dashboard's Models tab."),
        ParamSpec("lm_temperature", "LM temperature", "float", 0.85, "Variety of the plan.", 0, 2, 0.05),
        ParamSpec("format", "Output format", "choice", "flac", choices=("flac", "wav", "mp3")),
    )

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._dit = None
        self._dit_model: str | None = None
        self._llm = None
        self._llm_model: str | None = None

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
        from acestep.model_downloader import check_main_model_exists, check_model_exists

        if component.id == "core":
            return check_main_model_exists(self._checkpoints)
        return check_model_exists(component.dirs[0], self._checkpoints)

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
        if c.id == "core":  # the bundle holds the turbo model and the default planner
            return self._dit_model == "turbo" or self._llm_model == "1.7B"
        if c.kind == "diffusion":
            return self._dit_model == c.id
        return f"lm-{self._llm_model}" == c.id

    def disk_usage(self, model_id: str) -> int:
        component = BY_ID[model_id]
        return sum(tree_size(self._checkpoints / name) for name in component.dirs)

    def install(self, model_id: str) -> None:
        from acestep.model_downloader import download_submodel, ensure_main_model

        component = BY_ID[model_id]
        if component.id == "core":
            ok, msg = ensure_main_model(checkpoints_dir=self._checkpoints)
        else:
            ok, msg = download_submodel(component.dirs[0], checkpoints_dir=self._checkpoints)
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
        parts = [self._dit_model, f"LM {self._llm_model}" if self._llm_model else None]
        return " · ".join(p for p in parts if p)

    def unload(self) -> None:
        with self._lock:
            self._dit = self._llm = None
            self._dit_model = self._llm_model = None
            gc.collect()
            try:
                import mlx.core as mx

                mx.clear_cache()
            except ImportError:  # pragma: no cover - MLX is a hard dependency on this platform
                pass

    # ── Generation ──────────────────────────────────────────────────────────

    def _load(self, model: str, lm: str, run: Run) -> None:
        """The planner and the diffusion model are swapped independently when the request differs."""
        if self._dit is not None and self._dit_model == model and self._llm is not None and self._llm_model == lm:
            return
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        acestep_patches.install()
        from acestep.handler import AceStepHandler
        from acestep.llm_inference import LLMHandler
        from acestep.model_downloader import check_model_exists, download_submodel, ensure_main_model

        root = settings.engine_dir(self.id)
        name, lm_name = DIT_MODELS[model], LM_MODELS[lm]
        run.stage("Checking model files (the first run downloads several GB)")
        ok, msg = ensure_main_model(checkpoints_dir=self._checkpoints)
        if not ok:
            raise RuntimeError(f"Model download failed: {msg}")
        for needed in {name, lm_name}:
            if not check_model_exists(needed, self._checkpoints):
                run.stage(f"Downloading {needed}")
                ok, msg = download_submodel(needed, checkpoints_dir=self._checkpoints)
                if not ok:
                    raise RuntimeError(f"Model download failed: {msg}")
        run.check()

        if self._dit is None or self._dit_model != model:
            run.stage(f"Loading the {model} diffusion model")
            self._dit = None  # release the previous weights before the next ones load
            dit = AceStepHandler()
            msg, ok = dit.initialize_service(
                project_root=str(root), config_path=name, device="auto", offload_to_cpu=False
            )
            if not ok:
                raise RuntimeError(f"DiT failed to load: {msg}")
            self._dit, self._dit_model = dit, model

        if self._llm is None or self._llm_model != lm:
            run.stage(f"Loading the {lm} language model")
            self._llm = None
            llm = LLMHandler()
            msg, ok = llm.initialize(
                checkpoint_dir=str(self._checkpoints), lm_model_path=lm_name,
                backend="mlx", device="auto", offload_to_cpu=False, dtype=None,
            )
            if not ok:
                raise RuntimeError(f"Language model failed to load: {msg}")
            self._llm, self._llm_model = llm, lm

    def generate(self, request: Request, out_dir: Path, run: Run) -> Result:
        from acestep.inference import GenerationConfig, GenerationParams, generate_music

        with self._lock:
            p = request.params
            model = str(p.get("model", "turbo"))
            lm = str(p.get("lm", "1.7B"))
            if model not in DIT_MODELS:
                raise ValueError(f"unknown ACE-Step model {model!r}")
            if lm not in LM_MODELS:
                raise ValueError(f"unknown ACE-Step language model {lm!r}")
            self._load(model, lm, run)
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
                inference_steps=int(p.get("steps", 8 if turbo else 50)),
                shift=float(p.get("shift", 3.0 if turbo else 1.0)),
                guidance_scale=1.0 if turbo else float(p.get("guidance", 7.0)),  # turbo is distilled: no CFG
                use_adg=model == "base" and bool(p.get("adg", False)),
                seed=request.seed,
                thinking=bool(p.get("thinking", True)),
                lm_temperature=float(p.get("lm_temperature", 0.85)),
            )
            config = GenerationConfig(
                batch_size=1, use_random_seed=False, seeds=[request.seed],
                audio_format=str(p.get("format", "flac")),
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
