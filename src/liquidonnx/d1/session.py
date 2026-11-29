"""
d1 on onnxruntime: the checkpoint's own host code, which d1-export copies into the folder, with the
ONNX graphs in place of its PyTorch forward.

The host code (about 2.5k lines of the checkpoint's Python) is d1's API and everything around the
forward: question validation, prompts, set packing (attention.pack_set), answer slots, pointer
reads, readouts, calibration and typed answers (runner.SlotReader, api.SystemOneApi). Its
SlotReader runs under any engine that gives `_batches` and `_slot_logits`; OrtSystemOne's:

    _batches      one sequence a forward (no right padding)
    _slot_logits  the vision and audio encoders over the row's processor outputs, then the decoder
                  with question_ids from the packed row: log-softmax of the slot logits, and
                  pointer.read_logits over hidden_states for the read slots, as slots.slot_logits
                  does over the PyTorch model's last hidden state

Everything else (run, the batched readouts) is the checkpoint's SystemOne's. Pictures and audio go
through the checkpoint's processor (trust_remote_code on the export folder).

OvSystemOne is the same engine on the OpenVINO IRs of a d1-openvino-export folder (load(...,
device=...)): the text embeddings on the CPU, the vision and audio encoders on the device, the
media rows merged into inputs_embeds on the host, then the language model over the row. The CPU and
GPU run each row and clip at its own length; the NPU (static) compiles static shapes, the row
right-padded to NPU_LENGTHS with its slots padded to a multiple of 32, each clip to NPU_FRAMES.
"""

import hashlib
import importlib
import json
import logging
import pathlib
import sys
import types

import numpy as np

from liquidonnx.d1.config import load_config
from liquidonnx.lfm3.session import PREFERRED, default_ep, load_session, load_tokenizer
from liquidonnx.lfm3_omni.session import BUNDLES as OMNI_BUNDLES
from liquidonnx.lfm3_vl.session import BUNDLES as VL_BUNDLES
from liquidonnx.lfm3_vl.session import run_vision

logger = logging.getLogger(__name__)

# precision -> graph role -> file: LFM3-VL's decoder and vision encoder names, LFM3-Omni's audio
# encoder (d1-Omni only)
BUNDLES = {
    precision: {
        "decoder": decoder,
        "vision_encoder": vision,
        "audio_encoder": OMNI_BUNDLES[precision]["audio_encoder"],
    }
    for precision, (decoder, vision) in VL_BUNDLES.items()
}
HOST_MODULES = ("api", "calibration", "lfm3", "pointer", "prompt", "runner")
# the language model lengths the Prestige NPU ran: 256 plain, the others through NPUW
NPU_LENGTHS = (256, 1024, 2176, 4352)
NPU_SLOTS = 32
# shortcut: only 640 frames ran on the NPU; run longer clips there before relying on them
NPU_FRAMES = (640, 1280, 2560, 5120, 10240)
# a plain NPU compile of the language model does not finish at T = 1024 in 16 minutes
NPUW = {"NPU_USE_NPUW": "YES", "NPUW_DEVICES": "NPU", "NPUW_FOLD": "YES"}


def roles(model_dir: str | pathlib.Path) -> tuple[str, ...]:
    """The graphs a bundle of the folder runs."""
    audio = load_config(model_dir).audio is not None
    return ("decoder", "vision_encoder") + ("audio_encoder",) * audio


def available_precisions(model_dir: str | pathlib.Path, ep: str = "cpu") -> list[str]:
    """Bundles whose files the export folder has, in PREFERRED order for ep."""
    onnx_dir = pathlib.Path(model_dir) / "onnx"
    needed = roles(model_dir)
    return [
        precision
        for precision in PREFERRED[ep]
        if precision in BUNDLES
        and all((onnx_dir / BUNDLES[precision][role]).exists() for role in needed)
    ]


def host_code(model_dir: str | pathlib.Path) -> types.SimpleNamespace:
    """HOST_MODULES of the folder's copy of the checkpoint code, imported as one package (its
    modules import each other relatively), once a folder a process. lfm3 registers the LFM3
    families' answer lead (prompt.LEADS).

    attention.py registers its attention function with transformers as "d1" on import, which
    this runtime never calls. A PyTorch d1 model loaded in the process keeps its own: the
    function checks for its own copy's mask class."""
    from transformers import AttentionInterface
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    folder = pathlib.Path(model_dir).resolve()
    # The folder stays as exported (it is what gets uploaded): no __pycache__ beside the code. Its
    # modules import more of it lazily, so this holds for the process.
    sys.dont_write_bytecode = True
    package = f"liquidonnx_d1_host_{hashlib.sha1(str(folder).encode()).hexdigest()[:12]}"
    if package not in sys.modules:
        module = types.ModuleType(package)
        module.__path__ = [str(folder)]
        sys.modules[package] = module
    live = ALL_ATTENTION_FUNCTIONS.get("d1")
    modules = {name: importlib.import_module(f"{package}.{name}") for name in HOST_MODULES}
    if live is not None:
        AttentionInterface.register("d1", live)
    return types.SimpleNamespace(**modules)


def load(
    model_dir: str | pathlib.Path,
    precision: str | None = None,
    ep: str | None = None,
    tf32: bool = True,
    set_size: int | None = None,
    device: str | None = None,
):
    """The folder's OrtSystemOne: system_one(state, questions, media) and system_one_batch as the
    checkpoint's model has them. precision: a BUNDLES key, by default the first exported one of
    PREFERRED for ep (CUDA when available). set_size: questions packed after one state (the
    checkpoint's d1_set_size by default). device: an OpenVINO device (CPU, GPU, NPU) to run the
    folder's d1-openvino-export IRs on, an OvSystemOne, instead of onnxruntime."""
    host = host_code(model_dir)
    if device is not None:
        return engine_class(host, openvino=True)(model_dir, None, device, tf32, set_size)
    return engine_class(host)(model_dir, precision, ep, tf32, set_size)


def padded(n: int, sizes: tuple[int, ...]) -> int:
    """The first of sizes that holds n."""
    size = next((size for size in sizes if size >= n), None)
    if size is None:
        raise ValueError(f"{n} is over the largest static size {sizes[-1]}")
    return size


def engine_class(host: types.SimpleNamespace, openvino: bool = False) -> type:
    """OrtSystemOne over the host code's SlotReader and SystemOneApi, or its OvSystemOne."""
    import torch

    runner = host.runner

    class OrtSystemOne(runner.SlotReader, host.api.SystemOneApi):
        run = runner.SystemOne.run
        _readouts = runner.SystemOne._readouts

        def __init__(self, model_dir, precision, ep, tf32, set_size):
            """What SystemOne.__init__ sets, from the export folder: tokenizer, answer lead,
            calibration, prompt styles and the config's d1_* settings (_serve)."""
            self.model_dir = pathlib.Path(model_dir)
            raw = json.loads((self.model_dir / "config.json").read_text())
            self.config = load_config(self.model_dir)
            self.tokenizer = load_tokenizer(self.model_dir)
            bos = getattr(self.tokenizer, "bos_token", None)
            self.bos = bos if isinstance(bos, str) else ""
            self.lead = host.prompt.default_lead(raw["model_type"], self.tokenizer)
            calibration = self.model_dir / "calibration.json"
            self.calibration = (
                host.calibration.Calibration.load(calibration) if calibration.exists() else None
            )
            self.state_style = host.prompt.DEFAULT_STATE_STYLE
            self.system, self.option_style = host.prompt.DEFAULT_SYSTEM, "desc"
            self._serve(types.SimpleNamespace(**raw), set_size=set_size)
            self.processor, self.revision = None, None
            self.load_sessions(precision, ep or default_ep(), tf32)

        def load_sessions(self, precision: str | None, ep: str, tf32: bool):
            self.ep = ep
            self.precision = precision or next(iter(available_precisions(self.model_dir, ep)), None)
            if self.precision is None:
                raise FileNotFoundError(f"no exported bundle in {self.model_dir / 'onnx'}")
            onnx_dir, files = self.model_dir / "onnx", BUNDLES[self.precision]
            self.sessions = {
                role: load_session(onnx_dir / files[role], ep=ep, tf32=tf32)
                for role in roles(self.model_dir)
            }

        def _load_processor(self):
            from transformers import AutoConfig

            # The checkpoint's config module (native_lfm3*.py) registers its processor classes
            # with transformers; without it AutoProcessor gives the bare tokenizer.
            AutoConfig.from_pretrained(str(self.model_dir), trust_remote_code=True)
            return runner.auto_processor(str(self.model_dir))

        def _batches(self, seqs: list[tuple]) -> list[list[int]]:
            # shortcut: one row a forward; the graph's GroupQueryAttention mask assumes no
            # padding (LFM3Builder), so batching right-padded rows needs that validated first
            return [[j] for j in range(len(seqs))]

        def feature_tokens(self) -> dict[str, int]:
            """Feature input -> its placeholder token."""
            tokens = {
                "image_features": self.config.tokens.image,
                "video_features": self.config.tokens.video,
            }
            if self.config.audio is not None:
                tokens["audio_features"] = self.config.audio.tokens.audio
            return tokens

        def vision(self, pixels: np.ndarray, grids: np.ndarray) -> np.ndarray:
            merge = self.config.vision.merge_size
            return run_vision(self.sessions["vision_encoder"], pixels, grids, merge)

        def audio(self, mel: np.ndarray, n: int) -> np.ndarray:
            """One clip's rows of its first n mel frames [mels, frames]."""
            feed = {"input_features": mel[None, :, :n]}
            return self.sessions["audio_encoder"].run(["audio_features"], feed)[0]

        def features(self, ids: list[int], inputs: dict) -> dict[str, np.ndarray]:
            """The decoder's feature inputs of one row's processor outputs, each checked against
            the row's placeholders."""
            H = self.config.language.hidden_size
            tokens = self.feature_tokens()
            out = dict.fromkeys(tokens)
            for pixels, grid, name in (
                ("pixel_values", "image_grid_thw", "image_features"),
                ("pixel_values_videos", "video_grid_thw", "video_features"),
            ):
                if pixels in inputs:
                    out[name] = self.vision(inputs[pixels].float().numpy(), inputs[grid].numpy())
            if "audio_features" in tokens and "input_features" in inputs:
                mels = inputs["input_features"].float().numpy()
                lengths = inputs["feature_attention_mask"].sum(-1).tolist()
                out["audio_features"] = np.concatenate(
                    [self.audio(mel, n) for mel, n in zip(mels, lengths, strict=True)]
                )
            for name, token in tokens.items():
                rows = out[name] if out[name] is not None else np.zeros((0, H), np.float32)
                if ids.count(token) != len(rows):
                    raise ValueError(f"{ids.count(token)} placeholders, {len(rows)} {name} rows")
                out[name] = rows.astype(np.float32)
            return out

        def forward(self, ids: list[int], question: list[int], positions: list[int], inputs):
            """(logits [N, V], hidden_states [1, S, H]) of one packed row at its slot positions."""
            n = len(ids)
            feed = {
                "input_ids": np.array([ids], dtype=np.int64),
                "attention_mask": np.ones((1, n), dtype=np.int64),
                "position_ids": np.arange(n, dtype=np.int64)[None],
                "question_ids": np.array([question], dtype=np.int64),
                "slot_positions": np.array(positions, dtype=np.int64),
                **self.features(ids, inputs),
            }
            return self.sessions["decoder"].run(["logits", "hidden_states"], feed)

        def _slot_logits(self, seqs: list[tuple], batch: list[int], slots: list[tuple], pointer):
            """The row's code slots' log-probabilities over the vocabulary, and its read slots'
            position logits (pointer.read_logits), as SystemOne._slot_logits gives them."""
            [b] = batch
            _, _, ids, _, question, _, inputs = seqs[b]
            positions = [s[3] for s in slots]
            logits, hidden = self.forward(ids, question, positions, inputs)
            codes = torch.from_numpy(logits)
            reads = None
            if pointer is not None:
                codes = codes[pointer["code_slots"]]
                hidden = torch.from_numpy(hidden)
                states = hidden[pointer["rows"], : pointer["width"]]
                reads = host.pointer.read_logits(hidden[0, positions], states, pointer)
            return codes - torch.logsumexp(codes, dim=-1, keepdim=True), reads

    class OvSystemOne(OrtSystemOne):
        def load_sessions(self, precision: str | None, device: str, tf32: bool):
            """The folder's IRs (d1.ov_export) read once, each compiled on first use at its
            static shape (compiled)."""
            import openvino as ov

            self.ep = self.device = device
            self.static = device == "NPU"
            self.precision = "openvino"
            self.core = ov.Core()
            if device != "CPU":
                cache = pathlib.Path.home() / ".cache" / "liquidonnx" / "openvino"
                self.core.set_property({"CACHE_DIR": str(cache)})
            parts = ["language", "text_embeddings", "vision_embeddings"]
            parts += ["audio_encoder"] * (self.config.audio is not None)
            self.models = {
                part: self.core.read_model(self.model_dir / f"openvino_{part}_model.xml")
                for part in parts
            }
            self.compiled_models = {}

        def compiled(self, part: str, shapes: dict | None = None, device: str | None = None):
            """part compiled on device (the engine's by default): once at each of its static
            shapes when static, else once."""
            device = device or self.device
            static = self.static and shapes is not None
            key = (part, device, str(shapes) if static else None)
            if key not in self.compiled_models:
                model = self.models[part]
                # the GPU's f16 default fails on a Concat
                properties = {} if device == "NPU" else {"INFERENCE_PRECISION_HINT": "f32"}
                if static:
                    model = model.clone()
                    model.reshape({name: list(shape) for name, shape in shapes.items()})
                    length = shapes.get("inputs_embeds", [0, 0])[1]
                    if device == "NPU" and part == "language" and length > NPU_LENGTHS[0]:
                        properties = NPUW
                self.compiled_models[key] = self.core.compile_model(model, device, properties)
            return self.compiled_models[key]

        def vision(self, pixels: np.ndarray, grids: np.ndarray) -> np.ndarray:
            """Each temporal patch's grid from the processor's merge-block order to the raster
            order [1, h, w, D] the IR takes."""
            merge, rows, offset = self.config.vision.merge_size, [], 0
            for t, h, w in grids.tolist():
                for _ in range(t):
                    blocks = pixels[offset : offset + h * w].reshape(h // merge, w // merge, merge, merge, -1)  # fmt: skip
                    offset += h * w
                    raster = blocks.transpose(0, 2, 1, 3, 4).reshape(1, h, w, -1)
                    encoder = self.compiled("vision_embeddings", {"pixel_values": raster.shape})
                    rows.append(encoder(raster)[0][0])
            if offset != len(pixels):
                raise ValueError(f"grids cover {offset} patch rows, pixel_values has {len(pixels)}")
            return np.concatenate(rows)

        def audio(self, mel: np.ndarray, n: int) -> np.ndarray:
            """The rows of the clip's first n frames, three stride-2 convolutions down:
            ceil(n / 8); static, the clip right-padded with zero frames to NPU_FRAMES."""
            length = padded(n, NPU_FRAMES) if self.static else n
            frames = np.zeros((1, mel.shape[0], length), np.float32)
            frames[0, :, :n] = mel[:, :n]
            feed = {"input_features": frames, "feature_lengths": np.array([n], np.int64)}
            shapes = {name: value.shape for name, value in feed.items()}
            return self.compiled("audio_encoder", shapes)(feed)[0][0, : -(-n // 8)]

        def forward(self, ids: list[int], question: list[int], positions: list[int], inputs):
            n, slots, H = len(ids), len(positions), self.config.language.hidden_size
            T, S = n, slots
            if self.static:
                T, S = padded(n, NPU_LENGTHS), -(-slots // NPU_SLOTS) * NPU_SLOTS
            # [1, T, H], right-padded when static: the padding is no key, the slots past N read 0
            feed = {
                "inputs_embeds": np.zeros((1, T, H), np.float32),
                "attention_mask": np.zeros((1, T), np.int64),
                "question_ids": np.full((1, T), -1, np.int64),
                "slot_positions": np.zeros(S, np.int64),
            }
            embeds = feed["inputs_embeds"][0, :n]
            embeds[:] = self.compiled("text_embeddings", device="CPU")([np.array([ids])])[0][0]
            row, tokens = np.array(ids), self.feature_tokens()
            for name, rows in self.features(ids, inputs).items():
                embeds[row == tokens[name]] = rows
            feed["attention_mask"][0, :n] = 1
            feed["question_ids"][0, :n] = question
            feed["slot_positions"][:slots] = positions
            shapes = {name: value.shape for name, value in feed.items()}
            out = self.compiled("language", shapes)(feed)
            return out["logits"][:slots].copy(), out["hidden_states"][:, :n].copy()

    return OvSystemOne if openvino else OrtSystemOne
