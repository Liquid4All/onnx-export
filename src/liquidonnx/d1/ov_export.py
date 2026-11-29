#!/usr/bin/env python3
"""
Export d1 (LiquidAI/d1-2B, LiquidAI/d1-Omni-2B) to OpenVINO IR with optimum-intel's exporter, for
d1-infer --device (d1.session's OvSystemOne) and the Intel NPU.

d1's config.json is LFM3-VL's or LFM3-Omni's (model_type lfm3_vl, lfm3_omni) with architectures
["D1Model"], whose auto_map names only AutoModel, and d1 reads one forward under its "set" mask: the
stock lfm3_vl / lfm3_omni exports (a stateful causal language model) cannot serve it. This module
registers a "d1" export config with optimum-intel's TasksManager on import, and main() exports a
D1Model under it through optimum.exporters.openvino.export_from_model (model.config
.export_model_type "d1"). The config, the dummy input generator and the language model's forward
and the modules the IRs are traced from (D1LanguageModel, D1VisionEmbeddings, D1AudioEncoder) are
the parts that would move to optimum-intel's model_configs.py, input_generators.py and
model_patcher.py; the vision encoder runs its LFM3-Omni forward, the audio encoder a copy of it
that takes feature_lengths.

    {output}/
    ├── config.json, processor_config.json, tokenizer*.json, chat_template.jinja,
    │   calibration.json, LICENSE, *.py                 (the checkpoint's, verbatim: d1.session)
    ├── openvino_language_model.xml / .bin
    │     inputs_embeds [B, T, H] float32   text embeddings with the media rows merged on the host
    │     attention_mask [B, T] int64       0 on right padding
    │     question_ids [B, T] int64         -1 on the state and padding, k on question k
    │     slot_positions [N] int64          flat positions b * T + t of the answer slots
    │     → logits [N, V], hidden_states [B, T, H] (final norm, for pointer reads)
    ├── openvino_text_embeddings_model.xml   input_ids [B, T] → [B, T, H]
    ├── openvino_vision_embeddings_model.xml pixel_values [N, gh, gw, D] (raster order)
    │                                         → [N, gh * gw / merge², H]
    └── openvino_audio_encoder_model.xml     (d1-Omni) input_features [B, mels, F], feature_lengths
                                              [B] (frames past them are padding) → [B, ⌈F/8⌉, H]

The language model takes the d1 ONNX decoder's question_ids and slot_positions (d1.decoder), with
the media already in inputs_embeds and nothing data-dependent in the graph (no NonZero, no
ScatterND), so it compiles for the NPU at static [1, T]. --weight-format int8 (the default)
compresses every weight of every IR to int8 symmetric with nncf, int4 the language and encoder
matmuls to int4 symmetric in groups of 128 (int8 for the rest), which changes answers.

Usage:
    uv run --extra openvino d1-openvino-export -m LiquidAI/d1-2B exports/d1-2B-OpenVINO
    uv run --extra openvino d1-openvino-export -m LiquidAI/d1-Omni-2B --weight-format fp16 \\
        exports/d1-Omni-2B-OpenVINO-fp16
"""

import argparse
import copy
import enum
import logging
import pathlib

import nncf
import openvino as ov
import torch
from optimum.exporters.openvino import export_from_model
from optimum.exporters.openvino.input_generators import DummyLfm3VlInputGenerator
from optimum.exporters.openvino.model_configs import (
    BaseVLMOpenVINOConfig,
    get_vlm_text_embeddings_config,
    register_in_tasks_manager,
)
from optimum.exporters.openvino.model_patcher import (
    _lfm3_attention_forward,
    _lfm3_lm_config,
    _lfm3_short_conv_forward,
    lfm3_omni_vision_embeddings_forward,
)
from optimum.exporters.openvino.patching_utils import ModelPatcher
from optimum.intel import OVConfig
from optimum.utils.input_generators import DTYPE_MAPPER, DummyInputGenerator

from liquidonnx.d1.config import REVISIONS, load_config
from liquidonnx.d1.export import CHECKPOINT_PATTERNS, copy_checkpoint_files
from liquidonnx.genai_builder import resolve_checkpoint

logger = logging.getLogger(__name__)

WEIGHT_FORMATS = ("fp32", "fp16", "int8", "int4")


# === Language model ===


def d1_language_model_forward(
    lm_config,
    layers,
    final_norm,
    lm_head,
    inputs_embeds,
    attention_mask,
    question_ids,
    slot_positions,
):
    """One forward of the LFM3 language model under d1's set attention (attention.py Sees.rows):
    on the full-attention layers a query sees a real key when either is on the state or both are
    on one question; the sliding layers and short convolutions stay causal. Returns the LM head at
    the slots [N, V] and the final norm's output [B, T, H]."""
    # shortcut: copies lfm3_language_model_forward's RoPE and layer loop; upstream, share them
    batch_size, seq_len, hidden_size = inputs_embeds.shape
    dtype = inputs_embeds.dtype
    positions = torch.arange(seq_len)
    real = attention_mask[:, None, None, :].bool()
    query, key = question_ids[:, None, :, None], question_ids[:, None, None, :]
    full = ((query < 0) | (key < 0) | (query == key)) & real
    distance = positions[:, None] - positions[None, :]
    sliding = ((distance >= 0) & (distance < lm_config.sliding_window))[None, None] & real
    # finite in f16, as optimum-intel's LFM3 masks
    zero, low = torch.zeros((), dtype=dtype), torch.finfo(torch.float16).min
    masks = {
        "full_attention": torch.where(full, zero, low),
        "sliding_attention": torch.where(sliding, zero, low),
    }
    rope = {}
    for layer_type, inv_freq in lm_config.inv_freq.items():
        freqs = positions[:, None].float() * inv_freq[None, :].float()
        angles = torch.cat((freqs, freqs), dim=-1)
        rope[layer_type] = (angles.cos()[None, None], angles.sin()[None, None])

    conv_state = torch.zeros(batch_size, hidden_size, lm_config.conv_L_cache, dtype=dtype)
    empty = torch.zeros(batch_size, lm_config.num_kv_heads, 0, lm_config.head_dim, dtype=dtype)
    hidden_states = inputs_embeds
    for layer, layer_type in zip(layers, lm_config.layer_types, strict=True):
        operator_input = layer.operator_norm(hidden_states)
        if layer_type == "conv":
            output, _ = _lfm3_short_conv_forward(
                layer.conv, operator_input, attention_mask, conv_state
            )
        else:
            output, _, _ = _lfm3_attention_forward(
                layer.self_attn, operator_input, *rope[layer_type], masks[layer_type], empty, empty,
                lm_config,
            )  # fmt: skip
        if hasattr(layer, "post_operator_norm"):
            output = layer.post_operator_norm(output)
        hidden_states = hidden_states + output
        ffn_output = layer.feed_forward(layer.ffn_norm(hidden_states))
        if hasattr(layer, "post_ffn_norm"):
            ffn_output = layer.post_ffn_norm(ffn_output)
        hidden_states = hidden_states + ffn_output
    hidden_states = final_norm(hidden_states)
    # [B, T, H] → [B*T, H] → [N, H]; lm_head as a module, for the 16-bit weight handling of tracing
    logits = lm_head(hidden_states.reshape(-1, hidden_size)[slot_positions])
    return logits, hidden_states


def d1_audio_encoder_forward(self, input_features, feature_lengths):
    """lfm3_omni_audio_encoder_forward with feature_lengths for the downsampler, which zeroes the
    frames past each clip's length after every stage, so a clip zero-padded to a static frame count
    gives the rows of the unpadded clip."""
    # shortcut: copies lfm3_omni_audio_encoder_forward; upstream, give it feature_lengths
    encoder = self.model.audio_encoder
    lfm = encoder.lfm
    features = input_features.to(encoder.downsample.conv_in.weight.dtype)
    hidden_states = encoder.downsample(features, feature_lengths).transpose(1, 2)
    positions = torch.arange(hidden_states.shape[1])
    distance = positions[:, None] - positions[None, :]
    allowed = (distance >= 0) & (distance < encoder.config.sliding_window)
    min_value = torch.finfo(torch.float16).min
    mask = torch.zeros_like(allowed, dtype=hidden_states.dtype).masked_fill(~allowed, min_value)
    position_ids = positions.unsqueeze(0)
    position_embeddings = lfm.rotary_emb(hidden_states, position_ids)
    for layer in lfm.layers:
        hidden_states = layer(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=mask[None, None] if layer.is_attention_layer else None,
            position_ids=position_ids,
            past_key_values=None,
        )
    return self.model.audio_projector(lfm.embedding_norm(hidden_states))


# traced from wrappers: a patched D1Model forward fails torch.jit.trace's check on d1-2B


class D1LanguageModel(torch.nn.Module):
    """D1Model's language model (model.model.language_model) and tied lm_head as
    d1_language_model_forward."""

    def __init__(self, model):
        super().__init__()
        language_model = model.model.language_model
        self.layers, self.norm = language_model.layers, language_model.embedding_norm
        self.lm_head = model.lm_head
        self.lm_config = _lfm3_lm_config(model.config.text_config)
        self.config = model.config

    def forward(self, inputs_embeds, attention_mask, question_ids, slot_positions):
        logits, hidden_states = d1_language_model_forward(
            self.lm_config,
            self.layers,
            self.norm,
            self.lm_head,
            inputs_embeds,
            attention_mask,
            question_ids,
            slot_positions,
        )
        return {"logits": logits, "hidden_states": hidden_states}


class D1Encoder(torch.nn.Module):
    """D1Model's encoder parts under model.* as optimum-intel's LFM3-Omni forwards read them."""

    PARTS = ()

    def __init__(self, model):
        super().__init__()
        self.model = torch.nn.Module()
        for name in self.PARTS:
            setattr(self.model, name, getattr(model.model, name))
        self.config = model.config


class D1VisionEmbeddings(D1Encoder):
    """The vision tower and projector through lfm3_omni_vision_embeddings_forward: raster-order
    patches, 2D RoPE from constants."""

    PARTS = ("vision_tower", "multi_modal_projector")

    def forward(self, pixel_values):
        return {"last_hidden_state": lfm3_omni_vision_embeddings_forward(self, pixel_values)}


class D1AudioEncoder(D1Encoder):
    """d1-Omni's speech encoder and projector through d1_audio_encoder_forward."""

    PARTS = ("audio_encoder", "audio_projector")

    def forward(self, input_features, feature_lengths):
        features = d1_audio_encoder_forward(self, input_features, feature_lengths)
        return {"last_hidden_state": features}


class DummyD1InputGenerator(DummyInputGenerator):
    """The language model's inputs: rows of a state then two questions, the last row right-padded
    inside its second question, a slot at the end of each question; and the speech encoder's
    input_features (d1-Omni)."""

    SUPPORTED_INPUT_NAMES = (
        "inputs_embeds",
        "attention_mask",
        "question_ids",
        "slot_positions",
        "input_features",
        "feature_lengths",
    )
    # not a multiple of the speech encoder's stride (8), as DummyLfm3AudioInputGenerator's
    NUM_MEL_FRAMES = 59

    def __init__(self, task, normalized_config, batch_size=2, sequence_length=16, **kwargs):
        config = normalized_config.config
        self.task = task
        self.batch_size, self.sequence_length = batch_size, sequence_length
        self.hidden_size = config.text_config.hidden_size
        audio = getattr(config, "audio_encoder_config", None)
        self.num_mel_bins = audio.num_mel_bins if audio is not None else None

    def generate(self, input_name, framework="pt", int_dtype="int64", float_dtype="fp32"):
        batch, length = self.batch_size, self.sequence_length
        first, second = length // 2, 3 * length // 4
        if input_name == "inputs_embeds":
            shape = [batch, length, self.hidden_size]
            return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)
        if input_name == "input_features":
            shape = [1, self.num_mel_bins, self.NUM_MEL_FRAMES]
            return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)
        dtype = getattr(DTYPE_MAPPER, framework)(int_dtype)
        if input_name == "feature_lengths":
            return self.constant_tensor([1], self.NUM_MEL_FRAMES, dtype, framework)
        if input_name == "attention_mask":
            mask = self.constant_tensor([batch, length], 1, dtype, framework)
            mask[-1, second + 1 :] = 0
            return mask
        if input_name == "question_ids":
            question = self.constant_tensor([batch, length], -1, dtype, framework)
            question[:, first:second] = 1
            question[:, second:] = 2
            question[-1, second + 1 :] = -1
            return question
        if input_name == "slot_positions":
            slots = self.constant_tensor([3], second - 1, dtype, framework)
            slots[1], slots[2] = length - 1, (batch - 1) * length + second - 1
            return slots
        raise ValueError(f"Unsupported input {input_name} for {self.__class__.__name__}")


# === Export config ===


class D1ConfigBehavior(enum.StrEnum):
    """The IRs of D1Model, paths relative to it."""

    LANGUAGE = "language"  # model.language_model + lm_head under the set mask
    TEXT_EMBEDDINGS = "text_embeddings"  # model.language_model.embed_tokens
    VISION_EMBEDDINGS = "vision_embeddings"  # model.vision_tower + model.multi_modal_projector
    AUDIO_ENCODER = "audio_encoder"  # model.audio_encoder + model.audio_projector (d1-Omni)


@register_in_tasks_manager("d1", "feature-extraction", library_name="transformers")
class D1OpenVINOConfig(BaseVLMOpenVINOConfig):
    # transformers of this project's uv.lock and of the NPU-proven exports
    MIN_TRANSFORMERS_VERSION = "5.19.0"
    MAX_TRANSFORMERS_VERSION = "5.20.0"
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyLfm3VlInputGenerator, DummyD1InputGenerator)

    _INPUTS = {
        D1ConfigBehavior.LANGUAGE: {
            "inputs_embeds": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "question_ids": {0: "batch_size", 1: "sequence_length"},
            "slot_positions": {0: "num_slots"},
        },
        D1ConfigBehavior.VISION_EMBEDDINGS: {
            "pixel_values": {0: "num_images", 1: "grid_height", 2: "grid_width"}
        },
        D1ConfigBehavior.AUDIO_ENCODER: {
            "input_features": {0: "batch_size", 2: "num_frames"},
            "feature_lengths": {0: "batch_size"},
        },
    }
    _OUTPUTS = {
        D1ConfigBehavior.LANGUAGE: {
            "logits": {0: "num_slots"},
            "hidden_states": {0: "batch_size", 1: "sequence_length"},
        },
        D1ConfigBehavior.VISION_EMBEDDINGS: {
            "last_hidden_state": {0: "num_images", 1: "num_image_tokens"}
        },
        D1ConfigBehavior.AUDIO_ENCODER: {
            "last_hidden_state": {0: "batch_size", 1: "num_audio_tokens"}
        },
    }
    _MODULES = {
        D1ConfigBehavior.LANGUAGE: D1LanguageModel,
        D1ConfigBehavior.VISION_EMBEDDINGS: D1VisionEmbeddings,
        D1ConfigBehavior.AUDIO_ENCODER: D1AudioEncoder,
    }

    def __init__(
        self,
        config,
        task="feature-extraction",
        int_dtype="int64",
        float_dtype="fp32",
        behavior=D1ConfigBehavior.VISION_EMBEDDINGS,
        preprocessors=None,
        **kwargs,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            preprocessors=preprocessors,
        )
        self._behavior = D1ConfigBehavior(behavior)
        self._orig_config = config
        behaviors = [behavior.value for behavior in D1ConfigBehavior]
        if getattr(config, "audio_encoder_config", None) is None:
            behaviors.remove(D1ConfigBehavior.AUDIO_ENCODER.value)
        self.SUPPORTED_BEHAVIORS = behaviors

    @property
    def inputs(self):
        return copy.deepcopy(self._INPUTS.get(self._behavior, {}))

    @property
    def outputs(self):
        return copy.deepcopy(self._OUTPUTS.get(self._behavior, {}))

    def with_behavior(self, behavior):
        behavior = D1ConfigBehavior(behavior)
        if behavior == D1ConfigBehavior.TEXT_EMBEDDINGS:
            return get_vlm_text_embeddings_config(
                "lfm3",
                self._orig_config.text_config,
                self.int_dtype,
                self.float_dtype,
                self.MIN_TRANSFORMERS_VERSION,
                self.MAX_TRANSFORMERS_VERSION,
            )
        return self.__class__(
            self._orig_config,
            task=self.task,
            int_dtype=self.int_dtype,
            float_dtype=self.float_dtype,
            behavior=behavior,
            preprocessors=self._preprocessors,
        )

    def get_model_for_behavior(self, model, behavior):
        behavior = D1ConfigBehavior(behavior)
        if behavior == D1ConfigBehavior.TEXT_EMBEDDINGS:
            text_embedding = model.get_input_embeddings()
            text_embedding.config = model.config
            return text_embedding
        return self._MODULES[behavior](model)

    def patch_model_for_export(self, model, model_kwargs=None):
        # _MODULES' forwards are the exported ones; BaseVLMOpenVINOConfig's vision patcher is not
        return ModelPatcher(self, model, model_kwargs=model_kwargs)


# === Export ===


def compression(weight_format: str) -> dict | None:
    """nncf.compress_weights arguments of a weight format, None for a float one."""
    return {
        "int8": {"mode": nncf.CompressWeightsMode.INT8_SYM},
        "int4": {
            "mode": nncf.CompressWeightsMode.INT4_SYM,
            "group_size": 128,
            "ratio": 1.0,
            "backup_mode": nncf.BackupMode.INT8_SYM,
        },
    }.get(weight_format)


def export(model, output: pathlib.Path, weight_format: str = "int8") -> list[pathlib.Path]:
    """A loaded D1Model's IRs in output (export_from_model under D1OpenVINOConfig), weights in
    weight_format; returns their paths."""
    # optimum-intel picks the export config by export_model_type, which must not reach stock LFM3
    if model.config.architectures != ["D1Model"]:
        raise ValueError(f"not a d1 checkpoint: architectures {model.config.architectures}")
    model.config.export_model_type = "d1"
    names = export_from_model(
        model,
        output,
        task="feature-extraction",
        ov_config=OVConfig(dtype="fp16" if weight_format == "fp16" else "fp32"),
        stateful=False,
        preprocessors=[],
    )
    paths = [output / name for name in names]
    kwargs = compression(weight_format)
    if kwargs is not None:
        core = ov.Core()
        for path in paths:
            logger.info(f"Compressing {path.name} to {weight_format}...")
            compressed = nncf.compress_weights(core.read_model(path), **kwargs)
            staged = path.with_name(f"{path.stem}.staged.xml")
            ov.save_model(compressed, staged, compress_to_fp16=True)
            del compressed
            staged.replace(path)
            staged.with_suffix(".bin").replace(path.with_suffix(".bin"))
    return paths


def main():
    parser = argparse.ArgumentParser(
        description="Export d1 to OpenVINO IR",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("-m", "--model", required=True, help="Hugging Face ID or local folder")
    parser.add_argument(
        "--weight-format",
        choices=WEIGHT_FORMATS,
        default="int8",
        help="int8: int8 symmetric weights (default, the NPU's); int4 changes answers",
    )
    parser.add_argument("output", type=pathlib.Path, help="Output folder")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    from transformers import AutoModel

    revision = REVISIONS.get(args.model)
    checkpoint = resolve_checkpoint(args.model, CHECKPOINT_PATTERNS, revision=revision)
    # D1Model with d1_attention "set" only, as d1-export
    load_config(checkpoint)
    model = AutoModel.from_pretrained(checkpoint, trust_remote_code=True, dtype=torch.float32)
    export(model.eval(), args.output, args.weight_format)
    # after the export: its config.json is the loaded config's, the folder's must be verbatim
    copy_checkpoint_files(checkpoint, args.output)
    logger.info(f"{args.model} ({revision or 'main'}) as {args.weight_format} in {args.output}")


if __name__ == "__main__":
    main()
