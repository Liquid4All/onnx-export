"""
d1-openvino-export (d1.ov_export) on the tiny d1 checkpoint (tests/test_lfm3_vl/tiny.py's LFM3-VL
with d1's keys) and d1.session's OvSystemOne on its IRs, on the CPU (no download; skipped without
the openvino extra):

- the IRs through OvSystemOne.forward (text embeddings, vision encoder, merge, language model)
  against the LFM3-VL reference under d1's set mask, as test_tiny_export checks the ONNX decoder,
  and the fp16 and int8 IRs against the fp32 ones;
- the NPU's padded static shapes against the unpadded row;
- the language model IR's I/O and ops: nothing data-dependent for the NPU;
- system_one_batch on the IRs with d1-2B's host code against OrtSystemOne on the ONNX export.

Run with:
    uv run --extra openvino pytest tests/test_d1/test_tiny_openvino.py -v
"""

import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("openvino")
pytest.importorskip("optimum.intel")

from liquidonnx.d1.export import copy_checkpoint_files  # noqa: E402
from liquidonnx.d1.ov_export import export  # noqa: E402
from liquidonnx.d1.session import NPU_LENGTHS, load  # noqa: E402

from ..test_lfm3_vl.reference.loader import load_reference  # noqa: E402
from ..test_lfm3_vl.test_tiny_export import cosine, pixels  # noqa: E402
from .conftest import INVOICE, PICTURE_QUESTIONS  # noqa: E402
from .test_answers import differences  # noqa: E402
from .test_tiny_export import GRID, packed_row, reference_outputs  # noqa: E402
from .test_tiny_session import add_host_code  # noqa: E402

FORMATS = ("fp32", "fp16", "int8")
# OpenVINO ops whose output depends on input values in ways the NPU compiler cannot take: the ONNX
# decoder's NonZero and ScatterND (ScatterNDUpdate) of the media rows
DATA_DEPENDENT = {"NonZero", "ScatterNDUpdate", "Unique"}


@pytest.fixture(scope="module")
def ov_engines(tiny_checkpoint, tmp_path_factory):
    """weight format -> OvSystemOne (CPU) on its export of the tiny checkpoint, with d1-2B's host
    code."""
    model = load_reference(tiny_checkpoint)
    engines = {}
    for weight_format in FORMATS:
        folder = tmp_path_factory.mktemp(f"d1_tiny_openvino_{weight_format}")
        export(model, folder, weight_format)
        copy_checkpoint_files(tiny_checkpoint, folder)
        engines[weight_format] = load(add_host_code(folder), device="CPU")
    return engines


@pytest.fixture(scope="module")
def tiny_reference(tiny_checkpoint):
    return load_reference(tiny_checkpoint)


def ov_outputs(engine, ids, question, slots):
    picture = {"pixel_values": torch.from_numpy(pixels(GRID)), "image_grid_thw": torch.tensor([GRID])}  # fmt: skip
    logits, hidden = engine.forward(ids, question, slots, picture)
    return logits, hidden[0]


# 3 questions: 32 tokens, past the sliding window of 8; 1 question: the whole row both ways
@pytest.mark.parametrize("questions", [[4, 6, 5], [7]], ids=["three", "one"])
def test_forward_matches_reference(ov_engines, tiny_reference, questions):
    ids, question, slots = packed_row(questions)
    expected_logits, expected_hidden = reference_outputs(tiny_reference, ids, question, slots)
    logits, hidden = ov_outputs(ov_engines["fp32"], ids, question, slots)
    np.testing.assert_allclose(logits, expected_logits, rtol=1e-4, atol=2e-3)
    np.testing.assert_allclose(hidden, expected_hidden, rtol=1e-4, atol=1e-4)


# test_tiny_export's floors of the ONNX fp16 and q8 decoders
@pytest.mark.parametrize("weight_format,min_floor,mean_floor", [("fp16", 0.9999, 0.9999), ("int8", 0.98, 0.99)])  # fmt: skip
def test_formats_track_fp32(ov_engines, weight_format, min_floor, mean_floor):
    ids, question, slots = packed_row([4, 6, 5], seed=1)
    got, _ = ov_outputs(ov_engines[weight_format], ids, question, slots)
    expected, _ = ov_outputs(ov_engines["fp32"], ids, question, slots)
    similarity = cosine(got, expected)
    assert similarity.min() > min_floor and similarity.mean() > mean_floor


def test_static_matches_dynamic(ov_engines):
    ids, question, slots = packed_row([4, 6, 5])
    expected = ov_outputs(ov_engines["fp32"], ids, question, slots)
    engine = load(ov_engines["fp32"].model_dir, device="CPU")
    engine.static = True
    got = ov_outputs(engine, ids, question, slots)
    [language] = [model for key, model in engine.compiled_models.items() if key[0] == "language"]
    assert list(language.input("inputs_embeds").get_shape())[:2] == [1, NPU_LENGTHS[0]]
    for have, want in zip(got, expected, strict=True):
        np.testing.assert_allclose(have, want, rtol=1e-4, atol=1e-3)


def test_language_model_graph(ov_engines):
    model = ov_engines["int8"].models["language"]
    assert [i.get_any_name() for i in model.inputs] == [
        "inputs_embeds",
        "attention_mask",
        "question_ids",
        "slot_positions",
    ]
    assert [o.get_any_name() for o in model.outputs] == ["logits", "hidden_states"]
    ops = {op.get_type_name() for op in model.get_ordered_ops()}
    assert not ops & DATA_DEPENDENT, ops & DATA_DEPENDENT


def test_system_one_batch_matches_onnx(ov_engines, tiny_export):
    """A picture and an invoice's reads in one system_one_batch: every answer as OrtSystemOne's
    on the fp32 ONNX export, within the fp32 bounds of test_answers."""
    pixels_rgb = np.random.default_rng(0).integers(0, 256, (240, 320, 3), dtype=np.uint8)
    batch = [(None, PICTURE_QUESTIONS, [Image.fromarray(pixels_rgb)]), (*INVOICE, None)]
    expected = load(add_host_code(tiny_export), "fp32", "cpu").system_one_batch(batch)
    got = ov_engines["fp32"].system_one_batch(batch)
    for want, have in zip(expected, got, strict=True):
        assert not list(differences(want["answers"], have["answers"], 1e-3, 2e-3))
        assert want["usage"] == have["usage"]
