# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""HunyuanImage-3.0 shares the same interleaved RoPE factors across decoder layers."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.model_executor.models.hunyuan_image3 import _hunyuan_v1_vendored as vendored
from vllm_omni.model_executor.models.hunyuan_image3.hunyuan_image3 import (
    HunyuanImage3ForConditionalGeneration,
    HunyuanImage3RotaryEmbedding,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("two_dimensional", [False, True])
def test_shared_rotary_factors(dtype, two_dimensional):
    dim, length = 128, 17
    rope = HunyuanImage3RotaryEmbedding(dim)
    indices = torch.arange(length)
    positions = torch.stack((indices, indices * 2, indices // 3)) if two_dimensional else indices
    gen = torch.Generator().manual_seed(17)
    projected = torch.randn(length, 12 * dim, generator=gen, dtype=dtype)

    factors = rope.cos_sin(positions)
    for offset in (0, 1):
        q, k, _ = (projected + offset).split((8 * dim, 2 * dim, 2 * dim), dim=-1)
        assert not q.is_contiguous() and not k.is_contiguous()
        actual = rope(factors, q, k)
        expected = rope(positions, q, k)
        for out, ref in zip(actual, expected, strict=True):
            torch.testing.assert_close(out, ref, atol=0, rtol=0)


def test_interleaved_factors_match_checkpoint_reference():
    rope = HunyuanImage3RotaryEmbedding(head_dim=4, rope_theta=16)
    positions = torch.tensor([[7], [1], [2]])
    cos, sin = rope.cos_sin(positions)
    expected_cos = torch.tensor([[[0.5403023, 0.87758256, 0.5403023, 0.87758256]]])
    expected_sin = torch.tensor([[[0.84147098, 0.47942554, 0.84147098, 0.47942554]]])
    torch.testing.assert_close(cos, expected_cos, rtol=0, atol=1e-7)
    torch.testing.assert_close(sin, expected_sin, rtol=0, atol=1e-7)


def test_model_prepares_factors_once_for_all_local_layers(monkeypatch):
    positions = torch.arange(3)
    hidden = torch.zeros(3, 4)
    layers = [Mock(return_value=(hidden, hidden, None)) for _ in range(2)]
    model = SimpleNamespace(
        config=SimpleNamespace(),
        layers=layers,
        start_layer=0,
        end_layer=len(layers),
        norm=lambda x, residual: (x, residual),
        _maybe_add_hidden_state=lambda *args: [],
    )
    wrapper = SimpleNamespace(model=model, config=SimpleNamespace(hidden_size=4, num_attention_heads=1))
    HunyuanImage3ForConditionalGeneration._replace_rotary_embeddings(wrapper)
    rope = model.shared_rotary_emb
    assert all(layer.self_attn.rotary_emb is rope for layer in layers)
    prepare = Mock(wraps=rope.prepare_factors)
    monkeypatch.setattr(rope, "prepare_factors", prepare)
    monkeypatch.setattr(vendored, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True))
    vendored.HunYuanModel.forward(model, None, positions, None, inputs_embeds=hidden)
    prepare.assert_called_once_with(positions, hidden.dtype)
    factors = layers[0].call_args.args[0]
    assert factors.positions is positions
    assert factors.cos.dtype == hidden.dtype
    assert layers[1].call_args.args[0] is factors


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("multi_axis", [False, True])
@pytest.mark.parametrize("cache_dtype", [torch.float32, torch.bfloat16])
def test_cached_rotary_factors(dtype, multi_axis, cache_dtype, monkeypatch):
    reference = HunyuanImage3RotaryEmbedding(128, rope_theta=12345)
    cached = HunyuanImage3RotaryEmbedding(128, rope_theta=12345, cache_size=32, cache_dtype=cache_dtype)
    assert not cached.state_dict()
    assert cached.factor_cache.dtype == cache_dtype
    compute = Mock(wraps=cached.cos_sin)
    monkeypatch.setattr(cached, "cos_sin", compute)
    y = torch.tensor([31, 0, 7, 7, 2, 0])
    positions = torch.stack((y + 100, y, y.flip(0))) if multi_axis else y
    for n in (1, 6, 3):
        pos = positions[..., :n]
        compute.reset_mock()
        actual = cached.prepare_factors(pos, dtype)
        if cache_dtype == torch.bfloat16 and dtype == torch.float32:
            compute.assert_called_once()
        else:
            compute.assert_not_called()
        expected = reference.prepare_factors(pos, dtype)
        for a, b in zip(actual[1:], expected[1:], strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0, check_stride=True)
        qkv = torch.randn(n, 512, dtype=dtype)
        for a, b in zip(
            cached.apply_packed(actual, qkv, 256, 128),
            reference.apply_packed(expected, qkv, 256, 128),
            strict=True,
        ):
            torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.parametrize("invalid", [-1, 32])
def test_cached_rotary_bounds(invalid):
    rope = HunyuanImage3RotaryEmbedding(128, cache_size=32)
    with pytest.raises(RuntimeError, match="outside cache capacity"):
        rope.prepare_factors(torch.tensor([[0], [1], [invalid]]), torch.float32)
