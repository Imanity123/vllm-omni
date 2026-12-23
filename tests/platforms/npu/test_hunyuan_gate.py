# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")

from vllm_omni.model_executor.models.hunyuan_image3.hunyuan_image3 import _hunyuan_image3_direct_routing
from vllm_omni.platforms.npu.models import hunyuan_rope_norm

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("counts", [None, (1, 0), (1, 1), (0, 0), (0, 1)])
@pytest.mark.parametrize("enabled", [True, False])
def test_decode_gate_dispatch(monkeypatch, counts, enabled):
    metadata = {}
    if counts:
        metadata["layer"] = SimpleNamespace(num_prefills=counts[0], num_decodes=counts[1])
    monkeypatch.setattr(hunyuan_rope_norm, "is_forward_context_available", lambda: counts is not None)
    monkeypatch.setattr(hunyuan_rope_norm, "get_forward_context", lambda: SimpleNamespace(attn_metadata=metadata))
    logits = torch.linspace(-2, 2, 64).view(1, 64)
    hidden = torch.zeros(1, 4096, dtype=torch.bfloat16)
    weights, ids = logits.softmax(-1).topk(8)
    weights = weights / weights.sum(-1, keepdim=True)
    op = Mock(return_value=(weights, ids.int(), None))
    monkeypatch.setattr(torch_npu, "npu_moe_gating_top_k", op, raising=False)
    w, i = _hunyuan_image3_direct_routing(hidden, logits, 8, False, topk_first=False, fused_gate=enabled)
    if enabled and counts == (0, 1):
        op.assert_called_once()
        assert op.call_args.kwargs["renorm"] == 1
        assert op.call_args.kwargs["norm_type"] == 0
    else:
        op.assert_not_called()
    assert torch.equal(w, weights.bfloat16().float())
    assert i.dtype == torch.int32 and torch.equal(i, ids.int())
