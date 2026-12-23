# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Decode-only FP32 expert selection for HunyuanImage3 on Ascend A5."""

import torch
import torch_npu
from vllm.logger import init_logger

from vllm_omni.platforms.npu.models.hunyuan_rope_norm import _is_decode_batch

logger = init_logger(__name__)


def is_gate_available() -> bool:
    return callable(getattr(torch_npu, "npu_moe_gating_top_k", None))


@torch.library.custom_op("omni_hy::decode_gate", mutates_args=())
def decode_gate(logits: torch.Tensor, topk: int) -> tuple[torch.Tensor, torch.Tensor]:
    # Read attention metadata at runtime, outside Dynamo tracing.
    if not _is_decode_batch():
        from vllm_omni.model_executor.models.hunyuan_image3.hunyuan_image3 import _hunyuan_image3_select_experts

        weights, indices = _hunyuan_image3_select_experts(logits, topk, False)
        return weights, indices.int()

    weights, indices, _ = torch_npu.npu_moe_gating_top_k(
        logits,
        k=topk,
        k_group=1,
        group_count=1,
        group_select_mode=1,
        renorm=1,
        norm_type=0,
        out_flag=False,
        routed_scaling_factor=1.0,
        eps=1e-20,
        bias=None,
    )
    logger.info_once("HunyuanImage3 Decode executed npu_moe_gating_top_k with renorm=1")
    return weights, indices.int()


@decode_gate.register_fake
def _gate_outputs(logits: torch.Tensor, topk: int) -> tuple[torch.Tensor, torch.Tensor]:
    shape = (logits.shape[0], topk)
    return logits.new_empty(shape), logits.new_empty(shape, dtype=torch.int32)
