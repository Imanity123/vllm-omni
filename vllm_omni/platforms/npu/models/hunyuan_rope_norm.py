# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Experimental HunyuanImage3 BF16 packed Q/K rotation before native RMSNorm."""

import torch
import triton
import triton.language as tl
from vllm.forward_context import get_forward_context, is_forward_context_available


@triton.jit
def _packed_rope(X, C, S, Q, K, NQ: tl.constexpr, NK: tl.constexpr):
    pid = tl.program_id(0)
    head = pid % (NQ + NK)
    token = pid // (NQ + NK)
    d = tl.arange(0, 128)
    xbase = token * (NQ + 2 * NK) * 128 + head * 128
    a = tl.load(X + xbase + d).to(tl.float32)
    b = tl.load(X + xbase + (d ^ 64)).to(tl.float32)
    c = tl.load(C + token * 128 + d).to(tl.float32)
    s = tl.load(S + token * 128 + d).to(tl.float32)
    # Match the two BF16 products and sum in apply_packed before normalization.
    ac = (a * c).to(tl.bfloat16).to(tl.float32)
    bs = (b * s).to(tl.bfloat16).to(tl.float32)
    rot = (ac + bs).to(tl.bfloat16)
    if head >= NQ:
        tl.store(K + (token * NK + head - NQ) * 128 + d, rot)
    else:
        tl.store(Q + (token * NQ + head) * 128 + d, rot)


def _is_decode_batch() -> bool:
    # Inspect runtime metadata inside the opaque op, outside Dynamo tracing.
    # Hunyuan self-attention layers share the same scheduled batch.
    if not is_forward_context_available():
        return False
    metadata = get_forward_context().attn_metadata
    if not isinstance(metadata, dict) or not metadata:
        return False
    batch = next(iter(metadata.values()))
    return getattr(batch, "num_prefills", None) == 0 and getattr(batch, "num_decodes", 0) > 0


@torch.library.custom_op("omni_hy::packed_rope", mutates_args=())
def packed_rope(
    x: torch.Tensor, cos: torch.Tensor, signed: torch.Tensor, nq: int, nk: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.ndim != 2 or nq <= 0 or nk <= 0 or x.shape[1] != (nq + 2 * nk) * 128:
        raise ValueError("Expected packed QKV with head dimension 128")
    if cos.shape != (x.shape[0], 1, 128) or signed.shape != cos.shape:
        raise ValueError("Expected one pair of rotary factors per token")
    if any(t.device != x.device or t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (x, cos, signed)):
        raise ValueError("Expected contiguous BF16 inputs on the same device")
    if not _is_decode_batch():
        # Match HunyuanImage3RotaryEmbedding.apply_packed for prefill and mixed batches.
        qk = x[:, : (nq + nk) * 128].view(x.shape[0], nq + nk, 128)
        left, right = qk.chunk(2, dim=-1)
        rotated = qk * cos + torch.cat((right, left), dim=-1) * signed
        q, k = rotated.flatten(1).split((nq * 128, nk * 128), dim=-1)
        return q.contiguous(), k.clone(memory_format=torch.contiguous_format)

    q, k = _outputs(x, cos, signed, nq, nk)
    if x.shape[0]:
        _packed_rope[(x.shape[0] * (nq + nk),)](x, cos, signed, q, k, nq, nk)
    return q, k


@packed_rope.register_fake
def _outputs(x, cos, signed, nq, nk):
    return x.new_empty((x.shape[0], nq * 128)), x.new_empty((x.shape[0], nk * 128))
