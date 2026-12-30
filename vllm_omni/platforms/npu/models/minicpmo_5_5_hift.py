# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-o 5.5 streaming HiFT bridge for minicpmo-utils 2.0.2.

Use make_bounded_vocoder(hift) after strict loading and .float().to(device).eval().
FP64 pitch, oscillator phase, STFT/ISTFT and streaming state stay on the CPU.
The FP32 upsampling, source, residual and output convolution stacks run on NPU.
This is an eager correctness path, not an implementation for graph capture.
"""

from __future__ import annotations

import logging
from types import MethodType

import torch
from stepaudio2.causal_vocoder.bounded_vocoder import BoundedVocoder
from stepaudio2.causal_vocoder.generator import CausalHiFTGenerator


def _to_decoder(layer, args, output):
    # The causal pre-convolution runs on host. Its weight also determines
    # the device of BoundedVocoder.reset()'s mel, source and FP64 phase state.
    return output.to(layer._minicpm_decoder_device)


def _stft(self, x):
    # The pinned source is CPU. Keep complex tensors off the accelerator.
    real, imag = type(self)._stft(self, x.cpu())
    device = self.conv_pre._minicpm_decoder_device
    return real.contiguous().to(device), imag.contiguous().to(device)


def _istft(self, magnitude, phase):
    return type(self)._istft(self, magnitude.cpu(), phase.cpu())


class _SplitBoundedVocoder(BoundedVocoder):
    @torch.inference_mode()
    def stream(self, mel, finalize=False):
        # Keep the original bounded history, noise indexing, FP64 phase,
        # right lookahead, sample-count checks and empty final flush intact.
        device = self.model.conv_pre._minicpm_decoder_device
        with torch.amp.autocast(device.type, enabled=False):
            return super().stream(mel.cpu(), finalize=finalize)


def _split_vocoder(hift):
    """Install instance-local bridges; also usable on CPU for parity tests."""
    if not isinstance(hift, CausalHiFTGenerator) or hift.training:
        raise ValueError("Expected eval-mode MiniCPM causal HiFT")
    parameter = next(hift.conv_post.parameters())
    if parameter.dtype != torch.float32:
        raise ValueError("The causal HiFT decoder requires FP32")
    device = parameter.device
    if hasattr(hift.conv_pre, "_minicpm_decoder_device"):
        if device != hift.conv_pre._minicpm_decoder_device:
            raise RuntimeError("Do not relocate HiFT after installing the device bridge")
        return _SplitBoundedVocoder(hift)

    # BoundedVocoder computes excitation at frame rate itself. Its path does
    # not call the non-causal SineGen2._f02sine or linear1d downsampling.
    hift.f0_predictor.cpu()
    hift.m_source.cpu()
    hift.m_source.l_sin_gen.sine_waves = hift.m_source.l_sin_gen.sine_waves.cpu()
    hift.stft_window = hift.stft_window.cpu()
    hift.conv_pre.cpu()
    hift.conv_pre._minicpm_decoder_device = device
    hift.conv_pre.register_forward_hook(_to_decoder)
    hift._stft = MethodType(_stft, hift)
    hift._istft = MethodType(_istft, hift)
    logging.getLogger(__name__).info(
        "Causal HiFT: pitch, phase, pre-conv, transforms and caches on CPU, "
        "FP32 decoder on %s", device,
    )
    return _SplitBoundedVocoder(hift)


def make_bounded_vocoder(hift):
    if next(hift.conv_post.parameters()).device.type != "npu":
        return BoundedVocoder(hift)
    return _split_vocoder(hift)
