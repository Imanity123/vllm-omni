# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise the causal StepAudio2 adapter without loading model weights."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def decoder():
    pytest.importorskip("stepaudio2")
    from vllm_omni.platforms.npu.models.minicpmo_5_5_token2wav import NPUToken2wav

    instance = NPUToken2wav.__new__(NPUToken2wav)
    instance.device = torch.device("cpu")
    instance.float16 = False
    instance.n_timesteps = 10
    return instance


def test_resample_workaround_is_scoped(decoder):
    def fail(prompt):
        assert not torch.backends.mkldnn.enabled
        raise ValueError("bad reference")

    decoder._encode_prompt = fail
    with torch.backends.mkldnn.flags(enabled=True):
        with pytest.raises(ValueError, match="bad reference"):
            decoder._prepare_prompt("reference.wav")
        assert torch.backends.mkldnn.enabled


def test_prompt_cache_and_empty_final_flush(decoder):
    codes = torch.arange(4).unsqueeze(0)
    mel = torch.zeros(1, 8, 80)
    emb = torch.ones(1, 3)
    decoder.cache = {}
    decoder._prepare_prompt = Mock(return_value=(codes, None, emb, mel, None))
    decoder.flow = SimpleNamespace(
        pre_lookahead_len=3,
        setup_cache=Mock(return_value={"offset": 0}),
        inference_chunk=Mock(return_value=(mel, {"offset": 1})),
    )
    decoder.bounded_vocoder = SimpleNamespace(reset=Mock(), cache={"mel": torch.ones(1, 80, 4)})
    decoder._trim_estimator_cache = Mock()
    decoder._trim_conformer_cache = Mock()
    decoder._apply_prefix_mel_floor = lambda x: x
    decoder._stream_vocode = Mock(return_value=torch.tensor([[0.25, -0.25]]))

    decoder.set_stream_cache("ref")
    decoder.set_stream_cache("ref")
    decoder._prepare_prompt.assert_called_once_with("ref")
    assert decoder.bounded_vocoder.reset.call_count == 2
    setup = decoder.flow.setup_cache.call_args
    torch.testing.assert_close(setup.args[0], torch.tensor([[0, 1, 2, 3, 0, 1, 2]]))
    assert setup.kwargs["n_timesteps"] == 10
    assert decoder.hift_cache_dict["first_chunk"].item() == 1
    assert decoder.hift_cache_dict["gate_pos"].item() == 0

    with pytest.raises(ValueError, match="set_stream_cache"):
        decoder.stream([1, 2, 3, 4], prompt_wav="other")
    with pytest.raises(ValueError, match="lookahead"):
        decoder.stream([1, 2, 3])

    decoder.stream([1, 2, 3, 4], return_waveform=True)
    assert decoder.stream_cache["offset"] == 1
    chunk = decoder.flow.inference_chunk.call_args.kwargs
    assert chunk["n_timesteps"] == 10 and chunk["token"].dtype == torch.int32
    assert chunk["token"].device == decoder.device
    decoder._trim_estimator_cache.assert_called_once_with(8)
    decoder._trim_conformer_cache.assert_called_once_with(8)

    decoder.stream([], last_chunk=True, return_waveform=True)
    decoder.flow.inference_chunk.assert_called_once()
    final_mel, finalize = decoder._stream_vocode.call_args.args
    assert finalize and final_mel.shape == (1, 80, 0)
