# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend causal stream for MiniCPM-o 5.5.

Adapted from minicpmo-utils 2.0.2, stepaudio2/token2wav.py (Apache-2.0).
Keep the upstream checkpoint loaders, cache trimming, first-chunk padding,
prefix smoothing and tail handling. Override methods that assume CUDA.
This class is for the causal Duplex path only.
"""

from pathlib import Path

import numpy as np
import onnxruntime as ort
import s3tokenizer
import torch
import torchaudio
from stepaudio2.causal_vocoder.bounded_vocoder import BoundedVocoder
from stepaudio2.flashcosyvoice.utils.audio import mel_spectrogram
from stepaudio2.token2wav import Token2wav, _load_config, load_causal_vocoder
from vllm.logger import init_logger

logger = init_logger(__name__)


class NPUToken2wav(Token2wav):
    """Use the worker's current logical device, including remapped devices."""

    def __init__(self, model_path, float16=False, n_timesteps=10):
        # The upstream constructor queries torch.cuda.current_device unconditionally.
        self.float16 = float16
        self.n_timesteps = int(n_timesteps)
        if self.n_timesteps <= 0:
            raise ValueError("n_timesteps must be positive")
        self.device = torch.device("npu", torch.npu.current_device())
        self.model_path = root = Path(model_path).resolve(strict=True)
        required = (
            "speech_tokenizer_v2_25hz.onnx",
            "campplus.onnx",
            "flow.yaml",
            "flow.pt",
            "config.yaml",
            "hift.pt",
            "hift_original.pt",
        )
        missing = [name for name in required if not (root / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing Step-Audio2 model files under {root}: {missing}")
        self.audio_tokenizer = s3tokenizer.load_model(str(root / required[0])).to(self.device).eval()
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = 1
        self.spk_model = ort.InferenceSession(
            str(root / "campplus.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.flow = _load_config(root / "flow.yaml")["flow"]
        if float16:
            self.flow.half()
        self.flow.load_state_dict(torch.load(root / "flow.pt", map_location="cpu", weights_only=True), strict=True)
        self.flow.to(self.device).eval()
        self.hift, self.vocoder_checkpoint, self.vocoder_config = load_causal_vocoder(root, self.device)
        # Keep both inputs on device for enable_causal_flow_graphs().
        self.bounded_vocoder = BoundedVocoder(self.hift)
        self.sample_rate = 24000
        self.hop_samples = 480
        self.vocoder_delay_frames = self.hift.f0_predictor.condnet[0].causal_padding + self.hift.conv_pre_look_right + 1
        if self.vocoder_delay_frames != 8:
            raise ValueError(f"Expected an 8-frame causal delay, got {self.vocoder_delay_frames}")
        self.vocoder_delay_samples = self.vocoder_delay_frames * self.hop_samples
        self.source_cache_len = self.vocoder_delay_samples
        self.original_vocoder_checkpoint = root / "hift_original.pt"
        self.original_hift = None
        self.cache = {}
        self.stream_cache = None
        self.hift_cache_dict = {}
        self._stream_prompt = None
        self.prefix_mel_floor_frames = 0
        self.prefix_wave_notch = None
        logger.info("MiniCPM-o 5.5 NPU causal decoder ready on %s from %s", self.device, __file__)

    def _prepare_prompt(self, prompt_wav):
        # The ARM oneDNN resampling convolution can fail with "label is too far".
        # Scope this to prompt preparation, including S3's own resampling.
        with torch.backends.mkldnn.flags(enabled=False):
            return self._encode_prompt(prompt_wav)

    def _encode_prompt(self, prompt_wav):
        audio = s3tokenizer.load_audio(prompt_wav, sr=16000)
        mels, lengths = s3tokenizer.padding([s3tokenizer.log_mel_spectrogram(audio)])
        codes, code_lens = self.audio_tokenizer.quantize(mels.to(self.device), lengths.to(self.device))
        feat = torchaudio.compliance.kaldi.fbank(audio[None], num_mel_bins=80, dither=0, sample_frequency=16000)
        feat = feat - feat.mean(dim=0, keepdim=True)
        emb = self.spk_model.run(None, {self.spk_model.get_inputs()[0].name: feat[None].cpu().numpy()})[0]
        source, rate = torchaudio.load(prompt_wav, backend="soundfile")
        audio = source.mean(dim=0, keepdim=True)
        if rate != self.sample_rate:
            audio = torchaudio.transforms.Resample(rate, self.sample_rate)(audio)
        prompt = mel_spectrogram(audio).transpose(1, 2).to(self.device)
        prompt_lens = torch.tensor([prompt.shape[1]], dtype=torch.int32, device=self.device)
        pad = codes.shape[1] * self.flow.up_rate - prompt.shape[1]
        prompt = torch.nn.functional.pad(prompt, (0, 0, 0, pad), mode="replicate")
        return codes, code_lens, torch.tensor(emb, device=self.device), prompt, prompt_lens

    @torch.inference_mode()
    def set_stream_cache(self, prompt_wav):
        prompt = str(prompt_wav)
        if self.cache is None:
            self.cache = {}
        if prompt not in self.cache:
            self.cache[prompt] = self._prepare_prompt(prompt)
        codes, _, emb, mels, _ = self.cache[prompt]
        with torch.amp.autocast(self.device.type, dtype=torch.float16, enabled=self.float16):
            self.stream_cache = self.flow.setup_cache(
                torch.cat([codes, codes[:, :3]], dim=1), mels, emb, n_timesteps=self.n_timesteps
            )
        self.bounded_vocoder.reset()
        self.hift_cache_dict = self.bounded_vocoder.cache
        self.hift_cache_dict["first_chunk"] = torch.ones(1, dtype=torch.long)
        self.hift_cache_dict["gate_pos"] = torch.zeros(1, dtype=torch.long)
        self._stream_prompt = prompt
        return self.stream_cache, self.hift_cache_dict

    @torch.inference_mode()
    def stream(self, generated_speech_tokens, prompt_wav=None, last_chunk=False, return_waveform=False):
        prompt = self._stream_prompt if prompt_wav is None else str(prompt_wav)
        if self.stream_cache is None or prompt is None or prompt != self._stream_prompt:
            raise ValueError("Call set_stream_cache(prompt_wav) before streaming a new prompt")
        _, _, emb, mels, _ = self.cache[prompt]
        count = len(generated_speech_tokens)
        if not last_chunk and count <= self.flow.pre_lookahead_len:
            raise ValueError("Non-final chunks require fresh tokens plus lookahead")
        if count:
            tokens = torch.tensor([generated_speech_tokens], dtype=torch.int32, device=self.device)
            with torch.amp.autocast(self.device.type, dtype=torch.float16, enabled=self.float16):
                mel, self.stream_cache = self.flow.inference_chunk(
                    token=tokens, spk=emb, cache=self.stream_cache, last_chunk=last_chunk, n_timesteps=self.n_timesteps
                )
            self._trim_estimator_cache(mels.shape[1])
            self._trim_conformer_cache(mels.shape[1])
        else:
            # Flush the vocoder without advancing Flow.
            mel = self.hift_cache_dict["mel"][:, :, :0]
        speech = self._stream_vocode(self._apply_prefix_mel_floor(mel), last_chunk)
        wav = speech.cpu().numpy()
        if return_waveform:
            return wav
        return (np.clip(wav, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
