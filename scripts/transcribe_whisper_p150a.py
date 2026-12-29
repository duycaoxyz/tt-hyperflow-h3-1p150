#!/usr/bin/env python3
"""Phase 3 (STT): Standalone 1x Blackhole p150a Whisper Large-v3-Turbo transcription.

Uses Tenstorrent's upstream `models.demos.audio.whisper` TTNN engine (Apache-2.0)
loaded directly from CT 104's local `/root/t7/models/stt/whisper-large-v3-turbo`
checkpoint (zero cloud/HF download, zero 7900 XTX).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, AutoProcessor, WhisperForConditionalGeneration

TT_AUDIO = "/mnt/t7-hot/p150a-media-stack/tt-metal-audio"
if TT_AUDIO not in sys.path:
    sys.path.insert(0, TT_AUDIO)

import ttnn
from ttnn.model_preprocessing import preprocess_model_parameters
from models.demos.audio.whisper.tt.ttnn_optimized_functional_whisper import (
    WHISPER_L1_SMALL_SIZE,
    WHISPER_TRACE_REGION_SIZE,
    convert_to_ttnn,
    create_custom_mesh_preprocessor,
    init_kv_cache,
)
from models.demos.audio.whisper.tt.whisper_generator import GenerationParams, WhisperGenerator


def main() -> int:
    ap = argparse.ArgumentParser(description="Transcribe audio on 1x Blackhole p150a (Whisper Large-v3-Turbo)")
    ap.add_argument("audio", help="Input .wav/.flac/.mp3 file")
    ap.add_argument("--model", default="/root/t7/models/stt/whisper-large-v3-turbo")
    ap.add_argument("--language", default="en")
    args = ap.parse_args()

    t0 = time.perf_counter()
    wav, sr = sf.read(args.audio, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
        sr = 16000
    dur_s = len(wav) / sr

    hf_ref_model = WhisperForConditionalGeneration.from_pretrained(args.model).to(torch.bfloat16).eval()
    processor = AutoProcessor.from_pretrained(args.model, language=args.language, task="transcribe")
    feature_extractor = AutoFeatureExtractor.from_pretrained(args.model)
    config = hf_ref_model.config

    mesh_device = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 1),
        l1_small_size=WHISPER_L1_SMALL_SIZE,
        trace_region_size=WHISPER_TRACE_REGION_SIZE,
        num_command_queues=2,
    )
    try:
        input_mesh_mapper = weights_mesh_mapper = output_mesh_composer = None
        linear_weight = hf_ref_model.proj_out.weight
        ttnn_linear_weight = ttnn.from_torch(
            linear_weight,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            dtype=ttnn.bfloat16,
            mesh_mapper=weights_mesh_mapper,
        )
        ttnn_linear_weight = ttnn.to_layout(ttnn.permute(ttnn_linear_weight, (1, 0)), layout=ttnn.TILE_LAYOUT)
        parameters = preprocess_model_parameters(
            initialize_model=lambda: hf_ref_model.model,
            convert_to_ttnn=convert_to_ttnn,
            custom_preprocessor=create_custom_mesh_preprocessor(weights_mesh_mapper),
            device=mesh_device,
        )
        kv_cache, cross_cache = init_kv_cache(
            config, mesh_device, max_seq_len=512, weights_mesh_mapper=weights_mesh_mapper
        )
        generator = WhisperGenerator(
            config=config,
            mesh_device=mesh_device,
            parameters=parameters,
            processor=processor,
            feature_extractor=feature_extractor,
            ttnn_linear_weight=ttnn_linear_weight,
            generation_config=hf_ref_model.generation_config,
            input_mesh_mapper=input_mesh_mapper,
            output_mesh_composer=output_mesh_composer,
            weights_mesh_mapper=weights_mesh_mapper,
            kv_cache_per_batch_size=kv_cache,
            cross_attn_cache_per_batch_size=cross_cache,
            max_batch_size=1,
            enable_encoder_trace=True,
            use_2cq=True,
        )
        t_load = time.perf_counter() - t0
        t1 = time.perf_counter()
        out = generator.generate(
            current_batch=[(sr, wav)],
            generation_params=GenerationParams(),
            stream_generation=False,
        )
        t_gen = time.perf_counter() - t1
        text = out[0] if isinstance(out, (list, tuple)) else str(out)
        print(f"[whisper-p150a] audio={dur_s:.2f}s load={t_load:.2f}s transcribe={t_gen:.2f}s (RTF={t_gen/max(dur_s,1e-3):.3f})")
        print(f"[whisper-p150a] TEXT: {text}")
    finally:
        ttnn.close_mesh_device(mesh_device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
