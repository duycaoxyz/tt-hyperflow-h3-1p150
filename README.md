# tt-hyperflow-h3-1p150

Standalone **1× Tenstorrent Blackhole `p150a` (32 GB)** `ttnn` runtime for **[VideoRebirthAI/hyperflow-h3-flash](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash)** — generating joint **24 fps video + 32 kHz stereo audio** (`t2va`) on a single card without multi-chip meshes or weight densification.

![Native 1344x768 6-step joint video + audio clip rendered on 1x Blackhole p150a](assets/v2_1344x768_5s_strip.jpg)

*Frames 0, 30, 60, 90, and 120 of a native `1344×768` (`124` frames @ 24 fps, `5.17 s`) + 32 kHz stereo audio clip denoised in 6 steps (`bfp8`, Adaptive-K Sparse `HiFi2` FlashAttention-2) on a single Blackhole `p150a` (`28.25 s/step` warm).*

![15-second 1024x576 8-step joint video + audio clip rendered on 1x Blackhole p150a](assets/tokyo_15s_strip.jpg)

*Frames 0, 90, 180, 270, and 359 of a continuous 15.04 s (`362` frames @ 24 fps, `1024×576`) + 32 kHz stereo audio clip denoised in 8 steps (`bfp8`) on a single Blackhole `p150a`.*

---

## Why this repo exists

Existing MiniMax-H3 Tenstorrent ports target multi-card rigs (`2×`–`4×` P150 or Galaxy meshes) or expand HyperFlow H3 Flash's 102 SVD low-rank projections back into ~29B dense weights (`densify_lowrank`), which do not fit on a single 32 GB `p150a`.

`tt-hyperflow-h3-1p150` keeps all **102 SVD low-rank projections factored** (`x @ down.T @ up.T`, zero-padded to multiples of `64` = 2 Blackhole Tensix tiles) and skips dropped blocks `[6, 21, 22]` (47/50 active blocks):

| Profile | Attention weights | FFN weights | Est. 1× `p150a` weight DRAM | Free DRAM (32 GB card) |
|---|---|---|---:|---:|
| `bfp8` (recommended) | `BFP8_B` | `BFP8_B` | **14.53 GiB** | **~17.5 GiB** |
| `bfp8_bfp4` | `BFP8_B` | `BFP4_B` (bookends `BFP8_B`) | **11.09 GiB** | **~20.9 GiB** |

### Key implementation details

- **Adaptive-K Sparse `HiFi2` FlashAttention-2 (`--attn-mode auto|sparse|dense`):** Integrates TrevSpacer's Apache-2.0 JIT Blackhole C++ `ttnn.generic_op` sparse SDPA + on-device RISC-V `O(N log K)` min-heap router (`hyperflow_h3/bh_kernels.py`, patched for `ttnn 0.84.0`). Keeps outer bookend blocks (`0` and `49`) and target audio Q-chunks (`H3_SPARSE_DENSE_AUDIO_Q=1`) 100% dense, and uses hybrid dense-early (`sigma >= 0.80`) to sparse-late routing for `S >= 56,000`.
- **Zero-densification low-rank linears:** Loads `fl2va_bf16` shards directly onto `p150a` DRAM block-by-block with minimal host RAM.
- **Cached RoPE / AdaLN & `concatenate_heads`:** Caches `cos_tt`, `sin_tt`, `adaln_idx_tt`, and sparse route plans across all denoising steps, uses `HiFi2` RMSNorm, and replaces `transpose + reshape` with `ttnn.transformer.concatenate_heads` to avoid `BFP8_B` transpose buffer expansion.
- **On-device AdaLN gather:** Computes tiny `[num_slots * 3, 6, 5376]` modulation tables on host (`~384 KB`/block) and expands per-row modulations on-device with `ttnn.embedding`.
- **Tile-aligned 96/128 interleaved RoPE:** Permutes `Q`/`K` weights and `norm_q`/`norm_k` once at load time so partial 96-dim 3D RoPE executes as a tile-aligned `[128, 128]` skew-symmetric rotation + pass-through.
- **Official HyperFlow two-time conditioning:** `emb_t + 0.25 * (emb_r - emb_t)` with the exact distilled 4, 6, and 8-step sigma grids (`video_shift=12.0`, `audio_shift=3.0`, no CFG).
- **Joint Video + 32 kHz Stereo Audio:** Packs text, channel-major stereo audio (`40 Hz`), and `(1, 2, 2)`-patched video into one sequence, matching `tt-metal`'s `packing.py` op-for-op.

---

## Measured silicon parity & timings (1× Blackhole `p150a`, `ttnn 0.84.0`)

### Single-block parity vs PyTorch FP32 reference (`S=128`, real `fl2va_bf16` weights)

| Block | Type | `bf16` PCC | `bfp8` PCC | `bfp8_bfp4` PCC |
|---|---|---:|---:|---:|
| Block 0 | Dense | `0.999909` | `0.999897` | `0.999428` |
| Block 1 | SVD Low-Rank (64-padded) | `0.999465` | `0.999413` | `0.988077` |

### End-to-end 47-block `13.7B` `bfp8` runs on 1× `p150a`

| Clip | Resolution | Attention | Steps | Packed `S` | Weight load | Warm s/step | Total denoise (warm / cold) |
|---|---|---|---:|---:|---:|---:|---:|
| **5.17 s (`124` frames)** | **Native `1344×768`** | **Adaptive-K Sparse (`auto`)** | **6** | **`37,888`** | **`37.0 s`** | **`28.25 s`** | **`169.5 s` (`2m50s`) / `243.7 s` cold JIT** |
| 3.04 s (`73` frames) | `896×512` | Dense `HiFi2` SDPA | 6 | `10,240` | `38.6 s` | `46.5 s` | `286.5 s` (`4m46s`) |
| 15.04 s (`362` frames) | `1024×576` | Dense `HiFi2` SDPA | 8 | `63,488` | `14.2 s` | `284.2 s` | `2294.0 s` (`38m14s`) |

---

## Quickstart

### 1. Install

Requires a Tenstorrent Blackhole `p150a` with `ttnn` (`0.84.0` tested), PyTorch, `safetensors`, `numpy`, and `ffmpeg`.

```bash
git clone https://github.com/duycaoxyz/tt-hyperflow-h3-1p150.git
cd tt-hyperflow-h3-1p150
pip install -e .
```

Run card-free unit tests:

```bash
pytest tests/test_unit.py -v
```

### 2. Download weights (from upstream Hugging Face repos)

- **Transformer (`fl2va_bf16`, `27.4 GB`):** [VideoRebirthAI/hyperflow-h3-flash](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash) (`fl2va_bf16/`)
- **Companion VAEs & text encoder:** [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) (`minimax_h3_video_vae_fp16.safetensors`, `minimax_h3_audio_vae_fp32.safetensors`, and Qwen3-VL-32B text encoder)

### 3. Run single-block silicon parity & 47-block generation

```bash
# Single-block parity check on p150a
python scripts/parity_and_bench.py \
  --model-dir /path/to/fl2va_bf16 \
  --mode parity

# Full 47-block joint video + stereo audio denoising on 1x p150a (native 1344x768, sparse auto)
python scripts/parity_and_bench.py \
  --model-dir /path/to/fl2va_bf16 \
  --mode bench --profile bfp8 --attn-mode auto --steps 6 \
  --height 768 --width 1344 --frames 124 --seed 42 \
  --prompt-embeds /path/to/prompt_embeds.pt \
  --out-latents ./outputs/latents_av.pt
```

### 4. Prompt encoding & joint Video + 32 kHz Stereo Audio VAE decode

`scripts/comfy_av_helper.py` bridges ComfyUI's native `MiniMaxH3VideoVAE`, `MiniMaxH3AudioVAE`, and `ComfyUI-GGUF-Loader` Qwen3-VL-32B text encoder to encode prompts and mux decoded video + 32 kHz stereo audio into `.mp4` via `ffmpeg`:

```bash
# Encode prompt -> [1, L, 5120]
python scripts/comfy_av_helper.py encode \
  --comfy-root /path/to/ComfyUI \
  --text-encoder /path/to/qwen3vl_32b_minimax_h3.gguf \
  --prompt "A chef slides a steaming ceramic bowl of ramen across a wooden counter; rain taps on the window." \
  --out ./outputs/prompt.pt

# Decode joint video + 32 kHz stereo audio latents -> MP4
python scripts/comfy_av_helper.py decode \
  --comfy-root /path/to/ComfyUI \
  --video-vae /path/to/minimax_h3_video_vae_fp16.safetensors \
  --audio-vae /path/to/minimax_h3_audio_vae_fp32.safetensors \
  --latents ./outputs/latents_av.pt \
  --out ./outputs/clip.mp4 --fps 24
```

### Full 1× `p150a` single-card media stack (zero secondary GPU required)

In addition to the HyperFlow H3 Flash DiT, this repository includes standalone 1× Blackhole `p150a` modules and a unified stage runner (`scripts/p150a_media.py`) covering the full media stack with automatic `llm-card-b` idle-wait, pause, and restore:

| Stage | Model | Module / Script | Verified 1× `p150a` Silicon Result |
|---|---|---|---|
| **Text + Vision Encoder** | `Qwen3-VL-32B` (50L LM + 27L ViT) | `scripts/encode_qwen3vl_p150a.py` | `29.66 GiB` DRAM (`2.97 GiB` free), `(1, 36, 5120)` in **9.90 s** |
| **Video VAE Decoder** | `MiniMaxH3VideoVAE` (36L ViT, `DP=1`) | `hyperflow_h3/tt_video_vae.py` | 73 frames (`896×512`) decoded in **28.29 s** (`16×16` tiles, `2/5` overlap) |
| **Audio VAE Decoder** | `MiniMaxH3AudioVAE` (CPU, 32 kHz) | `scripts/decode_hyperflow_audio.py` | Standalone 32 kHz stereo WAV decode + MP4 mux (zero secondary GPU) |
| **4K/2K Upscaler** | `SeedVR2-3B` (32L NaDiT, `bfp8`) | `hyperflow_h3/tt_seedvr2.py`, `scripts/upscale_seedvr2_p150a.py` | QKV **0.999943 PCC**, MLP **0.999958 PCC**; verified 2K PNG (`36.06 s` DiT) + `.mp4` video mode |
| **Voice TTS (Multi-Engine)** | `Ming-3.0-tts-0.5B`, `Qwen3-TTS 1.7B`, `Pokka 1.0`, `Chotu-TTS v0.3` | `hyperflow_h3/tt_ming_tts.py`, `scripts/tts_local.py` | `Ming-3.0` (`1.000000` Q PCC, `50 ms` 24-blk pass on `p150a`), `Qwen3-TTS` (`37 ms/frame`), `Pokka` (`5.9×` RT), `Chotu` (`26.8×` RT) |
| **Voice STT** | `Whisper Large-v3-Turbo` (`tt-metal` demo) | `scripts/transcribe_whisper_p150a.py` | `load=11.29 s`, `decode=6.98 s` (verified TTS→STT loopback) |
| **Music / SFX** | `Stable Audio 3 Medium` (24L, `bf16`) | `hyperflow_h3/tt_sa3.py`, `scripts/generate_sa3_p150a.py` | QKV **1.000000 PCC**; verified 6 s 44.1 kHz stereo WAV (`18.3 s` DiT, `45.4 s` total) |
| **Image Gen + I2I** | `FLUX 3 Image Klein 5.6B` (33L, `bfp8`) | `hyperflow_h3/tt_flux3_local.py`, `scripts/generate_flux3_p150a.py` | QKV **0.999947 PCC**; verified 1024×576 PNG (`132` linears in `bfp8`, zero HF login) + multi-ref I2I |
| **Post, Captions, QA & Storyboard** | `faster-whisper`, `rembg`, `ffmpeg` | `scripts/studio_post.py`, `scripts/studio_pipeline.py` | Word-level `.srt`/`.ass` (`1.89 s`), sidechain ducking (`-16 LUFS`), cutout, 60 fps interp, automated QA (`pass: true`) |

---

## Credits & Acknowledgements

Full credit goes to the original authors and open-source teams whose models, math, and Blackhole engineering made this single-card port possible:

- **[Video Rebirth](https://github.com/Video-Rebirth/hyperflow-h3-flash)** ([Hugging Face](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash)) — HyperFlow H3 Flash compressed 13.7B/13.9B architecture, 102 SVD low-rank projections, two-time interval conditioning, and distilled 4/6/8-step schedules.
- **[Tenstorrent](https://github.com/tenstorrent/tt-metal)** (`tt-metal` / `tt_dit` / `models/demos/audio`) — MiniMax-H3 packed-sequence layout, 3D RoPE math, interleaved RoPE channel permutation, rectified-flow scheduler conventions, and upstream `Qwen3-TTS` & `Whisper` TTNN audio demos.
- **[TrevSpacer](https://github.com/TrevSpacer/tt-minimax-h3-3p150)** ([Hugging Face](https://huggingface.co/TrevSpacer/minimax-h3_p150x3), [tt-flux3-1p150](https://github.com/TrevSpacer/tt-flux3-1p150)) — Vendored `hyperflow_h3/bh_kernels.py` (from `tt_minimax_h3/h3_bh_kernels.py`, Apache-2.0) providing JIT Blackhole C++ `ttnn.generic_op` Adaptive-K Sparse `HiFi2` FlashAttention-2, on-device RISC-V min-heap routing, `OnCardMiniMaxQwen3VL` on-card Qwen3-VL-32B encoder, and Blackhole P150 L1/DRAM engineering laws.
- **[MiniMax](https://huggingface.co/MiniMaxAI/MiniMax-H3)** & **[Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3)** — Base MiniMax-H3 joint audio-video DiT, Video VAE, and 32 kHz Stereo Audio VAE.
- **ByteDance (`SeedVR2-3B`)**, **Stability AI (`Stable Audio 3 Medium`)**, **Black Forest Labs (`FLUX 3 Image Klein`)**, **Alibaba / Qwen (`Qwen3-VL`, `Qwen3-TTS`)**, and **OpenAI (`Whisper Large-v3-Turbo`)** — Upstream open-weight model architectures supported by the 1× `p150a` modules.

See [NOTICE](NOTICE) and [LICENSE](LICENSE) for license and attribution details.
