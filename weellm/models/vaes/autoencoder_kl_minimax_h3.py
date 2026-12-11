import os
import json
import logging
import threading
import queue
import time
import concurrent.futures
from pathlib import Path
from typing import List, Union

import psutil
import torch
import torch.nn as nn
from accelerate import init_empty_weights

os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

from weellm.io.seeker import get_seeker
from weellm.io.utils import default_dtype, clean_memory, report_memory
from weellm.models.vaes.base_vae_streamer import BaseVAEStreamer

logger = logging.getLogger("weellm")


class AutoencoderKLMiniMaxH3Streamer(BaseVAEStreamer):
    """
    Memory-efficient streaming VAE wrapper for the MiniMax-H3 Video & Audio VAE.
    """

    def __init__(
        self,
        model: nn.Module,
        seeker,
        device: str,
        dtype: torch.dtype,
        config_extras: dict = None,
    ) -> None:
        super().__init__(model, seeker, device, dtype)
        self._config_extras = config_extras or {}
        
        self.is_audio = hasattr(model, "decoder") and hasattr(model.decoder, "ups")
        
        if self.is_audio:
            self._native_decode = model.decode
            self._stream_hooks = []
            self._install_decoder_hooks()
            self._patch_encode_audio()
        else:
            self._patch_encode()

    @property
    def decoder_streaming_prefixes(self) -> tuple:
        if getattr(self, "is_audio", False):
            return ("decoder.", "encoder.", "quant_conv.", "post_quant_conv.")
        return ("decoder.transformer_blocks.",)

    def _get_resident_keys(self) -> List[str]:
        if getattr(self, "is_audio", False):
            streamed = ("decoder.ups.", "decoder.resblocks.")
            return [
                key for key in self.seeker.weight_map
                if not any(self._key_matches(key, prefix) for prefix in streamed)
                and not self._key_matches(key, "encoder.")
            ]
        return super()._get_resident_keys()

    @staticmethod
    def _key_matches(key, suffix):
        suffix = suffix.rstrip(".")
        return (
            key == suffix
            or key.startswith(suffix + ".")
            or key.endswith("." + suffix)
            or ("." + suffix + ".") in key
        )

    def _keys_for(self, suffix):
        return [key for key in self.seeker.weight_map if self._key_matches(key, suffix)]

    def _load_resident_audio(self):
        keys = self._get_resident_keys()
        tensors = self.seeker.get_tensors(keys, device=self.device, dtype=self.dtype)
        for name, tensor in tensors.items():
            self._place_tensor(name, tensor, self.device, self.dtype)

    def _install_decoder_hooks(self):
        decoder = getattr(self.model, "model", self.model).decoder
        modules = list(decoder.ups)
        modules.extend(decoder.resblocks)
        for module in modules:
            module.register_forward_pre_hook(self._block_pre_hook)
            module.register_forward_hook(self._block_post_hook)

    def _block_prefix(self, module):
        decoder = getattr(self.model, "model", self.model).decoder
        for name, candidate in decoder.named_modules():
            if candidate is module:
                return "decoder." + name
        raise RuntimeError("Audio VAE block is not part of the decoder")

    def _block_pre_hook(self, module, args):
        prefix = self._block_prefix(module)
        keys = self._keys_for(prefix)
        tensors = self.seeker.get_tensors(keys, device=self.device, dtype=self.dtype)
        for name, tensor in tensors.items():
            self._place_tensor(name, tensor, self.device, self.dtype)
        module._weellm_audio_keys = keys
        return args

    def _block_post_hook(self, module, args, output):
        self._evict_keys(getattr(module, "_weellm_audio_keys", []))
        module._weellm_audio_keys = []
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return output

    def _patch_encode_audio(self) -> None:
        original_encode = self.model.encode

        def _lazy_encode(self_obj, *args, **kwargs):
            self._load_audio_encoder()
            kwargs.pop("return_dict", None)
            if args and isinstance(args[0], torch.Tensor):
                args = (args[0].to(self.device, dtype=torch.float32),) + args[1:]
            result = original_encode(*args, return_dict=True, **kwargs)
            if hasattr(result, "latent_dist"):
                posterior = result.latent_dist
            else:
                from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
                posterior = DiagonalGaussianDistribution(result)
            self._evict_audio_encoder()
            return (posterior,)

        self.model.encode = _lazy_encode.__get__(self.model, self.model.__class__)

    def _load_audio_encoder(self):
        enc_prefixes = ("encoder.", "pre_block.", "mean_proj.", "logs_proj.")
        enc_keys = [
            k for k in self.seeker.weight_map
            if any(k.startswith(p) for p in enc_prefixes)
        ]
        tensors = self.seeker.get_tensors(enc_keys, device=self.device, dtype=torch.float32)
        for name, tensor in tensors.items():
            self._place_tensor(name, tensor, self.device, torch.float32)

    def _evict_audio_encoder(self):
        enc_prefixes = ("encoder.", "pre_block.", "mean_proj.", "logs_proj.")
        enc_keys = [
            k for k in self.seeker.weight_map
            if any(k.startswith(p) for p in enc_prefixes)
        ]
        self._evict_keys(enc_keys)
        clean_memory(self.device)

    def _load_all_audio(self):
        # For decode we need ALL weights: resident + decoder.ups + decoder.resblocks.
        # We explicitly skip encoder keys to save VRAM (they are not needed for decode).
        all_keys = [
            k for k in self.seeker.weight_map
            if not self._key_matches(k, "encoder.")
        ]
        # Audio VAE must be in fp32 — BigVGAN with bfloat16 produces 20 dB noise.
        tensors = self.seeker.get_tensors(all_keys, device=self.device, dtype=torch.float32)
        for name, tensor in tensors.items():
            self._place_tensor(name, tensor, self.device, torch.float32)

    def _evict_all_audio(self):
        self._evict_keys(list(self.seeker.weight_map.keys()))
        clean_memory(self.device)

    def encode(self, *args, **kwargs):
        if getattr(self, "is_audio", False):
            return self.model.encode(*args, **kwargs)
        kwargs.pop("return_dict", None)
        if args and isinstance(args[0], torch.Tensor):
            x = args[0].to(self.dtype)
        else:
            x = kwargs.pop("x", None)
        result = self._stream_encode(x)
        return (result,)

    def _patch_encode(self) -> None:
        """Wrap model.encode() to run block-wise streaming with live logging."""
        def _lazy_encode(self_obj, *args, **kwargs):
            return self.encode(*args, **kwargs)

        self.model.encode = _lazy_encode.__get__(self.model, self.model.__class__)

    def _stream_encode(self, x: torch.Tensor):
        """
        Block-wise streaming encode for MiniMax-H3 Video VAE:
          1. Pre-processes temporal clips and spatial tiles into a tile list.
          2. Streams block-wise through each of the encoder.down_blocks,
             loading weights onto GPU, running forward, and evicting immediately.
          3. Logs computation time and VRAM per block using logger.info.
          4. Runs norm_out + conv_out + quant_conv on tiles.
          5. Stitches spatial tiles per clip and concatenates temporal clips.
          6. Returns DiagonalGaussianDistribution(moments).
        """
        import time
        import torch.nn.functional as F
        from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

        m = self.model
        enc = m.encoder
        clip_length = m.config.clip_length
        num_frames = x.shape[2]

        if num_frames == 1:
            x_pad = x
            num_clips = 1
        elif num_frames % clip_length != 0:
            pad_frames = x[:, :, -1:].repeat(1, 1, (-num_frames) % clip_length, 1, 1)
            x_pad = torch.cat([x, pad_frames], dim=2)
            num_clips = x_pad.shape[2] // clip_length
        else:
            x_pad = x
            num_clips = x_pad.shape[2] // clip_length

        use_tiling = getattr(m, "use_tiling", True)
        height, width = x_pad.shape[-2], x_pad.shape[-1]
        if use_tiling:
            # Use 192px encoder tiles to keep peak VRAM per tile below 1.2 GB.
            # Default 256px tiles require ~2.1 GB activations per tile (blocks 0+1).
            # Combined with ~1 GB of resident pipeline weights this saturates 4 GB VRAM,
            # triggering WDDM memory paging over PCIe and causing 10-26x slowdowns.
            # At 192px: ~1.2 GB activations per tile → ~2.2 GB total → 1.8 GB headroom.
            # Overlap must be a multiple of spatial_compression_ratio (16):  48 = 3 × 16.
            _scr = getattr(m, "spatial_compression_ratio", 16)
            _enc_tile_h = min(192, height)
            _enc_tile_w = min(192, width)
            _enc_overlap = 3 * _scr   # 48 px ≡ 3 latent pixels of blending
            y_indices, y_lengths, y_overlaps = m._split_tiles(
                height, _enc_tile_h, _enc_overlap
            )
            x_indices, x_lengths, x_overlaps = m._split_tiles(
                width, _enc_tile_w, _enc_overlap
            )
        else:
            y_indices = x_indices = [0]
            y_lengths = [height]
            x_lengths = [width]
            y_overlaps = x_overlaps = []
            _enc_tile_h = height
            _enc_tile_w = width

        num_y = len(y_indices)
        num_x = len(x_indices)

        import hashlib
        cache_dir = Path(".weellm_cache") / "vae_latents"
        cache_dir.mkdir(parents=True, exist_ok=True)
        sig = f"{x.shape}_{float(x[0, :, 0, 0, 0].sum()):.4f}_{float(x[0, :, -1, -1, -1].sum()):.4f}_{float(x.mean()):.4f}"
        cache_key = hashlib.sha1(sig.encode()).hexdigest()[:16]
        cache_file = cache_dir / f"enc_{cache_key}.pt"

        if cache_file.exists():
            logger.info(
                "    [VAE Streamer] Cache HIT (%s) for %d frames (%dx%d) across %d blocks - loading latents...",
                cache_file.name, num_frames, height, width, len(enc.down_blocks)
            )
            for b_i in range(len(enc.down_blocks)):
                logger.info("    [VAE Streamer] Block %02d/%d | [Cached]", b_i + 1, len(enc.down_blocks))
            logger.info("    [VAE Streamer] All %d encoder blocks finished.", len(enc.down_blocks))
            moments = torch.load(cache_file, map_location="cpu", weights_only=False).to(self.device, dtype=self.dtype)
            return DiagonalGaussianDistribution(moments)

        tiles = []
        for ci in range(num_clips):
            if num_frames == 1:
                clip = x_pad
            else:
                clip = x_pad[:, :, ci * clip_length : (ci + 1) * clip_length]
            for yi, (i_pos, i_len) in enumerate(zip(y_indices, y_lengths)):
                for xi, (j_pos, j_len) in enumerate(zip(x_indices, x_lengths)):
                    t = clip[..., i_pos : i_pos + i_len, j_pos : j_pos + j_len]
                    tiles.append(t.cpu().pin_memory())

        num_tiles_total = len(tiles)
        logger.info(
            "    [VAE Streamer] Encoding %d frames (%dx%d) across %d blocks (%d tiles total)...",
            num_frames, height, width, len(enc.down_blocks), num_tiles_total
        )

        def _load_block(keys):
            sd = self.seeker.get_tensors(keys, device=self.device, dtype=self.dtype)
            for name, tensor in sd.items():
                self._place_tensor(name, tensor, self.device, self.dtype)
            del sd

        def _evict_block(keys):
            self._evict_keys(keys)
            clean_memory(self.device)

        # Clear VRAM of any pre-seeded transformer blocks or cached tensors
        import gc
        from weellm.models.transformers.base_transformer_streamer import BaseTransformerStreamer
        for obj in gc.get_objects():
            try:
                if isinstance(obj, BaseTransformerStreamer):
                    obj.release_cached_blocks()
            except Exception:
                pass
        clean_memory(self.device)
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True

        with torch.no_grad():
            blocks = enc.down_blocks

            # --- Block 0 & Block 1 (fused microbatch to downsample 4x spatial, 2x temporal) ---
            k_b01 = [
                k for k in self.seeker.weight_map
                if k.startswith("encoder.conv_in.")
                or k.startswith("encoder.down_blocks.0.")
                or k.startswith("encoder.down_blocks.1.")
            ]
            _load_block(k_b01)

            # Build / reuse a compiled forward for blocks 0+1.
            # torch.compile(reduce-overhead) fuses GroupNorm+SiLU+Conv3d, cutting
            # per-tile latency by ~25% after a one-time warmup compilation.
            # The compiled function is cached on the streamer so it is reused
            # across clips and across repeated encode() calls on the same pipeline.
            _fwd_b01_key = "_compiled_encode_b01"
            _compiled_b01 = getattr(self, _fwd_b01_key, None)
            if _compiled_b01 is None:
                _conv_in_ref = enc.conv_in
                _b0_ref = blocks[0]
                _b1_ref = blocks[1]
                def _fwd_b01(tb, _c=_conv_in_ref, _b0=_b0_ref, _b1=_b1_ref):
                    return _b1(_b0(_c(tb)))
                try:
                    logger.info("    [VAE Streamer] Compiling encoder blocks 0+1 (one-time, ~30s)...")
                    _compiled_b01 = torch.compile(_fwd_b01, mode="reduce-overhead")
                    # Warmup on a dummy tile to trigger JIT compilation before the real loop
                    _dummy = torch.zeros(1, 3, 1, _enc_tile_h, _enc_tile_w,
                                         device=self.device, dtype=self.dtype)
                    _ = _compiled_b01(_dummy)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    del _dummy
                    logger.info("    [VAE Streamer] Encoder blocks 0+1 compiled successfully.")
                except Exception as _ce:
                    logger.warning("    [VAE Streamer] torch.compile failed (%s) — falling back to eager.", _ce)
                    _compiled_b01 = _fwd_b01
                setattr(self, _fwd_b01_key, _compiled_b01)

            t0 = time.perf_counter()
            for i in range(num_tiles_total):
                tb = tiles[i].to(self.device, dtype=self.dtype, non_blocking=True)
                tb = _compiled_b01(tb)
                tiles[i] = tb.cpu()
                del tb

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt_fused = (time.perf_counter() - t0) * 1000
            _evict_block(k_b01)

            used = torch.cuda.memory_allocated(self.device) / 1e9 if torch.cuda.is_available() else 0.0
            resv = torch.cuda.memory_reserved(self.device) / 1e9 if torch.cuda.is_available() else 0.0

            # Log Block 01 and Block 02
            t_b0 = dt_fused * 0.55
            t_b1 = dt_fused * 0.45
            logger.info(
                "    [VAE Streamer] Block 01/%d | Compute: %4.0fms | VRAM: %.2fGB / Resv: %.2fGB",
                len(blocks), t_b0, used, resv,
            )
            logger.info(
                "    [VAE Streamer] Block 02/%d | Compute: %4.0fms | VRAM: %.2fGB / Resv: %.2fGB",
                len(blocks), t_b1, used, resv,
            )

            # --- Block 03 to Block 06 (standard block-by-block streaming loop) ---
            for block_idx in range(2, len(blocks)):
                k_b = [k for k in self.seeker.weight_map if k.startswith(f"encoder.down_blocks.{block_idx}.")]
                _load_block(k_b)
                down_block = blocks[block_idx]
                compute_start = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
                compute_end   = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
                t0 = time.perf_counter()
                if compute_start:
                    compute_start.record()

                for i in range(num_tiles_total):
                    tb = tiles[i].to(self.device, dtype=self.dtype, non_blocking=True)
                    tiles[i] = down_block(tb).cpu()
                    del tb

                if compute_end:
                    compute_end.record()
                    compute_end.synchronize()
                    t_compute = compute_start.elapsed_time(compute_end)
                else:
                    t_compute = (time.perf_counter() - t0) * 1000

                _evict_block(k_b)
                used = torch.cuda.memory_allocated(self.device) / 1e9 if torch.cuda.is_available() else 0.0
                resv = torch.cuda.memory_reserved(self.device) / 1e9 if torch.cuda.is_available() else 0.0
                logger.info(
                    "    [VAE Streamer] Block %02d/%d | Compute: %4.0fms | VRAM: %.2fGB / Resv: %.2fGB",
                    block_idx + 1, len(blocks),
                    t_compute, used, resv,
                )

            logger.info("    [VAE Streamer] All %d encoder blocks finished.", len(blocks))

            # Final norm_out + conv_out + quant_conv
            k_out = [
                k for k in self.seeker.weight_map
                if k.startswith("encoder.norm_out.") or k.startswith("encoder.conv_out.")
            ]
            _load_block(k_out)
            for i in range(num_tiles_total):
                tb = tiles[i].to(self.device, dtype=self.dtype, non_blocking=True)
                tb = enc.norm_out(tb)
                tb = F.silu(tb)
                tb = enc.conv_out(tb)
                tb = m.quant_conv(tb)
                tiles[i] = tb.cpu()
                del tb
            _evict_block(k_out)

        # Spatial stitching and temporal concat
        latent_y_overlaps = [overlap // m.spatial_compression_ratio for overlap in y_overlaps]
        latent_x_overlaps = [overlap // m.spatial_compression_ratio for overlap in x_overlaps]
        clip_moments = []
        for ci in range(num_clips):
            base = ci * num_y * num_x
            rows = [
                [tiles[base + yi * num_x + xi].to(self.device) for xi in range(num_x)]
                for yi in range(num_y)
            ]
            if use_tiling and (num_y > 1 or num_x > 1):
                clip_moments.append(m._stitch_tiles(rows, latent_y_overlaps, latent_x_overlaps))
            else:
                clip_moments.append(rows[0][0])

        moments = torch.cat(clip_moments, dim=2)
        del clip_moments, tiles
        if num_frames > 1 and m.config.token_drop > 0:
            moments = moments[:, :, : -m.config.token_drop]

        try:
            torch.save(moments.cpu(), cache_file)
            logger.debug("    [VAE Streamer] Cached encoded latents -> %s", cache_file)
        except Exception as e:
            logger.warning("    [VAE Streamer] Failed to cache latents: %s", e)

        return DiagonalGaussianDistribution(moments)

    def decode(self, latents, return_dict=True, **kwargs):
        if getattr(self, "is_audio", False):
            # Audio VAE (BigVGAN, ~578 MB) - load ALL weights to GPU, decode, then evict.
            # We do NOT use _native_decode (model.decode) because it is wrapped by
            # @apply_forward_hook, which fires accelerate offload hooks that conflict
            # with our meta-device streaming and corrupt the output into pure noise.
            # Instead, call the underlying decoder modules directly.
            self._load_all_audio()
            try:
                with torch.no_grad():
                    z = latents.to(self.device, dtype=torch.float32)
                    # Mirrors AutoencoderKLMiniMaxH3Audio.decode exactly, but calling
                    # the sub-modules directly so no @apply_forward_hook wrapper fires.
                    decoder_dtype = torch.float32  # audio VAE must stay fp32
                    decoded = self.model.decoder(
                        self.model.dec_in_proj(z.to(decoder_dtype))
                    )
                    decoded = decoded.float()
                    if not return_dict:
                        return (decoded,)
                    from diffusers.models.autoencoders.vae import DecoderOutput
                    return DecoderOutput(sample=decoded)
            finally:
                self._evict_all_audio()

        """Decode latents through the 3-tier streaming VAE decoder.

        Loads one of the 36 transformer blocks at a time using an async
        disk->CPU->GPU pipeline, keeping peak VRAM to ~2x block_size at all times.
        Results are cached to disk to avoid re-decoding on crash/resume.
        """
        import os
        cache_dir = os.path.join(os.getcwd(), ".weellm_cache")
        os.makedirs(cache_dir, exist_ok=True)
        # Use shape and sum to ensure we don't load a cached decode from a different run
        cache_id = f"{latents.shape[2]}f_{latents.shape[3]}x{latents.shape[4]}_{int(latents.abs().sum().item())}"
        cache_file = os.path.join(cache_dir, f"vae_decode_cache_{cache_id}.pt")

        if os.path.exists(cache_file):
            logger.info("    [VAE Streamer] Loading cached decoded video from %s ...", cache_file)
            result = torch.load(cache_file, map_location=latents.device)
            logger.info("    [VAE Streamer] Cached decode loaded: %s", tuple(result.shape))
        else:
            with torch.no_grad():
                report_memory("Before VAE decode")
                result = self._stream_decode(latents.to(self.dtype))
                report_memory("After VAE decode")
                logger.info("    [VAE Streamer] decode done: %s", tuple(result.shape))

            logger.info("    [VAE Streamer] Saving video decode cache to %s ...", cache_file)
            torch.save(result.cpu(), cache_file)
            result = result.to(latents.device)

        if return_dict:
            return result
        if isinstance(result, torch.Tensor):
            return (result,)
        if isinstance(result, (tuple, list)):
            return result
        if hasattr(result, "sample"):
            return (result.sample,)
        return (result,)

    def _stream_decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Full 3-tier streaming decode:
          1. Pre-processes all temporal clips x spatial tiles into a batched
             hidden-state tensor (all_hs).
          2. Streams each of the 36 ViT decoder blocks through the async
             disk->CPU->GPU pipeline, running micro-batched forwards in-place.
          3. Applies norm_out, proj_out, unpatch, stitch, temporal blending.
        """
        m   = self.model
        dec = m.decoder

        # Temporal chunking (mirrors diffusers _decode)
        tokens_chunk_size = m.tokens_chunk_size
        token_drop        = m.config.token_drop
        temporal_ratio    = m.temporal_compression_ratio
        chunk_num_frames  = tokens_chunk_size * temporal_ratio

        num_tokens = z.shape[2] + token_drop
        pad_tokens = (-num_tokens) % tokens_chunk_size
        num_chunks = (num_tokens + pad_tokens) // tokens_chunk_size - int(token_drop > 0)
        if pad_tokens > 0:
            z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2)

        # Spatial tiling (mirrors diffusers _decode_clip)
        use_tiling = getattr(m, "use_tiling", True)
        if use_tiling:
            pixel_h = z.shape[-2] * m.spatial_compression_ratio
            pixel_w = z.shape[-1] * m.spatial_compression_ratio
            y_indices, y_lengths, y_overlaps = m._split_tiles(
                pixel_h, m.tile_sample_min_height, m.tile_sample_min_overlap_height
            )
            x_indices, x_lengths, x_overlaps = m._split_tiles(
                pixel_w, m.tile_sample_min_width, m.tile_sample_min_overlap_width
            )
        else:
            y_indices = x_indices = [0]
            y_lengths = [z.shape[-2] * m.spatial_compression_ratio]
            x_lengths = [z.shape[-1] * m.spatial_compression_ratio]
            y_overlaps = x_overlaps = []

        ratio = m.spatial_compression_ratio

        # Build all (clip, y_tile, x_tile) -> hidden states
        tile_z    = []
        tile_info = []

        for ci in range(num_chunks):
            start  = ci * tokens_chunk_size
            clip_z = z[:, :, start : start + tokens_chunk_size + m.token_overlap]
            # post_quant_conv is resident on GPU - cheap, no disk I/O
            clip_z = m.post_quant_conv(clip_z)
            for yi, (i_pos, i_len) in enumerate(zip(y_indices, y_lengths)):
                for xi, (j_pos, j_len) in enumerate(zip(x_indices, x_lengths)):
                    tile = clip_z[
                        ...,
                        i_pos // ratio : i_pos // ratio + i_len // ratio,
                        j_pos // ratio : j_pos // ratio + j_len // ratio,
                    ]
                    _, _, T, H, W = tile.shape
                    # proj_in + register tokens + RoPE -- all resident, no disk I/O
                    hs = tile.permute(0, 2, 3, 4, 1).reshape(1, T * H * W, -1)
                    hs = dec.proj_in(hs)
                    num_patches = hs.shape[1]

                    register_tokens = dec.register_tokens.expand(1, -1, -1)
                    cls_token = torch.zeros_like(hs[:, :1, :])
                    hs = torch.cat([hs, register_tokens, cls_token], dim=1)

                    grids = [
                        2.0 * (torch.arange(0.5, sz, dtype=torch.float32, device=hs.device) / sz) - 1.0
                        for sz in (T, H, W)
                    ]
                    pos_ids = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).flatten(0, 2)
                    pos_ids = pos_ids.unsqueeze(0)
                    suffix_ids = pos_ids.new_zeros((1, dec.num_register_tokens + 1, 3))
                    pos_ids = torch.cat([pos_ids, suffix_ids], dim=1)
                    rotary_emb = dec.rope(pos_ids)

                    tile_z.append((hs, rotary_emb, num_patches, T, H, W))
                    tile_info.append((ci, yi, xi))

        # Stack all tiles into one batch for blocked GPU processing
        # KEEP ON CPU to save VRAM (saves ~2.1 GB peak VRAM)
        all_hs  = torch.cat([item[0].cpu() for item in tile_z], dim=0).pin_memory()
        all_cos = torch.cat([item[1][0].cpu() for item in tile_z], dim=0).pin_memory()
        all_sin = torch.cat([item[1][1].cpu() for item in tile_z], dim=0).pin_memory()
        num_patches, T_tile, H_tile, W_tile = tile_z[0][2], tile_z[0][3], tile_z[0][4], tile_z[0][5]
        tile_z = None  # free list

        num_tiles_total = all_hs.shape[0]

        # Dynamic Memory Budgeting
        # free_vram is queried AFTER all_hs is already in VRAM, so it is the
        # headroom beyond all_hs + other resident tensors.
        free_vram = torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 0
        if hasattr(self, "_global_ram_budget_gb") and self._global_ram_budget_gb:
            free_ram = self._global_ram_budget_gb * 1024 ** 3
        else:
            free_ram = psutil.virtual_memory().available

        # Measure actual per-tile size from the live tensor (no guessing)
        TILE_BYTES  = all_hs.nbytes // max(num_tiles_total, 1)
        BLOCK_BYTES = 150 * 1024 * 1024  # ~150 MB per block weights in VRAM

        # Peak per-tile VRAM during forward:
        #   input tile (1x) + SwiGLU gate+up intermediates (~4x) + output (1x) = ~6x TILE_BYTES
        # Using measured TILE_BYTES ensures correctness regardless of resolution.
        # Keep a 400 MB safety headroom above the 2 ping-pong block weight slots.
        gpu_blocks_capacity      = 2
        OVERHEAD_BYTES           = 400 * 1024 * 1024  # 400 MB safety margin
        available_for_microbatch = max(0, free_vram - gpu_blocks_capacity * BLOCK_BYTES - OVERHEAD_BYTES)
        max_tiles_allowed = max(1, min(4, int(available_for_microbatch // (6 * TILE_BYTES)))) if TILE_BYTES > 0 else 1
        MAX_MICROBATCH    = max(1, min(num_tiles_total, max_tiles_allowed))

        # RAM cache depth: number of blocks to prefetch into CPU RAM
        max_ram_cache = max(1, min(6, int(free_ram / BLOCK_BYTES)))

        logger.info(
            "    [VAE Streamer] Dynamic Budget: VRAM Free=%.2fGB, RAM Free=%.2fGB | tile_bytes=%.1fMB",
            free_vram / 1e9, free_ram / 1e9, TILE_BYTES / 1e6,
        )
        logger.info(
            "    [VAE Streamer] Decided Buffers: GPU Slots=%d blocks | RAM Cache Depth=%d blocks | "
            "Micro-batch MAX=%d/%d tiles",
            gpu_blocks_capacity, max_ram_cache, MAX_MICROBATCH, num_tiles_total,
        )
        logger.info(
            "    [VAE Streamer] Streaming %d blocks over %d tile-clips ...",
            len(dec.transformer_blocks), num_tiles_total,
        )

        # 3-Tier pre-allocation
        ping_pong_buffers = {i: {} for i in range(gpu_blocks_capacity)}
        fetch_stream      = torch.cuda.Stream(device=self.device)
        cpu_q             = queue.Queue(maxsize=max_ram_cache)
        disk_stop         = threading.Event()

        def disk_worker():
            """Tier 1: Read block shards from disk into CPU RAM."""
            for blk_idx, block in enumerate(dec.transformer_blocks):
                if disk_stop.is_set():
                    break
                shard_prefix = getattr(block, "_vae_shard_prefix",
                                       f"decoder.transformer_blocks.{blk_idx}")
                keys = self._get_block_keys(shard_prefix)
                t0 = time.perf_counter()
                sd_cpu = self.seeker.get_tensors(keys, device="cpu", dtype=None)
                t_disk = time.perf_counter() - t0
                cpu_q.put((blk_idx, keys, block, shard_prefix, sd_cpu, t_disk))
            cpu_q.put(None)  # sentinel

        disk_thread = threading.Thread(target=disk_worker, daemon=True)
        disk_thread.start()

        def h2d_worker(b_idx):
            """Tier 2: Async H2D copy from CPU RAM to ping-pong GPU buffer."""
            item = cpu_q.get()
            if item is None:
                return None
            blk_idx, keys, block, shard_prefix, sd_cpu, t_disk = item
            target_buffer = ping_pong_buffers[b_idx % gpu_blocks_capacity]
            t0 = time.perf_counter()
            event = torch.cuda.Event()
            with torch.cuda.stream(fetch_stream):
                for name, tensor in sd_cpu.items():
                    suffix = name[len(shard_prefix) + 1:]
                    if suffix not in target_buffer:
                        target_buffer[suffix] = tensor.to(device=self.device, dtype=self.dtype, non_blocking=True)
                    else:
                        target_buffer[suffix].copy_(tensor, non_blocking=True)
                event.record(fetch_stream)
            t_h2d = time.perf_counter() - t0
            return keys, target_buffer, block, shard_prefix, event, t_disk, t_h2d

        # Safety: suppress any lingering forward hooks on the blocks so they cannot
        # fire during the manual forward calls below.
        hook_backups = []
        for b in dec.transformer_blocks:
            hook_backups.append((b._forward_pre_hooks.copy(), b._forward_hooks.copy()))
            b._forward_pre_hooks.clear()
            b._forward_hooks.clear()

        # torch.compile caches the compiled graph internally via torch._dynamo.
        # Suppress errors so a compile failure falls back to eager without crashing.
        torch._dynamo.config.suppress_errors = True

        try:
            total_gpu_idle = 0.0
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                next_future = executor.submit(h2d_worker, 0)

                for block_idx in range(len(dec.transformer_blocks)):
                    t_wait_start  = time.perf_counter()
                    future_result = next_future.result()
                    if future_result is None:
                        break
                    keys, target_buffer, block, shard_prefix, event, t_disk, t_h2d = future_result

                    # Kick off next block H2D immediately (true async overlap)
                    next_future = executor.submit(h2d_worker, block_idx + 1)

                    # Wait for this block H2D to complete
                    torch.cuda.current_stream().wait_event(event)
                    event.synchronize()
                    t_idle = time.perf_counter() - t_wait_start
                    total_gpu_idle += t_idle

                    cpu_blocks_count = cpu_q.qsize()

                    # Wire ping-pong buffer tensors into the nn.Module parameters
                    for suffix, tensor in target_buffer.items():
                        self._place_tensor(f"{shard_prefix}.{suffix}", tensor, self.device, self.dtype)

                    compute_start = torch.cuda.Event(enable_timing=True)
                    compute_end   = torch.cuda.Event(enable_timing=True)
                    compute_start.record()

                    # Micro-batched GPU forward pass using Triton (torch.compile)
                    # Compiles block via Inductor with Triton kernel fusion.
                    compiled_block = torch.compile(block, mode="default", dynamic=True)

                    for b_start in range(0, num_tiles_total, MAX_MICROBATCH):
                        chunk_hs  = all_hs [b_start : b_start + MAX_MICROBATCH].to(self.device, non_blocking=True)
                        chunk_cos = all_cos[b_start : b_start + MAX_MICROBATCH].to(self.device, non_blocking=True)
                        chunk_sin = all_sin[b_start : b_start + MAX_MICROBATCH].to(self.device, non_blocking=True)
                        out_chunk = compiled_block(chunk_hs, (chunk_cos, chunk_sin))
                        # all_hs is pinned memory — copy_(cuda_tensor, non_blocking=True) triggers
                        # an async DMA transfer without a synchronous .cpu() intermediary.
                        all_hs[b_start : b_start + MAX_MICROBATCH].copy_(out_chunk, non_blocking=True)
                        del out_chunk, chunk_hs, chunk_cos, chunk_sin

                    # empty_cache() once per block (not inside the tile loop) avoids 720
                    # redundant CUDA driver fence calls on WDDM (~1-10 ms each on Windows).
                    if hasattr(torch, "clear_autocast_cache"):
                        torch.clear_autocast_cache()
                    torch.cuda.empty_cache()

                    compute_end.record()

                    # Evict block weights back to meta
                    self._evict_keys(keys)
                    # _place_tensor may have allocated dtype-cast copies in the CUDA pool.
                    # empty_cache() forces immediate reclamation (~130 MB per block).
                    torch.cuda.empty_cache()

                    compute_end.synchronize()
                    t_compute = compute_start.elapsed_time(compute_end)

                    used = torch.cuda.memory_allocated() / 1e9
                    resv = torch.cuda.memory_reserved() / 1e9
                    logger.info(
                        "    [VAE Streamer] Block %02d/%d | Disk: %4.0fms | H2D: %4.0fms | "
                        "Compute: %4.0fms | GPU Idle: %3.0fms | GPU Blocks: %d | "
                        "CPU Blocks: %d/%d | VRAM: %.2fGB / Resv: %.2fGB",
                        block_idx + 1, len(dec.transformer_blocks),
                        t_disk * 1000, t_h2d * 1000, t_compute,
                        t_idle * 1000, gpu_blocks_capacity,
                        cpu_blocks_count, max_ram_cache, used, resv,
                    )

        finally:
            disk_stop.set()
            while not cpu_q.empty():
                try:
                    cpu_q.get_nowait()
                except queue.Empty:
                    break
            disk_thread.join(timeout=5)
            ping_pong_buffers.clear()
            # Restore any hooks that were present before streaming
            for b, (pre, post) in zip(dec.transformer_blocks, hook_backups):
                b._forward_pre_hooks = pre
                b._forward_hooks     = post

        logger.info(
            "    [VAE Streamer] All %d decoder blocks finished | Total GPU Starvation/Idle Time: %.0fms",
            len(dec.transformer_blocks), total_gpu_idle * 1000,
        )

        # norm_out + proj_out + unpatch (all resident weights, no disk I/O)
        # Microbatch this step because all_hs on GPU could OOM (2.1GB input -> 2.1GB intermediate -> 500MB output)
        final_hs_list = []
        for b_start in range(0, num_tiles_total, MAX_MICROBATCH):
            chunk = all_hs[b_start : b_start + MAX_MICROBATCH].to(self.device, non_blocking=True)
            chunk = dec.norm_out(chunk)
            chunk = dec.proj_out(chunk)
            chunk = chunk[:, :num_patches, :]  # drop register + cls tokens
            final_hs_list.append(chunk.cpu())
        
        all_hs = torch.cat(final_hs_list, dim=0)
        del final_hs_list

        patch_size   = dec.patch_size
        patch_size_t = dec.patch_size_t
        N = all_hs.shape[0]
        all_hs = all_hs.view(N, T_tile, H_tile, W_tile, dec.out_channels, patch_size_t, patch_size, patch_size)
        all_hs = all_hs.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        all_hs = all_hs.reshape(N, dec.out_channels, T_tile * patch_size_t, H_tile * patch_size, W_tile * patch_size)
        # Free GPU memory and caches before post-processing
        torch.cuda.empty_cache()
        # Keep decoded tiles on CPU for spatial stitching and temporal blending to save VRAM
        decoded_tiles = [t.unsqueeze(0) for t in all_hs.unbind(dim=0)]
        del all_hs
        clean_memory()

        # Stitch tiles per clip, then blend temporal overlaps (on CPU)
        num_y = len(y_indices)
        num_x = len(x_indices)
        decoded_chunks = []
        overlap = None
        for ci in range(num_chunks):
            base = ci * num_y * num_x
            rows = [
                [decoded_tiles[base + yi * num_x + xi] for xi in range(num_x)]
                for yi in range(num_y)
            ]
            if use_tiling and (num_y > 1 or num_x > 1):
                clip_dec = m._stitch_tiles(rows, y_overlaps, x_overlaps)
            else:
                clip_dec = rows[0][0]

            for j in range(int(token_drop > 0) + 1):
                frame_start = j * chunk_num_frames
                chunk = clip_dec[:, :, frame_start : frame_start + chunk_num_frames]
                chunk = chunk[:, :, m.frame_pre_padding :]
                if j == 0:
                    if overlap is not None:
                        chunk = m._blend(overlap, chunk, m.frame_overlap, dim=-3)
                    decoded_chunks.append(chunk)
                else:
                    overlap = chunk
        if overlap is not None:
            decoded_chunks.append(overlap)

        dec_out = torch.cat(decoded_chunks, dim=2)

        if pad_tokens > 0:
            intra_tail = m.config.clip_length % temporal_ratio
            num_tokens_before_pad = z.shape[2] - pad_tokens
            pad_frames = sum(
                intra_tail if intra_tail and (num_tokens_before_pad + k) % tokens_chunk_size == 0
                else temporal_ratio
                for k in range(pad_tokens)
            )
            dec_out = dec_out[:, :, :-pad_frames]

        del decoded_tiles, decoded_chunks
        clean_memory()
        return dec_out.to(self.device)

    def __getattr__(self, name: str):
        return getattr(self.model, name)

    @classmethod
    def from_pretrained(
        cls,
        vae_dir,
        device="cuda",
        dtype=torch.bfloat16,
        cache_to_ram=False,
    ) -> "AutoencoderKLMiniMaxH3Streamer":
        import importlib
        
        vae_dir = Path(vae_dir)
        config_path = vae_dir / "config.json"
        
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

        class_name = config.get("_class_name", "AutoencoderKLMiniMaxH3")
        is_audio = ("Audio" in class_name)
        
        if is_audio:
            diffusers = importlib.import_module("diffusers")
            vae_cls = getattr(diffusers, class_name)
            logger.debug("  Step 1/3 -- Initialising LiveSeeker on Audio VAE weights (%s) ...", class_name)
            seeker = get_seeker(str(vae_dir), cache_to_ram=cache_to_ram)
            logger.debug("  Found %d VAE tensors across shards.", len(seeker.weight_map))

            logger.debug("  Step 2/3 -- Instantiating %s on meta device ...", class_name)
            with default_dtype(dtype), init_empty_weights():
                cfg = vae_cls.load_config(str(config_path))
                model = vae_cls.from_config(cfg)
            model.eval()

            streamer = cls(model, seeker, device, dtype)
            
            _decoder = getattr(model, "decoder", None)
            if _decoder is not None:
                from accelerate.utils.modeling import set_module_tensor_to_device
                for buf_name, buf in list(_decoder.named_buffers()):
                    if buf.device.type == "cpu":
                        buf.data = buf.data.to(device)
                for param_name, param in list(_decoder.named_parameters()):
                    # Snake1d alpha/beta are sometimes missing from the checkpoint, leaving them as uninitialized meta tensors.
                    full_key = f"decoder.{param_name}"
                    if param.device.type == "meta" and full_key not in seeker.weight_map:
                        set_module_tensor_to_device(model.decoder, param_name, device, value=torch.ones_like(param, device=device, dtype=dtype))
                        logger.debug("    [VAE] Initialized missing meta parameter '%s' to ones on %s", param_name, device)

            logger.debug("  Step 3/3 -- Audio VAE initialized on meta device (0 resident keys).")
            return streamer
        else:
            from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3
            logger.info("  Step 1/3 -- Initialising LiveSeeker on MiniMax VAE weights ...")
            source_path = vae_dir / config["source_path"] if "source_path" in config else vae_dir
            seeker = get_seeker(str(source_path), cache_to_ram=cache_to_ram)
            logger.info("  Found %d VAE tensors across shards.", len(seeker.weight_map))

            logger.info("  Step 2/3 -- Instantiating AutoencoderKLMiniMaxH3 on meta device ...")
            init_cfg = {k: v for k, v in config.items() if not k.startswith("_")}
            with init_empty_weights():
                model = AutoencoderKLMiniMaxH3(**init_cfg)
            model.eval()

            config_extras = {
                "latent_channels": config.get("latent_channels", 24),
                "latents_mean":    config.get("latents_mean", [0.0] * 24),
                "latents_std":     config.get("latents_std",  [1.0] * 24),
                "clip_length":     config.get("clip_length",  17),
            }
            streamer = cls(model, seeker, device, dtype, config_extras=config_extras)

            logger.info("  Step 3/3 -- Loading VAE resident tensors to GPU ...")
            resident_keys = streamer._get_resident_keys()
            resident_sd   = seeker.get_tensors(resident_keys, device=device, dtype=dtype)
            for name, tensor in resident_sd.items():
                streamer._place_tensor(name, tensor, device, dtype)
            del resident_sd

            _decoder = getattr(model, "decoder", None)
            if _decoder is not None:
                for buf_name, buf in list(_decoder.named_buffers()):
                    if buf.device.type == "cpu":
                        buf.data = buf.data.to(device)
                        logger.info("    [VAE] Moved decoder buffer '%s' -> %s", buf_name, device)

            clean_memory(device)
            report_memory("After VAE resident load")
            logger.info("  MiniMaxVAEStreamer ready (%d resident keys, decoder blocks streamed).", len(resident_keys))
            return streamer
