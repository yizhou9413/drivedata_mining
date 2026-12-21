"""Local HuggingFace Video-VLM batched inference runner (Qwen3-VL / Qwen2.5-VL)."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Sequence

from PIL import Image

logger = logging.getLogger(__name__)


def _friendly_model_name(model_path: str) -> str:
    parts = [p for p in model_path.rstrip("/").split("/") if p]
    for p in reversed(parts):
        if p.startswith("models--"):
            segs = p.split("--")
            return segs[-1] if len(segs) >= 3 else p
    return parts[-1] if parts else "vlm"


class LocalQwenVideoTagger:
    """Batched BF16 inference wrapper for Qwen3-VL / Qwen2.5-VL / Qwen2-VL."""

    def __init__(
        self,
        model_path: str = "Qwen/Qwen3-VL-8B-Instruct",
        device: str = "cuda:0",
        torch_dtype: str = "bfloat16",
        attn_implementation: str = "sdpa",
        input_format: str = "video",
        min_pixels: int = 128 * 28 * 28,
        max_pixels: int = 320 * 28 * 28,
        max_new_tokens: int = 512,
        hf_cache_dir: Optional[str] = None,
    ) -> None:
        import torch
        from transformers import AutoProcessor

        if hf_cache_dir:
            os.makedirs(hf_cache_dir, exist_ok=True)
            os.environ.setdefault("HF_HOME", hf_cache_dir)

        try:
            from transformers import AutoModelForImageTextToText as AutoVLM
        except ImportError:
            from transformers import AutoModelForVision2Seq as AutoVLM

        self.model_path = model_path
        self.model_name = _friendly_model_name(model_path)
        self.device = device
        self.input_format = input_format
        self.max_new_tokens = max_new_tokens

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        dt = dtype_map.get(torch_dtype, torch.bfloat16)

        logger.info(
            "Loading processor & model '%s' on %s (dtype=%s, attn=%s)...",
            model_path,
            device,
            torch_dtype,
            attn_implementation,
        )

        proc_kwargs: Dict[str, Any] = {"trust_remote_code": True}
        if hf_cache_dir:
            proc_kwargs["cache_dir"] = hf_cache_dir
        try:
            self.processor = AutoProcessor.from_pretrained(
                model_path,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
                **proc_kwargs,
            )
        except TypeError:
            self.processor = AutoProcessor.from_pretrained(model_path, **proc_kwargs)

        if hasattr(self.processor, "tokenizer") and self.processor.tokenizer is not None:
            self.processor.tokenizer.padding_side = "left"
            if self.processor.tokenizer.pad_token_id is None:
                self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token

        load_kwargs: Dict[str, Any] = {
            "device_map": device,
            "trust_remote_code": True,
        }
        if hf_cache_dir:
            load_kwargs["cache_dir"] = hf_cache_dir
        if attn_implementation and attn_implementation != "auto":
            load_kwargs["attn_implementation"] = attn_implementation

        # Support both transformers 4.x (`torch_dtype`) and 5.x (`dtype`)
        try:
            self.model = AutoVLM.from_pretrained(model_path, dtype=dt, **load_kwargs).eval()
        except TypeError:
            self.model = AutoVLM.from_pretrained(model_path, torch_dtype=dt, **load_kwargs).eval()

        if hasattr(self.model, "generation_config"):
            for attr in ("temperature", "top_p", "top_k"):
                if hasattr(self.model.generation_config, attr):
                    setattr(self.model.generation_config, attr, None)

        logger.info("Loaded model %s successfully.", self.model_name)

    def _build_batch_inputs(
        self,
        batch_images: Sequence[Sequence[Image.Image]],
        system_prompt: str,
        user_prompts: Sequence[str],
        batch_video_metadata: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        texts: List[str] = []
        if self.input_format == "video":
            videos: List[List[Image.Image]] = []
            metas: List[Dict[str, Any]] = []
            for idx, (imgs, u_prompt) in enumerate(zip(batch_images, user_prompts)):
                frame_list = list(imgs)
                meta = dict(batch_video_metadata[idx]) if batch_video_metadata is not None else None
                if len(frame_list) % 2 == 1:
                    frame_list.append(frame_list[-1])
                    if meta is not None and "frames_indices" in meta and meta["frames_indices"]:
                        meta["frames_indices"] = list(meta["frames_indices"]) + [meta["frames_indices"][-1]]
                messages = [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "video"},
                            {"type": "text", "text": u_prompt},
                        ],
                    },
                ]
                prompt_text = self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                texts.append(prompt_text)
                videos.append(frame_list)
                if meta is not None:
                    metas.append(meta)

            proc_kwargs: Dict[str, Any] = {
                "text": texts,
                "videos": videos,
                "padding": True,
                "return_tensors": "pt",
            }
            if metas and len(metas) == len(videos):
                proc_kwargs["video_metadata"] = metas
                proc_kwargs["do_sample_frames"] = False
            try:
                return self.processor(**proc_kwargs)
            except TypeError:
                proc_kwargs.pop("video_metadata", None)
                proc_kwargs.pop("do_sample_frames", None)
                return self.processor(**proc_kwargs)

        # Interleaved multi-image mode
        flat_images: List[Image.Image] = []
        for imgs, u_prompt in zip(batch_images, user_prompts):
            content: List[Dict[str, Any]] = []
            for idx, im in enumerate(imgs, start=1):
                content.append({"type": "text", "text": f"[Frame {idx:02d}]"})
                content.append({"type": "image"})
                flat_images.append(im)
            content.append({"type": "text", "text": "\n" + u_prompt})
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ]
            prompt_text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            texts.append(prompt_text)

        return self.processor(
            text=texts,
            images=flat_images,
            padding=True,
            return_tensors="pt",
        )

    def generate_batch(
        self,
        batch_images: Sequence[Sequence[Image.Image]],
        system_prompt: str,
        user_prompts: Sequence[str],
        batch_video_metadata: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> List[str]:
        """Run deterministic batched generation on a list of clip frame sequences."""
        import torch

        if not batch_images:
            return []

        target_dev = getattr(self.model, "device", self.device)
        inputs = self._build_batch_inputs(
            batch_images,
            system_prompt,
            user_prompts,
            batch_video_metadata=batch_video_metadata,
        )
        inputs = {
            k: (v.to(target_dev) if hasattr(v, "to") else v)
            for k, v in inputs.items()
        }

        input_len = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )

        gen_ids = output_ids[:, input_len:]
        return self.processor.batch_decode(gen_ids, skip_special_tokens=True)
