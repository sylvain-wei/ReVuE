# Modified for ReVuE.
from __future__ import annotations

import torch

from ..base import BaseModel  # noqa: F401
from .model import Thyme
from .utils import SPECIAL_STRING_LIST


class ThymeQwen3VL(Thyme):
    @staticmethod
    def _model_class():
        from transformers import Qwen3VLForConditionalGeneration
        return Qwen3VLForConditionalGeneration

    def __init__(
        self,
        model_path: str,
        min_pixels=None,
        max_pixels=None,
        max_new_tokens=2048,
        top_p=0.001,
        top_k=1,
        temperature=0.01,
        repetition_penalty=1.0,
        max_iterations=5,
        max_retry=5,
        use_custom_prompt=True,
        system_prompt='You are a helpful assistant.',
        post_process=True,
        verbose=False,
        **kwargs,
    ):
        super(Thyme, self).__init__(use_custom_prompt=use_custom_prompt)
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.top_p = top_p
        self.top_k = top_k
        self.temperature = temperature
        self.system_prompt = system_prompt
        self.max_iterations = max_iterations
        self.max_retry = max_retry
        self.verbose = verbose
        self.post_process = post_process
        self.fps = 2.0
        self.nframe = 64
        self.FRAME_FACTOR = 2
        assert model_path is not None
        self.model_path = model_path

        from transformers import AutoProcessor
        model_cls = self._model_class()
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.generate_kwargs = dict(
            max_new_tokens=max_new_tokens,
            top_p=top_p,
            top_k=top_k,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            stop_strings=SPECIAL_STRING_LIST,
            eos_token_id=self.processor.tokenizer.eos_token_id,
            tokenizer=self.processor.tokenizer,
        )
        self.model = model_cls.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map='auto', attn_implementation='sdpa'
        )
        self.model.eval()
        torch.cuda.empty_cache()


class ThymeQwen3VLMoe(ThymeQwen3VL):
    @staticmethod
    def _model_class():
        from transformers import Qwen3VLMoeForConditionalGeneration
        return Qwen3VLMoeForConditionalGeneration
