# Modified for ReVuE.
from typing import Any, Dict

from ..register import register_template
from ..template_inputs import StdTemplateInputs
from ..utils import findall
from .qwen import Qwen2VLTemplate, Qwen2_5VLTemplate, QwenTemplateMeta
from ..constant import MLLMTemplateType


class MetisQwen3VLTemplate(Qwen2_5VLTemplate):
    version = 'qwen3vl'

    def replace_tag(self, media_type, index, inputs):
        if media_type == 'image':
            return ['<|vision_start|><|image_pad|><|vision_end|>']
        return super().replace_tag(media_type, index, inputs)

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super(Qwen2VLTemplate, self)._encode(inputs)
        processor = self.processor
        input_ids = encoded['input_ids']
        labels = encoded['labels']
        images = inputs.images
        videos = inputs.videos
        for media_type in ['images', 'videos']:
            if locals()[media_type]:
                if media_type == 'images':
                    media_token = self.image_token_id
                    media_inputs = processor.image_processor(
                        images=images, videos=None, return_tensors='pt')
                    media_grid_thw = media_inputs['image_grid_thw']
                else:
                    media_inputs = processor.image_processor(
                        images=None, videos=videos, return_tensors='pt')
                    media_grid_thw = media_inputs['video_grid_thw']
                    media_token = self.video_token_id
                idx_list = findall(input_ids, media_token)
                merge_length = processor.image_processor.merge_size**2

                def _get_new_tokens(i):
                    token_len = (media_grid_thw[i].prod() // merge_length)
                    return [media_token] * token_len

                input_ids, labels = self._extend_tokens(input_ids, labels, idx_list, _get_new_tokens)
                encoded.update(media_inputs)

        encoded['input_ids'] = input_ids
        encoded['labels'] = labels
        return encoded

    def _post_encode(self, model, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if not self.is_training:
            return inputs
        out: Dict[str, Any] = {}
        for k in ('pixel_values', 'image_grid_thw', 'pixel_values_videos', 'video_grid_thw'):
            if inputs.get(k) is not None:
                out[k] = inputs[k]
        return out


register_template(QwenTemplateMeta(MLLMTemplateType.qwen3_vl, template_cls=MetisQwen3VLTemplate))
