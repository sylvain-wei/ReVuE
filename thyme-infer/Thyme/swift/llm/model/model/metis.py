# Modified for ReVuE.
from swift.llm import TemplateType

from ..constant import MLLMModelType
from ..register import Model, ModelGroup, ModelMeta, get_model_tokenizer_multimodal, register_model
from ..patcher import patch_output_clone, patch_output_to_input_device


def get_model_tokenizer_metis(*args, **kwargs):
    from transformers import Qwen3VLForConditionalGeneration
    kwargs['automodel_class'] = kwargs['automodel_class'] or Qwen3VLForConditionalGeneration
    model, tokenizer = get_model_tokenizer_multimodal(*args, **kwargs)
    if model is not None:
        base = model.model
        emb = getattr(base, 'embed_tokens', None)
        if emb is None and hasattr(base, 'language_model'):
            emb = base.language_model.embed_tokens
        if emb is not None:
            patch_output_clone(emb)
            patch_output_to_input_device(emb)
    return model, tokenizer


register_model(
    ModelMeta(
        MLLMModelType.qwen3_vl,
        [
            ModelGroup([
                Model('Accio-Lab/Metis-8B-ColdStart', 'Accio-Lab/Metis-8B-ColdStart'),
                Model('Accio-Lab/Metis-8B-RL', 'Accio-Lab/Metis-8B-RL'),
            ]),
        ],
        TemplateType.qwen3_vl,
        get_model_tokenizer_metis,
        architectures=['Qwen3VLForConditionalGeneration'],
        requires=['transformers>=4.57'],
        tags=['vision', 'video'],
    ))
