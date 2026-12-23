# Modified for ReVuE.
from .gpt import OpenAIWrapper, GPT4V
from .hf_chat_model import HFChatModel
from .claude import Claude_Wrapper, Claude3V
from .glm_vision import GLMVisionAPI
from .cloudwalk import CWWrapper
from .siliconflow import SiliconFlowAPI, TeleMMAPI
from .hunyuan import HunyuanVision
from .jt_vl_chat import JTVLChatAPI
from .taiyi import TaiyiAPI
from .lmdeploy import LMDeployAPI
from .taichu import TaichuVLAPI, TaichuVLRAPI
from .doubao_vl_api import DoubaoVL
from .mug_u import MUGUAPI
from .kimivl_api import KimiVLAPIWrapper, KimiVLAPI

class _MissingAPIStub:
    def __init__(self, *args, _missing_name="API wrapper", **kwargs):
        raise ImportError(
            f"{_missing_name} is not available in Thyme's vendored "
            f"VLMEvalKit fork. Use a different model or vendor the missing "
            f"file from upstream open-compass/VLMEvalKit."
        )


def _missing(name):
    def _factory(*args, **kwargs):
        raise ImportError(
            f"{name} is not available in Thyme's vendored VLMEvalKit fork."
        )
    return _factory


GeminiWrapper = _missing("GeminiWrapper")
Gemini = _missing("Gemini")
QwenVLWrapper = _missing("QwenVLWrapper")
QwenVLAPI = _missing("QwenVLAPI")
Qwen2VLAPI = _missing("Qwen2VLAPI")
QwenAPI = _missing("QwenAPI")
Reka = _missing("Reka")
SenseChatVisionAPI = _missing("SenseChatVisionAPI")
bailingMMAPI = _missing("bailingMMAPI")
BlueLMWrapper = _missing("BlueLMWrapper")
BlueLM_API = _missing("BlueLM_API")

__all__ = [
    'OpenAIWrapper', 'HFChatModel', 'GeminiWrapper', 'GPT4V', 'Gemini',
    'QwenVLWrapper', 'QwenVLAPI', 'QwenAPI', 'Claude3V', 'Claude_Wrapper',
    'Reka', 'GLMVisionAPI', 'CWWrapper', 'SenseChatVisionAPI', 'HunyuanVision',
    'Qwen2VLAPI', 'BlueLMWrapper', 'BlueLM_API', 'JTVLChatAPI',
    'bailingMMAPI', 'TaiyiAPI', 'TeleMMAPI', 'SiliconFlowAPI', 'LMDeployAPI',
    'TaichuVLAPI', 'TaichuVLRAPI', 'DoubaoVL', "MUGUAPI", 'KimiVLAPIWrapper', 'KimiVLAPI'
]
