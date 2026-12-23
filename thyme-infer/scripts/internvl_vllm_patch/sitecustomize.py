import importlib.abc
import importlib.machinery
import sys

_TARGET = "vllm.attention.layer"


def _apply(module) -> None:
    try:
        backend_enum = module._Backend
        cls = module.MultiHeadAttention
    except AttributeError:
        return
    if getattr(cls, "_internvl_sdpa_patched", False):
        return
    orig_init = cls.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if getattr(self, "attn_backend", None) == backend_enum.XFORMERS:
            self.attn_backend = backend_enum.TORCH_SDPA

    cls.__init__ = __init__
    cls._internvl_sdpa_patched = True


class _Hook(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != _TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.loader is None:
            return None
        orig_loader = spec.loader

        class _Loader(importlib.abc.Loader):
            def create_module(self, s):
                return orig_loader.create_module(s)

            def exec_module(self, module):
                orig_loader.exec_module(module)
                _apply(module)

        spec.loader = _Loader()
        return spec


sys.meta_path.insert(0, _Hook())
