__all__ = [
    "judge_client",
    "validator",
    "anchor",
    "privilege",
    "rollout_archive",
    "evidence_state",
    "opd_losses",
    "group_types",
]


def __getattr__(name):
    if name in __all__:
        import importlib

        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
