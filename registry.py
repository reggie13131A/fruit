# ssl/registry.py
from typing import Callable, Dict

_ALGOS: Dict[str, Callable] = {}

def register_algo(name: str):
    def deco(fn: Callable):
        _ALGOS[name] = fn
        return fn
    return deco

def get_algo(name: str) -> Callable:
    if name not in _ALGOS:
        raise KeyError(f"Unknown algo '{name}'. Available: {list(_ALGOS.keys())}")
    return _ALGOS[name]

def list_algos():
    return list(_ALGOS.keys())