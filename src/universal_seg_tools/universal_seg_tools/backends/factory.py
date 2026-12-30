"""Registry/factory for constructing segmentation backends by name."""

from typing import Callable, Dict, Tuple

from universal_seg_tools.backends.base import BaseSegBackend


def _build_fastsam(**kwargs) -> BaseSegBackend:
    from universal_seg_tools.backends.fastsam_backend import FastSAMBackend
    return FastSAMBackend(**kwargs)


def _build_yoloe(**kwargs) -> BaseSegBackend:
    from universal_seg_tools.backends.yoloe_backend import YOLOEBackend
    return YOLOEBackend(**kwargs)


_REGISTRY: Dict[str, Callable[..., BaseSegBackend]] = {
    'fastsam': _build_fastsam,
    'yoloe': _build_yoloe,
}

AVAILABLE_BACKENDS: Tuple[str, ...] = tuple(_REGISTRY.keys())


def register_backend(name: str, builder: Callable[..., BaseSegBackend]) -> None:
    """Register a custom segmentation backend factory under a lowercase name."""
    key = str(name).strip().lower()
    if not key:
        raise ValueError('Backend name must be non-empty.')
    _REGISTRY[key] = builder


def create_backend(name: str, **kwargs) -> BaseSegBackend:
    """Instantiate a registered segmentation backend by name."""
    key = str(name).strip().lower()
    if key not in _REGISTRY:
        available = ', '.join(sorted(_REGISTRY.keys()))
        raise ValueError(f'Unknown segmentation backend "{name}". Available: {available}')
    return _REGISTRY[key](**kwargs)
