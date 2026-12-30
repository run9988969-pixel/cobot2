"""ROS-agnostic segmentation backend interfaces and factory."""

from universal_seg_tools.backends.base import (
    BaseSegBackend,
    SegInstance,
    filter_and_assign_ids,
    resolve_model_path,
)
from universal_seg_tools.backends.factory import (
    AVAILABLE_BACKENDS,
    create_backend,
    register_backend,
)

__all__ = [
    'AVAILABLE_BACKENDS',
    'BaseSegBackend',
    'SegInstance',
    'create_backend',
    'filter_and_assign_ids',
    'register_backend',
    'resolve_model_path',
]
