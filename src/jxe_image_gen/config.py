"""Provider endpoints, tier pricing, size/aspect tables, and API limits."""

from __future__ import annotations

from typing import Any

TIERS: dict[str, dict[str, Any]] = {
    "low": {
        "enabled": True,
        "text_to_image": "fal-ai/flux-2/klein/4b",
        "edit_image": None,
        "allowed_sizes": ("1k",),
        "prices_usd": {"1k": 0.005},
    },
    "medium": {
        "enabled": True,
        "text_to_image": "blackforestlabs/flux-3/klein/text-to-image",
        "edit_image": "blackforestlabs/flux-3/klein/edit-image",
        "allowed_sizes": ("1k", "1.5k", "2k", "4k"),
        "prices_usd": {"1k": 0.009, "1.5k": 0.011, "2k": 0.014, "4k": 0.036},
    },
    "high": {
        "enabled": True,
        "text_to_image": "blackforestlabs/flux-3.1/fast/text-to-image",
        "edit_image": "blackforestlabs/flux-3.1/fast/edit-image",
        "allowed_sizes": ("1k", "2k", "4k"),
        "prices_usd": {"1k": 0.015, "2k": 0.04, "4k": 0.11},
    },
}

NVIDIA_ENDPOINTS: dict[str, str | None] = {
    "low": "https://ai.api.nvidia.com/v1/genai/black-forest-labs/flux.2-klein-4b",
    "medium": "https://ai.api.nvidia.com/v1/genai/black-forest-labs/flux-3-image-klein",
    "high": None,
}

SIZE_MAP: dict[str, tuple[int, int]] = {
    "1k": (1024, 1024),
    "1.5k": (1440, 1440),
    "2k": (2048, 2048),
    "4k": (4096, 4096),
}

ASPECT_RATIOS: tuple[str, ...] = (
    "auto",
    "21:9",
    "2:1",
    "16:9",
    "3:2",
    "7:5",
    "4:3",
    "5:4",
    "1:1",
    "4:5",
    "3:4",
    "5:7",
    "2:3",
    "9:16",
    "1:2",
)

NVIDIA_LOW_STEPS = 4
MIN_DIM = 256
MAX_DIM = 4096
DIM_MULTIPLE = 16
MAX_REFS = 10
MAX_BOXES = 32
DEFAULT_TIMEOUT_S = 120.0
DEFAULT_INTERVAL_S = 2.0
DOWNLOAD_TIMEOUT_S = 60.0
