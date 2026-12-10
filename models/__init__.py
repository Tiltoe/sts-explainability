"""Package init: disable transformers Hub kernels (network calls on every .train(), see NOTES.md)."""

import os

os.environ.setdefault("USE_HUB_KERNELS", "NO")
