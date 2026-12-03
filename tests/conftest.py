"""Shared pytest setup: every test runs in MOCK mode (no models, no downloads, CPU only)."""

import os

os.environ["MOCK_MODELS"] = "1"
