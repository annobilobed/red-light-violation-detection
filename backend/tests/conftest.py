import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# Tests must not inherit deployment settings (the Docker image sets
# RLV_REQUIRE_AUTH and usually RLV_PASSWORD). Cleared before any fixture
# builds an app, including module-scoped ones; tests that need these set them
# with monkeypatch.
DEPLOYMENT_VARS = ("RLV_PASSWORD", "RLV_REQUIRE_AUTH", "RLV_ALLOWED_ORIGINS", "RLV_SESSION_SECRET",
                   "RLV_COOKIE_SECURE", "RLV_MAX_UPLOAD_MB", "RLV_DATA_DIR")
for _var in DEPLOYMENT_VARS:
    os.environ.pop(_var, None)
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from tools.make_synthetic_video import generate  # noqa: E402


@pytest.fixture(scope="session")
def synthetic(tmp_path_factory):
    """The synthetic junction video plus its scenario and config."""
    d = tmp_path_factory.mktemp("synthetic")
    video = d / "synthetic_junction.mp4"
    scenario = generate(video)
    config = json.loads((d / "synthetic_junction.config.json").read_text())
    return {"video": video, "scenario": scenario, "config": config, "dir": d}


@pytest.fixture(autouse=True)
def _hermetic_env(monkeypatch):
    """Tests must not inherit deployment settings (e.g. inside the Docker
    image, which sets RLV_REQUIRE_AUTH and usually RLV_PASSWORD). Tests that
    need them set them explicitly."""
    for var in DEPLOYMENT_VARS:
        monkeypatch.delenv(var, raising=False)
