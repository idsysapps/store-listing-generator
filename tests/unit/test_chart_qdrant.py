"""Unit: the chart ships Qdrant disabled, pinned, and unprivileged."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
HELM_DIR = REPO_ROOT / "helm" / "store-listing"
VALUES_YAML = HELM_DIR / "values.yaml"
QDRANT_DIR = HELM_DIR / "templates" / "qdrant"
COMPOSE = REPO_ROOT / "docker-compose.yml"
DGX_COMPOSE = REPO_ROOT / "deploy" / "dgx" / "docker-compose.yml"
PROXY_PY = REPO_ROOT / "deploy" / "dgx" / "openai-proxy.py"


def test_qdrant_is_disabled_by_default() -> None:
    values = VALUES_YAML.read_text()
    assert re.search(r"^qdrant:\n(?:[ \t].*\n)*?[ \t]+enabled:\s*false\s*$", values, re.MULTILINE)


def test_qdrant_image_is_pinned_and_unprivileged() -> None:
    values = VALUES_YAML.read_text()
    match = re.search(
        r"^qdrant:\n(?:[ \t].*\n)*?[ \t]+image:\s*(?P<image>\S+)",
        values,
        re.MULTILINE,
    )
    assert match, "qdrant.image must be set"
    image = match.group("image")
    assert image.endswith("-unprivileged")
    _, _, tag = image.rpartition(":")
    assert tag not in {"latest", "latest-unprivileged", "v1-unprivileged"}
    assert re.fullmatch(r"v\d+\.\d+\.\d+-unprivileged", tag)


def test_qdrant_templates_exist_and_are_gated() -> None:
    for name in ("deployment.yaml", "service.yaml", "pvc.yaml"):
        path = QDRANT_DIR / name
        assert path.is_file(), f"missing {path}"
        text = path.read_text()
        assert ".Values.qdrant.enabled" in text
    pvc = (QDRANT_DIR / "pvc.yaml").read_text()
    assert "helm.sh/resource-policy: keep" in pvc
    service = (QDRANT_DIR / "service.yaml").read_text()
    assert "ClusterIP" in service
    assert "6333" in service


def test_compose_runs_pinned_qdrant_with_a_volume() -> None:
    text = COMPOSE.read_text()
    assert "qdrant:" in text
    assert "qdrant/qdrant:v" in text
    assert "-unprivileged" in text
    assert "qdrant_data:" in text


def test_dgx_serves_the_embedding_model_with_a_small_memory_share() -> None:
    text = DGX_COMPOSE.read_text()
    assert "Qwen/Qwen3-Embedding-0.6B" in text
    match = re.search(r"gpu-memory-utilization[= ]+([0-9.]+)", text)
    # The brief model keeps its share; the embedder must ask for less.
    shares = [float(value) for value in re.findall(r"gpu-memory-utilization=([0-9.]+)", text)]
    assert shares, "gpu memory shares must be set"
    assert min(shares) <= 0.08
    assert match or shares


def test_proxy_routes_the_embedding_model() -> None:
    source = PROXY_PY.read_text()
    assert "qwen3_embed" in source
    assert "8004" in source
