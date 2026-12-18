"""Unit: the postgres deployment never jumps a major version on its own.

A floating `:latest` tag moved from PostgreSQL 18 to 19, and 19 refuses to
open a data directory initialized by 18 (#401). The image must name its major
version, and the deployment must stop the old pod before starting the new one
so two servers never share the data directory.
"""

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
HELM_DIR = REPO_ROOT / "helm" / "store-listing"
VALUES_YAML = HELM_DIR / "values.yaml"
POSTGRES_DEPLOYMENT = HELM_DIR / "templates" / "postgres" / "deployment.yaml"


def _postgres_image() -> str:
    m = re.search(
        r"^postgres:\n(?:[ \t].*\n)*?[ \t]+image:\s*(?P<image>\S+)",
        VALUES_YAML.read_text(),
        re.MULTILINE,
    )
    assert m, "postgres.image must be set in values.yaml"
    return m.group("image")


def test_postgres_image_is_pinned_to_major_18() -> None:
    image = _postgres_image()
    _, _, tag = image.rpartition(":")
    assert re.fullmatch(r"18(\.\d+)*", tag), (
        f"postgres.image must pin PostgreSQL 18 to match the data volume, got: {image!r}"
    )


def test_postgres_deployment_recreates_instead_of_rolling() -> None:
    template = POSTGRES_DEPLOYMENT.read_text()
    assert re.search(r"^  strategy:\n    type: Recreate$", template, re.MULTILINE), (
        "postgres deployment must use the Recreate strategy"
    )
