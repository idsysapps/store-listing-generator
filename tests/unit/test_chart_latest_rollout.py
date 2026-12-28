"""Unit: :latest Deployments roll on every Helm upgrade.

Production pins the app and trend-service images to `:latest`. Helm upgrade
does not change that image string, so Kubernetes leaves the running pods in
place. Annotating the pod template with the release revision changes the
spec on every upgrade, and the new pods pull `:latest` (issue #413).
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
HELM_DIR = REPO_ROOT / "helm" / "store-listing"
APP_DEPLOYMENT = HELM_DIR / "templates" / "app" / "deployment.yaml"
BEAT_DEPLOYMENT = HELM_DIR / "templates" / "app" / "beat-deployment.yaml"
TREND_DEPLOYMENT = HELM_DIR / "templates" / "trend-service" / "deployment.yaml"
POSTGRES_DEPLOYMENT = HELM_DIR / "templates" / "postgres" / "deployment.yaml"

ROLLOUT_ANNOTATION = "store-listing.io/helm-revision: {{ .Release.Revision | quote }}"


def test_app_pod_template_rolls_on_helm_revision() -> None:
    assert ROLLOUT_ANNOTATION in APP_DEPLOYMENT.read_text()


def test_beat_pod_template_rolls_on_helm_revision() -> None:
    assert ROLLOUT_ANNOTATION in BEAT_DEPLOYMENT.read_text()


def test_trend_service_pod_template_rolls_on_helm_revision() -> None:
    assert ROLLOUT_ANNOTATION in TREND_DEPLOYMENT.read_text()


def test_postgres_pod_template_does_not_roll_on_helm_revision() -> None:
    assert ROLLOUT_ANNOTATION not in POSTGRES_DEPLOYMENT.read_text()
