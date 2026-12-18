"""Keep the shareable, offline dashboard aligned with committed aggregates."""
import json
from pathlib import Path


def test_snapshot_matches_metrics():
    root = Path(__file__).resolve().parents[1]
    metrics = json.loads((root / "reports/metrics.json").read_text())
    html = (root / "web/benchmark.html").read_text()
    raw = html.split('id="snapshot">', 1)[1].split("</script>", 1)[0]
    assert json.loads(raw) == {
        "selected_model": metrics["selected_model"],
        "models": {k: v["test"]["confusion_matrix"] for k, v in metrics["models"].items()},
    }
