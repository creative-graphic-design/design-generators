import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import score_full_runs as scorer


def test_metric_count_and_shared_settings_validation() -> None:
    assert sum(len(metrics) for metrics in scorer.TASK_METRICS.values()) == 19
    scorer.validate_shared_settings([("original", {}), ("package", {})])
    with pytest.raises(scorer.ScoringError, match="settings differ"):
        scorer.validate_shared_settings(
            [("original", {}), ("package", {"batch_size": 128})]
        )


def test_read_json_requires_an_object(tmp_path: Path) -> None:
    path = tmp_path / "record.json"
    path.write_text("[]")
    with pytest.raises(scorer.ScoringError, match="expected a JSON object"):
        scorer.read_json(path)


def test_criterion_rejects_unregistered_content(tmp_path: Path) -> None:
    path = tmp_path / "criterion.md"
    path.write_text("not the registered criterion")
    with pytest.raises(scorer.ScoringError, match="criterion SHA-256 mismatch"):
        scorer.check_criterion(path)
