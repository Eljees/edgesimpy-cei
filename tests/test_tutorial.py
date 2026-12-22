import json
import subprocess
import sys
from pathlib import Path


def test_tutorial_runs_on_local_fixture(tmp_path):
    script = Path(__file__).resolve().parents[1] / "examples" / "tutorial.py"
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=True,
    )
    report = json.loads(result.stdout)
    assert report["sample"]["servers"] == 6
    assert report["scenario"]["servers"] == report["scenario"]["users"] == 8
    assert {"rho", "collinear", "advice"} <= report["screening"].keys()

    rows = report["policies"]
    assert [row["policy"] for row in rows] == [
        "first_fit", "best_fit", "worst_fit", "latency_aware", "sla_least_central",
        "cei", "cei:centrality_bands=3",
    ]
    for row in rows:
        assert 0 <= row["sla_violation_rate"] <= 1
        assert row["mean_delay"] >= 0
        assert row["power_all_on_w"] > 0
        assert row["central_blast_radius"] is not None
        assert "recovery_steps" in row

    ranked = report["top_servers"]
    assert len({row["server"] for row in ranked}) == len(ranked) == 5
    scores = [row["score"] for row in ranked]
    assert scores == sorted(scores, reverse=True)
    assert not list(tmp_path.iterdir())
