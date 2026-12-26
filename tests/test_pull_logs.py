"""python -m pytest tests/test_pull_logs.py   (or run the file directly)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import pull_logs as p  # noqa: E402


def test_checks():
    assert p.problem("nowcast_log.csv", b"h\n1\n2\n", b"h\n1\n") is None
    assert p.problem("nowcast_log.csv", b"h\n1\n", None) is None
    assert "incomplete" in p.problem("nowcast_log.csv", b"h\n1\n2", b"h\n1\n")
    assert "continue" in p.problem("nowcast_log.csv", b"h\n9\n2\n", b"h\n1\n")
    assert "continue" in p.problem("nowcast_log.csv", b"h\n", b"h\n1\n")
    assert p.problem("prediction_tape.csv", b"h\n9\n", b"h\n1\n") is None   # settled results get filled in


def test_failure_leaves_previous_copies(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "PULL_DIR", tmp_path)
    monkeypatch.setattr(p, "LATEST", tmp_path / "latest")
    monkeypatch.setattr(p.time, "sleep", lambda s: None)
    p.LATEST.mkdir()
    (p.LATEST / "nowcast_log.csv").write_bytes(b"h\n1\n")
    monkeypatch.setattr(p, "remote", lambda cfg, cmd: b"h\n")
    try:
        p.pull({"bot_dir": "x"})
        raise SystemExit("accepted a truncated log")
    except RuntimeError:
        pass
    assert (p.LATEST / "nowcast_log.csv").read_bytes() == b"h\n1\n"
    assert [f.name for f in tmp_path.iterdir()] == ["latest"]
