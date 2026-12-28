import logging
from datetime import datetime

from voice_processing import voice_log


def test_log_goes_to_the_hour_it_happened(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICE_LOG_DIR", str(tmp_path))
    handler = voice_log.HourlyFileHandler()
    for when in (datetime(2026, 12, 28, 23, 59, 59), datetime(2026, 12, 29, 0, 0, 1)):
        record = logging.LogRecord("voice", logging.INFO, "", 0, str(when), None, None)
        record.created = when.timestamp()
        handler.emit(record)
    assert "23:59:59" in (tmp_path / "voice_2026-12-28" / "23_voice.log").read_text()
    assert "00:00:01" in (tmp_path / "voice_2026-12-29" / "00_voice.log").read_text()


def test_history_continues_over_hours_and_days(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICE_LOG_DIR", str(tmp_path))
    history = voice_log.History()
    assert history.load() == []
    for number, name in enumerate(["voice_2026-12-27/23", "voice_2026-12-28/09", "voice_2026-12-28/16"], 1):
        path = tmp_path / f"{name}_history.jsonl"
        path.parent.mkdir(exist_ok=True)
        path.write_text(f'{{"id": {number * 10}}}\n{{"id": {number * 10 + 1}}}\n')
    history.add({"id": 99})
    assert [r["id"] for r in history.load()] == [10, 11, 20, 21, 30, 31, 99]
    assert [r["id"] for r in history.load(3)] == [30, 31, 99]
