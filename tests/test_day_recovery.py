import json

import pytest

from retina.engine.live import DAY_JOURNAL, DAY_OUTPUTS, begin_day_journal, recover_day_journal


def test_interrupted_day_restores_all_appends_and_removes_new_files(tmp_path):
    existing = {"sales.csv": b"header\nold sale\n", "decisions.csv": b"old decisions\n",
                "inventory_moves.csv": b"old inventory\n"}
    for name, content in existing.items():
        (tmp_path / name).write_bytes(content)
    begin_day_journal(tmp_path, 3)
    for name, content in existing.items():
        with (tmp_path / name).open("ab") as handle:
            handle.write(b"partial day\n")
    (tmp_path / "stock_daily.csv").write_bytes(b"new partial day\n")
    assert recover_day_journal(tmp_path, 3) is True
    assert all((tmp_path / name).read_bytes() == content for name, content in existing.items())
    assert not (tmp_path / "stock_daily.csv").exists()
    assert not (tmp_path / DAY_JOURNAL).exists()
    assert recover_day_journal(tmp_path, 3) is False


def test_saved_day_survives_crash_before_journal_cleanup(tmp_path):
    path = tmp_path / "receipts.csv"
    path.write_bytes(b"old\n")
    begin_day_journal(tmp_path, 2)
    path.write_bytes(b"old\ncommitted\n")
    (tmp_path / "decisions.csv").write_bytes(b"new committed file\n")
    assert recover_day_journal(tmp_path, 3) is False
    assert path.read_bytes() == b"old\ncommitted\n"
    assert (tmp_path / "decisions.csv").read_bytes() == b"new committed file\n"
    assert not (tmp_path / DAY_JOURNAL).exists()


def test_unexpected_journal_path_cannot_change_other_files(tmp_path):
    path = tmp_path / "outside.csv"
    path.write_bytes(b"keep")
    begin_day_journal(tmp_path, 0)
    journal = tmp_path / DAY_JOURNAL
    data = json.loads(journal.read_text(encoding="utf-8"))
    data["offsets"]["../outside.csv"] = None
    journal.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid day journal"):
        recover_day_journal(tmp_path, 0)
    assert path.read_bytes() == b"keep"
    assert journal.exists()


def test_shortened_checkpoint_fails_before_any_file_is_modified(tmp_path):
    (tmp_path / "sales.csv").write_bytes(b"original")
    (tmp_path / "trips.csv").write_bytes(b"long original")
    begin_day_journal(tmp_path, 1)
    (tmp_path / "sales.csv").write_bytes(b"original plus partial")
    (tmp_path / "trips.csv").write_bytes(b"short")
    with pytest.raises(ValueError, match="missing or shorter"):
        recover_day_journal(tmp_path, 1)
    assert (tmp_path / "sales.csv").read_bytes() == b"original plus partial"
    assert (tmp_path / DAY_JOURNAL).exists()


def test_stale_or_malformed_journal_does_not_restart_day(tmp_path):
    begin_day_journal(tmp_path, 4)
    with pytest.raises(ValueError, match="invalid day journal"):
        recover_day_journal(tmp_path, 6)
    with pytest.raises(RuntimeError, match="already exists"):
        begin_day_journal(tmp_path, 4)
    assert (tmp_path / DAY_JOURNAL).exists()


def test_journal_tracks_all_incremental_outputs(tmp_path):
    begin_day_journal(tmp_path, 0)
    journal = json.loads((tmp_path / DAY_JOURNAL).read_text(encoding="utf-8"))
    assert set(journal["offsets"]) == set(DAY_OUTPUTS)
    assert {"checkout_events.csv", "decisions.csv", "inventory_moves.csv", "stock_daily.csv"} <= set(DAY_OUTPUTS)


def test_recovery_keeps_checkout_header_and_reopens_empty_file(tmp_path):
    import csv
    from retina.engine.live import CheckoutCSV

    checkout = CheckoutCSV(tmp_path)
    begin_day_journal(tmp_path, 0)
    checkout("day", 0, {"date": "2025-01-01"})
    checkout("pay", 10, {"shopper": 1, "trip_id": "D0", "customer": "C1", "lines": [
        {"product_id": "p", "name": "Milk", "qty": 1, "price": 3.0, "promo": False}]})
    checkout.close()
    assert recover_day_journal(tmp_path, 0)
    with (tmp_path / "checkout_events.csv").open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 0
    (tmp_path / "checkout_events.csv").write_bytes(b"")
    checkout = CheckoutCSV(tmp_path)
    checkout.close()
    with (tmp_path / "checkout_events.csv").open(encoding="utf-8", newline="") as handle:
        assert next(csv.reader(handle))[0] == "date"
