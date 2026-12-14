from citeaudit.verify_exist import check_refs, has_source_error


def _ok(label="exists_correct"):
    return {"label": label, "sources_queried": ["s2"]}


def _err():
    return {"label": "unresolved", "sources_queried": ["s2:error:RuntimeError", "crossref"]}


def test_failed_lookups_are_retried_until_they_succeed():
    calls = {"a": 0, "b": 0}

    def lookup(ref):
        calls[ref["t"]] += 1
        if ref["t"] == "b" and calls["b"] < 3:
            return _err()
        return _ok()

    waits = []
    items = [{"key": "1", "ref": {"t": "a"}}, {"key": "2", "ref": {"t": "b"}}]
    rows = check_refs(items, lookup, passes=3, wait_s=5, sleep=waits.append)
    assert calls == {"a": 1, "b": 3}          # only the failed item is looked up again
    assert waits == [5, 5]
    assert not any(has_source_error(r) for r in rows)
    assert rows[1]["key"] == "2" and rows[1]["label"] == "exists_correct"


def test_stops_after_max_passes_and_keeps_the_error():
    items = [{"key": "1", "ref": {"t": "a"}}]
    waits = []
    rows = check_refs(items, lambda ref: _err(), passes=2, wait_s=1, sleep=waits.append)
    assert len(waits) == 2
    assert has_source_error(rows[0]) and rows[0]["label"] == "unresolved"


def test_no_passes_means_no_retry():
    waits = []
    rows = check_refs([{"key": "1", "ref": {}}], lambda ref: _err(), passes=0, sleep=waits.append)
    assert waits == [] and has_source_error(rows[0])
