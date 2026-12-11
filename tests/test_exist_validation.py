import pytest

from citeaudit.analyze import exist_validation_from


def _population():
    # 10 references: 4 correct, 2 metadata errors, 2 unresolved, 2 fabricated.
    labels = (["exists_correct"] * 4 + ["exists_metadata_error"] * 2
              + ["unresolved"] * 2 + ["fabricated"] * 2)
    return {f"r{i}": lab for i, lab in enumerate(labels)}


def test_precision_kappa_and_corrected_share():
    pipeline = _population()
    human = {
        "r0": "exists_correct", "r1": "exists_correct",           # correct x2
        "r4": "exists_metadata_error", "r5": "exists_correct",    # meta err: 1 of 2
        "r6": "fabricated", "r7": "exists_correct",               # unresolved: half fabricated
        "r8": "fabricated", "r9": "cannot_verify",                # fabricated: 1 decided
    }
    ev = exist_validation_from(pipeline, human)
    assert ev["n"] == 8
    assert ev["n_cannot_verify"] == 1
    assert ev["precision"] == {"exists_correct": 1.0, "exists_metadata_error": 0.5,
                               "fabricated": 1.0}
    assert ev["human_given_pipeline"]["unresolved"]["fabricated"] == 0.5
    # Kappa only over pairs where both sides decided (excludes unresolved, cannot_verify).
    assert ev["n_decided"] == 5
    assert ev["agreement"] == 0.8
    assert ev["pipeline_share"]["unresolved"] == 0.2
    # Corrected fabricated share: 0.2*0.5 (unresolved) + 0.2*1.0 (fabricated) = 0.3
    assert ev["corrected_share"]["fabricated"] == pytest.approx(0.3)
    assert sum(ev["corrected_share"].values()) == pytest.approx(1.0)


def test_no_corrected_share_when_a_stratum_is_unlabeled():
    pipeline = _population()
    human = {"r0": "exists_correct", "r8": "fabricated"}  # no unresolved or meta-error labels
    ev = exist_validation_from(pipeline, human)
    assert "corrected_share" not in ev
    assert ev["precision"]["exists_metadata_error"] is None


def test_no_overlap_returns_none():
    assert exist_validation_from(_population(), {"x": "fabricated"}) is None
