from citeaudit.matching import classify_existence, normalize_title, surname, title_similarity

BERT = {"source": "s2", "title": "BERT: Pre-training of Deep Bidirectional Transformers for "
        "Language Understanding", "authors": ["Jacob Devlin", "Ming-Wei Chang"], "year": 2019}


def test_normalize_title():
    assert normalize_title("BERT: Pre-Training — of Déep") == "bert pre training of deep"


def test_title_similarity_ignores_case_and_punctuation():
    assert title_similarity("Attention is all you need.", "Attention Is All You Need") == 1.0
    assert title_similarity("Attention Is All You Need", "Graph Attention Networks") < 0.75


def test_surname_formats():
    assert surname("Vaswani, A.") == "vaswani"
    assert surname("Ashish Vaswani") == "vaswani"
    assert surname("José García") == "garcia"


def test_exists_correct():
    ref = {"title": BERT["title"], "authors": ["J. Devlin"], "year": 2018}  # arXiv year: within 1
    assert classify_existence(ref, [BERT])["label"] == "exists_correct"


def test_metadata_error_author_and_year():
    ref = {"title": BERT["title"], "authors": ["Yoshua Bengio"], "year": 2015}
    res = classify_existence(ref, [BERT])
    assert res["label"] == "exists_metadata_error"
    assert set(res["metadata_errors"]) == {"first_author", "year"}


def test_missing_fields_are_not_errors():
    ref = {"title": BERT["title"], "authors": [], "year": None}
    assert classify_existence(ref, [BERT])["label"] == "exists_correct"


def test_fabricated_and_unresolved():
    fake = {"title": "Hierarchical Contrastive Grounding for Faithful Citation Generation",
            "authors": ["Emily Zhang"], "year": 2021}
    assert classify_existence(fake, [BERT])["label"] == "fabricated"
    near = {"title": "BERT: Pre-training Deep Bidirectional Transformer for Understanding Language"}
    assert classify_existence(near, [BERT])["label"] == "unresolved"


def test_lookup_failure_is_never_fabricated():
    fake = {"title": "Some Invented Title"}
    assert classify_existence(fake, [], lookup_failed=True)["label"] == "unresolved"
