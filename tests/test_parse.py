from citeaudit.check_bib import cite_contexts, parse_bib
from citeaudit.parse import citation_instances, extract_json, parse_generation


def test_extract_json_from_fenced_text():
    text = 'Sure! Here it is:\n```json\n{"a": {"b": "x}y"}}\n```\nDone.'
    assert extract_json(text) == {"a": {"b": "x}y"}}


def test_parse_generation_flags_problems():
    text = """{"sentences": [
        {"text": "A [c1].", "cites": ["c1"]},
        {"text": "B [c2, c9].", "cites": ["c2", "c9"]}],
      "references": [
        {"key": "c1", "title": "T1", "authors": "Ann Lee; Bo Chen", "year": 2020},
        {"key": "c2", "title": "T2", "authors": ["X"], "year": 2021},
        {"key": "c3", "title": "T3", "authors": [], "year": 2022}]}"""
    parsed, problems = parse_generation(text)
    assert parsed["references"]["c1"]["authors"] == ["Ann Lee", "Bo Chen"]
    assert "dangling_cite:c9" in problems
    assert "uncited_reference:c3" in problems
    assert [i["key"] for i in citation_instances(parsed)] == ["c1", "c2"]


def test_parse_generation_bad_json():
    parsed, problems = parse_generation("no json here")
    assert parsed is None and problems[0].startswith("json_error")


def test_parse_bib_and_contexts():
    bib = """@inproceedings{devlin2019bert,
  title = {{BERT}: Pre-training of Deep Bidirectional Transformers},
  author = {Devlin, Jacob and Chang, Ming-Wei},
  year = {2019},
  booktitle = {NAACL}
}
"""
    entries = parse_bib(bib)
    assert entries["devlin2019bert"]["title"] == "BERT: Pre-training of Deep Bidirectional Transformers"
    assert entries["devlin2019bert"]["authors"] == ["Devlin, Jacob", "Chang, Ming-Wei"]
    tex = r"\begin{document} Pretraining helps \citep{devlin2019bert}. Other text here."
    assert list(cite_contexts(tex)) == ["devlin2019bert"]
