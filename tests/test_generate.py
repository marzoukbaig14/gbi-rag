from gbi_rag.generate import REFUSAL, build_prompt, cited_labels, generate, label


def test_label_format():
    assert label({"source": "a.pdf", "page": 3}) == "[a.pdf p.3]"


def test_build_prompt_labels_each_chunk():
    chunks = [{"source": "a.pdf", "page": 1, "text": "one"}, {"source": "b.pdf", "page": 9, "text": "two"}]
    prompt = build_prompt("Q?", chunks)
    assert "[a.pdf p.1]\none" in prompt and "[b.pdf p.9]\ntwo" in prompt
    assert "Question: Q?" in prompt


def test_cited_labels_single_and_combined():
    answer = "X [a.pdf p.3]. Y [a.pdf p.3] [b.pdf p.10]. Z [a.pdf p.19, p.20, 21]."
    assert cited_labels(answer) == ["[a.pdf p.3]", "[b.pdf p.10]", "[a.pdf p.19]", "[a.pdf p.20]", "[a.pdf p.21]"]


def test_generate_refuses_without_chunks():
    assert generate("anything", []) == REFUSAL


def test_cited_labels_range():
    assert cited_labels("See [a.pdf p.19-21].") == ["[a.pdf p.19]", "[a.pdf p.20]", "[a.pdf p.21]"]
