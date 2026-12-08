import io
import json
import zipfile

import pytest

from gbi_rag.discovery import dedup, organize, tag
from gbi_rag.discovery.extract import classify_quality, extract, first_date, parse_front_matter
from gbi_rag.discovery.guard import UnsafePathError, assert_inside, check_paths
from gbi_rag.discovery.unpack import extract_all, is_junk, safe_member_path

# --- guard ---


def test_guard_accepts_local_dirs_inside_repo(tmp_path):
    assert check_paths(tmp_path, {"data": tmp_path / "data", "out": tmp_path / "data" / "x"}) == tmp_path.resolve()


@pytest.mark.parametrize("name", ["OneDrive-Northeastern", "Library/CloudStorage/x"])
def test_guard_rejects_cloud_paths(tmp_path, name):
    repo = tmp_path / name / "repo"
    repo.mkdir(parents=True)
    with pytest.raises(UnsafePathError, match="cloud-synced"):
        check_paths(repo, {"data": repo / "data"})


def test_guard_follows_symlinks_into_cloud_storage(tmp_path):
    cloud = tmp_path / "OneDrive" / "stuff"
    cloud.mkdir(parents=True)
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "data").symlink_to(cloud)
    with pytest.raises(UnsafePathError):
        check_paths(repo, {"data": repo / "data"})


def test_guard_rejects_dirs_outside_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    with pytest.raises(UnsafePathError, match="outside the repo"):
        check_paths(repo, {"out": tmp_path / "elsewhere"})
    with pytest.raises(UnsafePathError):
        assert_inside(tmp_path / "elsewhere", repo)


# --- unpack ---


@pytest.mark.parametrize("member", ["__MACOSX/a/b.pdf", "x/.DS_Store", "Thumbs.db", "docs/._file.pdf"])
def test_junk_is_skipped(member):
    assert is_junk(member)


def test_real_files_are_not_junk():
    assert not is_junk("docs/manual.pdf")


@pytest.mark.parametrize("member", ["../evil.txt", "/etc/passwd", "a/../../b", "C:/x.txt"])
def test_zip_slip_is_refused(member):
    with pytest.raises(ValueError):
        safe_member_path(member)


def _zip_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_nested_zips_extract_in_place(tmp_path):
    inner = _zip_bytes({"Inner/doc.md": b"# Doc"})
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    (incoming / "outer.zip").write_bytes(
        _zip_bytes({"top.txt": b"hi", "sub/inner.zip": inner, "__MACOSX/._top.txt": b"junk"})
    )
    files = extract_all(incoming, tmp_path / "extracted")
    assert files == {"outer/top.txt": "outer", "outer/sub/inner/Inner/doc.md": "outer/sub/inner"}
    assert (tmp_path / "extracted/outer/sub/inner/Inner/doc.md").read_text() == "# Doc"
    assert not (tmp_path / "extracted/outer/sub/inner.zip").exists()
    # A rerun with the same zip skips extraction but reports the same files.
    assert extract_all(incoming, tmp_path / "extracted") == files


# --- extract ---


def test_front_matter_is_parsed_and_removed():
    text = '---\ntitle: "Log"\ndocument_date: 2023-06-08\nsource_files:\n  - "a.pdf"\n---\n# Log\nbody'
    fm, body = parse_front_matter(text)
    assert fm == {"title": "Log", "document_date": "2023-06-08", "source_files": ["a.pdf"]}
    assert body == "# Log\nbody"


def test_no_front_matter():
    assert parse_front_matter("# Just a heading") == ({}, "# Just a heading")


def test_markdown_metadata_and_page_markers(tmp_path):
    p = tmp_path / "x.md"
    p.write_text(
        '---\ntitle: "EPD: Tile"\nrating_system: "Green Globes for New Construction (v2021)"\n'
        'green_globes_criterion: "5.2.1.2"\ndocument_date: "2015-11-13"\n---\n'
        "# EPD: Tile\n<!-- page 1 -->\none\n<!-- page 2 -->\ntwo\n<!-- page 3 -->\nthree\n"
    )
    ex = extract(p)
    assert ex["title"] == "EPD: Tile"
    assert (ex["date"], ex["date_source"]) == ("2015-11-13", "header")
    assert (ex["program"], ex["program_version"], ex["criterion"]) == ("NC", "2021", "5.2.1.2")
    assert ex["page_count"] == 3
    assert [t.strip() for t in ex["pages_text"]] == ["one", "two", "three"]


def test_unsupported_type_is_reported_not_raised(tmp_path):
    p = tmp_path / "drawing.dwg"
    p.write_bytes(b"\x00\x01")
    ex = extract(p)
    assert not ex["supported"] and ex["quality"] == "unsupported" and "unsupported" in ex["error"]


def test_quality_classification():
    assert classify_quality("", 5, ".pdf") == "scanned"
    assert classify_quality("x" * 200, 10, ".pdf") == "scanned"  # 20 chars per page
    assert classify_quality("| a | b |\n| 1 | 2 |\nnote", None, ".md") == "table_heavy"
    assert classify_quality("Plain paragraph text.", None, ".md") == "good"
    assert classify_quality("", None, ".md") == "empty"


def test_first_date_picks_earliest_in_text():
    assert first_date("Updated June 6, 2023; revised 2023-08-09") == "2023-06-06"
    assert first_date("no dates here") == ""


# --- dedup ---


def _doc(path, text, title="Doc", date="", sha=None, bundle_size=1):
    return {"path": path, "sha256": sha or path, "text": text, "title": title, "date": date,
            "rank_date": date, "bundle_size": bundle_size}


LONG = " ".join(f"word{i}" for i in range(400))


def test_exact_duplicates_keep_copy_from_largest_bundle():
    res = dedup.find_duplicates([
        _doc("area/a.md", LONG, sha="s1", bundle_size=5),
        _doc("all/a.md", LONG, sha="s1", bundle_size=25),
    ])
    assert res["all/a.md"]["is_canonical"] and not res["area/a.md"]["is_canonical"]
    assert res["area/a.md"]["dup_kind"] == "exact" and res["area/a.md"]["duplicate_of"] == "all/a.md"


def test_near_duplicate_versions_keep_newest():
    edited = LONG + " one extra closing sentence"
    res = dedup.find_duplicates([
        _doc("v1.md", LONG, title="Energy Guide", date="2022-01-01"),
        _doc("v2.md", edited, title="Energy Guide", date="2023-01-01"),
    ])
    assert res["v2.md"]["is_canonical"] and res["v1.md"]["dup_kind"] == "near"


def test_same_template_different_products_are_not_duplicates():
    template = " ".join(f"common{i}" for i in range(300))
    res = dedup.find_duplicates([
        _doc("a.md", template + " " + " ".join(f"a{i}" for i in range(60)), title="EPD: ProMar 200 Zero VOC"),
        _doc("b.md", template + " " + " ".join(f"b{i}" for i in range(60)), title="EPD: ProMar 400 Zero VOC"),
    ])
    assert all(r["is_canonical"] and not r["dup_kind"] for r in res.values())


def test_dated_series_is_flagged_but_kept():
    res = dedup.find_duplicates([
        _doc("feb.md", LONG, title="Monthly Update (February 7, 2023)", date="2023-02-07"),
        _doc("jun.md", " ".join(f"other{i}" for i in range(400)), title="Monthly Update (June 6, 2023)",
             date="2023-06-06"),
    ])
    assert res["feb.md"]["series_group"] == res["jun.md"]["series_group"] == "S01"
    assert all(r["is_canonical"] for r in res.values())


# --- tag ---


def test_validate_accepts_and_normalizes():
    raw = json.dumps({"program": "nc", "doc_type": "Project Evidence", "assessment_areas": ["Materials", "materials"],
                      "relevance": "4", "summary": "  An EPD\nfor tile. "})
    tags, err = tag.validate(raw)
    assert err == ""
    assert tags == {"program": "NC", "doc_type": "project evidence", "assessment_areas": ["materials"],
                    "relevance": 4, "summary": "An EPD for tile."}


@pytest.mark.parametrize("raw,needle", [
    ("not json", "not valid JSON"),
    ('{"program": "NC"}', "missing"),
    ('{"program": "LEED", "doc_type": "FAQ", "assessment_areas": [], "relevance": 3, "summary": "x"}', "program"),
    ('{"program": "NC", "doc_type": "FAQ", "assessment_areas": ["roofs"], "relevance": 3, "summary": "x"}', "areas"),
    ('{"program": "NC", "doc_type": "FAQ", "assessment_areas": [], "relevance": 9, "summary": "x"}', "between"),
])
def test_validate_rejects_bad_output(raw, needle):
    tags, err = tag.validate(raw)
    assert tags is None and needle in err


class _FakeClient:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def chat(self, **kwargs):
        self.calls += 1
        content = self.replies.pop(0)
        return type("R", (), {"message": type("M", (), {"content": content})()})()


GOOD = json.dumps({"program": "NC", "doc_type": "FAQ", "assessment_areas": [], "relevance": 3, "summary": "x"})


def test_tag_document_retries_once_then_succeeds():
    client = _FakeClient(["oops", GOOD])
    entry = tag.tag_document(client, "T", "t.md", "text", None, model="m")
    assert entry["status"] == "ok" and entry["attempts"] == 2 and client.calls == 2


def test_tag_document_marks_failure_after_two_bad_replies():
    client = _FakeClient(["oops", "still bad"])
    entry = tag.tag_document(client, "T", "t.md", "text", None, model="m")
    assert entry["status"] == "failed" and entry["tags"] is None and client.calls == 2


def test_cache_only_hits_same_model_and_prompt_version(tmp_path):
    cache = tag.TagCache(tmp_path / "tags.json")
    cache.put("abc", {"model": "m", "prompt_version": tag.PROMPT_VERSION, "status": "ok", "tags": {}, "error": ""})
    reloaded = tag.TagCache(tmp_path / "tags.json")
    assert reloaded.get("abc", "m") and not reloaded.get("abc", "other-model")


def test_text_sample_is_capped():
    text = "a" * 50_000
    assert len(tag.text_sample(text, None)) < tag.SAMPLE_HEAD_CHARS + tag.SAMPLE_MIDDLE_CHARS + 100


# --- organize ---


def test_sorted_name():
    assert organize.sorted_name("NC", "2021", "6.2.1", "Green Globes NC 2021 criteria 6.2.1: Volatile Organic Compounds",
                                ".md", "x") == "nc-2021-6.2.1-volatile-organic-compounds.md"
    assert organize.sorted_name("unknown", "", "", "", ".PDF", "Some File") == "some-file.pdf"
    assert organize.sorted_name("NC", "2021", "general", "Appendix A", ".md", "x") == "nc-2021-appendix-a.md"
