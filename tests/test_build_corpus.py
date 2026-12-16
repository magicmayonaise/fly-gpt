"""build() end to end on local XML only: no network."""

import importlib.util
import shutil
from pathlib import Path

import pandas as pd
import pytest

from flybraingpt.models import CorpusRow, NcbiSettings

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "PMC8139827.xml"

_spec = importlib.util.spec_from_file_location("build_corpus", ROOT / "scripts" / "build_corpus.py")
assert _spec and _spec.loader
build_corpus = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_corpus)

COLUMNS = list(CorpusRow.model_fields)


def _run(tmp_path: Path, pmcids: list[str], **kwargs) -> pd.DataFrame:
    xml_dir = tmp_path / "xml"
    xml_dir.mkdir()
    return _run_in(tmp_path, xml_dir, pmcids, **kwargs)


def _run_in(tmp_path: Path, xml_dir: Path, pmcids: list[str], **kwargs) -> pd.DataFrame:
    ids = tmp_path / "ids.txt"
    ids.write_text("# test\n" + "\n".join(pmcids) + "\n", encoding="utf-8")
    shutil.copy(FIXTURE, xml_dir / FIXTURE.name)
    out = tmp_path / "corpus.parquet"
    df = build_corpus.build(
        ids, xml_dir, out, fetch=False, settings=NcbiSettings(sleep_s=0), **kwargs
    )
    assert out.exists()
    return df


def test_build_writes_validated_rows_in_schema_order(tmp_path):
    df = _run(tmp_path, ["PMC8139827", "PMC1"], drop_no_body=False)
    assert list(df.columns) == COLUMNS
    by_id = df.set_index("pmcid")
    assert bool(by_id.loc["PMC8139827", "has_body"]) is True
    assert len(by_id.loc["PMC8139827", "sha256"]) == 64
    assert bool(by_id.loc["PMC1", "missing_xml"]) is True
    for rec in df.to_dict("records"):
        CorpusRow.model_validate(rec)


def test_build_drops_rows_without_body(tmp_path):
    df = _run(tmp_path, ["PMC8139827", "PMC1"], drop_no_body=True)
    assert df["pmcid"].tolist() == ["PMC8139827"]


def test_build_with_every_id_dropped_still_writes_schema(tmp_path):
    df = _run(tmp_path, ["PMC8139827"], drop_no_body=True, dropped_pmcids={"PMC8139827"})
    assert df.empty
    assert list(df.columns) == COLUMNS


# --- Parquet schema ---------------------------------------------------------

EXPECTED_SCHEMA = {
    "pmcid": "large_string",
    "doi": "large_string",
    "title": "large_string",
    "abstract": "large_string",
    "body": "large_string",
    "has_body": "bool",
    "sha256": "large_string",
    "missing_xml": "bool",
}


def _parquet_types(path: Path) -> dict[str, str]:
    import pyarrow.parquet as pq

    return {f.name: str(f.type) for f in pq.read_schema(path)}


def test_parquet_schema_is_typed(tmp_path):
    _run(tmp_path, ["PMC8139827"], drop_no_body=True)
    assert _parquet_types(tmp_path / "corpus.parquet") == EXPECTED_SCHEMA


def test_empty_parquet_keeps_typed_schema(tmp_path):
    _run(tmp_path, ["PMC8139827"], drop_no_body=True, dropped_pmcids={"PMC8139827"})
    assert _parquet_types(tmp_path / "corpus.parquet") == EXPECTED_SCHEMA


# --- Bad input does not abort a long run -----------------------------------

BAD_JATS = """<?xml version="1.0"?>
<article><front><article-meta>
  <article-id pub-id-type="pmc">PMCabc</article-id>
  <title-group><article-title>Broken</article-title></title-group>
</article-meta></front><body><p>text</p></body></article>
"""


def test_invalid_xml_ids_are_skipped_not_fatal(tmp_path, capsys):
    xml_dir = tmp_path / "xml"
    xml_dir.mkdir()
    (xml_dir / "PMC2.xml").write_text(BAD_JATS, encoding="utf-8")
    df = _run_in(tmp_path, xml_dir, ["PMC2", "PMC8139827"], drop_no_body=False)
    assert df["pmcid"].tolist() == ["PMC8139827"]
    assert "INVALID PMC2" in capsys.readouterr().out


def test_grey_doi_is_skipped_case_insensitively(tmp_path):
    from flybraingpt.jats import parse_jats

    doi = parse_jats(FIXTURE).doi
    df = _run(tmp_path, ["PMC8139827"], drop_no_body=False, dropped_dois={doi.upper()})
    assert df.empty


# --- EFetch request -----------------------------------------------------------


class _FakeResponse:
    content = b"<pmc-articleset><article/></pmc-articleset>"

    def raise_for_status(self) -> None:
        pass


class _FakeSession:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict]] = []

    def get(self, url, **kwargs):
        self.calls.append(("GET", url, kwargs))
        return _FakeResponse()

    def post(self, url, **kwargs):
        self.calls.append(("POST", url, kwargs))
        return _FakeResponse()


def test_efetch_sends_api_key_in_post_body_not_url(tmp_path):
    session = _FakeSession()
    settings = NcbiSettings(api_key="super-secret-value", email="a@example.org")
    build_corpus.efetch_jats("123", tmp_path / "PMC123.xml", session, settings)
    [(method, url, kwargs)] = session.calls
    assert method == "POST"
    assert "super-secret-value" not in url
    assert "params" not in kwargs
    assert kwargs["data"]["api_key"] == "super-secret-value"
    assert kwargs["data"]["id"] == "123"
    assert kwargs["data"]["email"] == "a@example.org"
    assert (tmp_path / "PMC123.xml").exists()


def test_efetch_without_api_key_sends_none(tmp_path):
    session = _FakeSession()
    build_corpus.efetch_jats("123", tmp_path / "PMC123.xml", session, NcbiSettings())
    assert "api_key" not in session.calls[0][2]["data"]


# --- CLI ----------------------------------------------------------------------


def _main_settings(monkeypatch, argv: list[str]) -> NcbiSettings:
    seen = {}

    def fake_build(*args, settings, **kwargs):
        seen["settings"] = settings
        return pd.DataFrame(columns=COLUMNS)

    monkeypatch.setattr(build_corpus, "build", fake_build)
    monkeypatch.setattr(
        "sys.argv", ["build_corpus.py", "--pmcids", "i", "--xml-dir", "x", "--out", "o", *argv]
    )
    build_corpus.main()
    return seen["settings"]


def test_cli_sleep_flag_beats_env(monkeypatch):
    monkeypatch.setenv("NCBI_SLEEP_S", "5")
    assert _main_settings(monkeypatch, ["--sleep", "0"]).sleep_s == 0


def test_cli_uses_env_sleep_by_default(monkeypatch):
    monkeypatch.setenv("NCBI_SLEEP_S", "1.5")
    assert _main_settings(monkeypatch, []).sleep_s == 1.5


def test_cli_reports_bad_settings_without_traceback(monkeypatch, capsys):
    monkeypatch.setenv("NCBI_SLEEP_S", "fast")
    with pytest.raises(SystemExit) as exc:
        _main_settings(monkeypatch, [])
    assert exc.value.code == 2
    assert "invalid NCBI settings" in capsys.readouterr().err
