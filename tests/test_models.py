"""Pydantic data contracts: records, corpus rows, manifests, NCBI settings. No network."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from flybraingpt.models import (
    CorpusManifestRow,
    CorpusRow,
    GreyDropRow,
    JatsRecord,
    NcbiSettings,
    NoBodyDropRow,
    load_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "manifests"
SHA = "a" * 64


# --- JatsRecord -------------------------------------------------------------


def _record(**overrides) -> JatsRecord:
    data = {
        "pmcid": "PMC8139827",
        "doi": "10.7554/eLife.66286",
        "title": "Thirst",
        "abstract": "Drosophila",
        "body": "text",
        "source_path": "x.xml",
    }
    data.update(overrides)
    return JatsRecord(**data)


@pytest.mark.parametrize("raw", ["PMC8139827", "pmc8139827", " 8139827 ", 8139827])
def test_pmcid_is_normalised(raw):
    assert _record(pmcid=raw).pmcid == "PMC8139827"


@pytest.mark.parametrize("raw", ["PMCabc", "12-34", "PMC", "PMC 123", "\u0661\u0662\u0663"])
def test_bad_pmcid_is_rejected(raw):
    with pytest.raises(ValidationError):
        _record(pmcid=raw)


def test_doi_is_lowercased_and_stripped():
    assert _record(doi="  10.7554/eLife.66286 ").doi == "10.7554/elife.66286"


@pytest.mark.parametrize(
    "raw",
    [
        "https://doi.org/10.7554/eLife.66286",
        "http://dx.doi.org/10.7554/eLife.66286",
        "doi:10.7554/eLife.66286",
        "DOI: 10.7554/eLife.66286",
        "10.7554/\n  eLife.66286",
    ],
)
def test_doi_prefixes_and_inner_whitespace_are_removed(raw):
    assert _record(doi=raw).doi == "10.7554/elife.66286"


def test_doi_with_subdivided_prefix_is_accepted():
    assert _record(doi="10.1000.10/ABC").doi == "10.1000.10/abc"


@pytest.mark.parametrize("raw", ["not-a-doi", "11.1234/x", "10./x", "10.1234"])
def test_bad_doi_is_rejected(raw):
    with pytest.raises(ValidationError):
        _record(doi=raw)


def test_missing_ids_are_allowed_as_empty_strings():
    rec = _record(pmcid="", doi="")
    assert rec.pmcid == ""
    assert rec.doi == ""


def test_has_body_is_derived_from_body():
    assert _record(body="text").has_body is True
    assert _record(body="").has_body is False


def test_record_round_trips_through_dump_and_json():
    rec = _record()
    assert JatsRecord.model_validate(rec.model_dump()) == rec
    assert JatsRecord.model_validate_json(rec.model_dump_json()) == rec


def test_record_is_immutable_and_rejects_unknown_fields():
    rec = _record()
    with pytest.raises(ValidationError):
        rec.title = "changed"
    with pytest.raises(ValidationError):
        _record(surprise="field")


# --- CorpusRow --------------------------------------------------------------


def test_corpus_row_from_record_drops_source_path_and_keeps_column_order():
    row = CorpusRow.from_record(_record(), sha256=SHA)
    assert list(row.model_dump()) == [
        "pmcid",
        "doi",
        "title",
        "abstract",
        "body",
        "has_body",
        "sha256",
        "missing_xml",
    ]
    assert row.missing_xml is False
    assert row.has_body is True


def test_corpus_row_from_record_falls_back_to_requested_pmcid():
    row = CorpusRow.from_record(_record(pmcid=""), sha256=SHA, fallback_pmcid="PMC1")
    assert row.pmcid == "PMC1"


def test_corpus_row_missing_placeholder():
    row = CorpusRow.missing("8139827")
    assert row.pmcid == "PMC8139827"
    assert row.missing_xml is True
    assert row.has_body is False
    assert row.sha256 == ""


def test_corpus_row_requires_a_pmcid():
    with pytest.raises(ValidationError):
        CorpusRow.from_record(_record(pmcid=""), sha256=SHA)


def test_present_row_needs_a_real_sha256():
    with pytest.raises(ValidationError):
        CorpusRow.from_record(_record(), sha256="")
    with pytest.raises(ValidationError):
        CorpusRow.from_record(_record(), sha256="z" * 64)


@pytest.mark.parametrize(
    "content",
    [
        {"doi": "10.1234/x"},
        {"title": "t"},
        {"abstract": "a"},
        {"body": "b", "has_body": True},
        {"sha256": SHA},
    ],
)
def test_missing_row_cannot_carry_content(content):
    with pytest.raises(ValidationError, match="missing_xml row"):
        CorpusRow(pmcid="PMC1", missing_xml=True, **content)


@pytest.mark.parametrize(("body", "has_body"), [("", True), ("text", False)])
def test_has_body_must_match_body(body, has_body):
    with pytest.raises(ValidationError, match="has_body"):
        CorpusRow(pmcid="PMC1", body=body, has_body=has_body, sha256=SHA)


def test_corpus_row_round_trips():
    row = CorpusRow.from_record(_record(), sha256=SHA)
    assert CorpusRow.model_validate(row.model_dump()) == row


# --- Committed manifests are valid -----------------------------------------


def test_corpus_manifest_rows_validate():
    rows = load_manifest(MANIFESTS / "corpus_v0.csv", CorpusManifestRow)
    assert len(rows) == 246
    assert all(r.oa for r in rows)
    assert sum(r.has_body for r in rows) == 245


def test_grey_manifest_rows_validate():
    rows = load_manifest(MANIFESTS / "dropped_grey.csv", GreyDropRow)
    assert len(rows) == 4
    assert sum(r.pmcid is None for r in rows) == 3


def test_nobody_manifest_rows_validate():
    rows = load_manifest(MANIFESTS / "dropped_nobody_efetch.csv", NoBodyDropRow)
    assert len(rows) == 25
    assert not any(r.has_body for r in rows)


def test_load_manifest_reports_the_bad_line(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text(
        "doi,title,year,reason,pmcid\n10.1234/ok,T,2020,r,\nnot-a-doi,T,2020,r,\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"bad\.csv line 3"):
        load_manifest(bad, GreyDropRow)


# --- NcbiSettings -----------------------------------------------------------


def test_ncbi_settings_read_env_and_hide_the_api_key(monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", "someone@example.org")
    monkeypatch.setenv("NCBI_API_KEY", "super-secret-value")
    s = NcbiSettings()
    assert s.email == "someone@example.org"
    assert s.api_key is not None
    assert s.api_key.get_secret_value() == "super-secret-value"
    assert "super-secret-value" not in repr(s)
    assert "super-secret-value" not in str(s.model_dump())


def test_ncbi_settings_api_key_is_optional(monkeypatch):
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    assert NcbiSettings().api_key is None


def test_ncbi_settings_blank_api_key_is_none(monkeypatch):
    monkeypatch.setenv("NCBI_API_KEY", "  ")
    assert NcbiSettings().api_key is None


def test_ncbi_settings_blank_sleep_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("NCBI_SLEEP_S", "")
    assert NcbiSettings().sleep_s == 0.35


def test_ncbi_settings_read_an_explicit_env_file(tmp_path):
    env = tmp_path / "custom.env"
    env.write_text("NCBI_EMAIL=file@example.org\nNCBI_SLEEP_S=0.5\n", encoding="utf-8")
    s = NcbiSettings(_env_file=env)
    assert (s.email, s.sleep_s) == ("file@example.org", 0.5)


def test_ncbi_settings_ignore_a_stray_env_in_the_working_directory(tmp_path):
    # conftest chdirs into tmp_path; a .env from some other project must not leak in
    (tmp_path / ".env").write_text("NCBI_API_KEY=someone-elses-key\n", encoding="utf-8")
    assert NcbiSettings().api_key is None


def test_ncbi_settings_reject_impossible_rate(monkeypatch):
    monkeypatch.setenv("NCBI_SLEEP_S", "-1")
    with pytest.raises(ValidationError):
        NcbiSettings()
