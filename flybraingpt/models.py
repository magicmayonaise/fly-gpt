"""Pydantic data contracts for FlyBrainGPT.

- ``JatsRecord``: one parsed JATS article (output of ``parse_jats``).
- ``CorpusRow``: one row of ``corpus.parquet`` (output of ``build_corpus.py``).
- ``CorpusManifestRow`` / ``GreyDropRow`` / ``NoBodyDropRow``: rows of the
  committed CSV manifests, validated with ``load_manifest``.
- ``NcbiSettings``: NCBI E-utilities config from ``NCBI_*`` env vars (and an
  optional ``.env`` file passed explicitly).
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Annotated, Any, Self, TypeVar

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    NonNegativeInt,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

# ASCII digits only: \d and str.isdigit() also accept e.g. Arabic-Indic digits.
_PMCID_BODY = r"PMC[0-9]+"
# Directory indicator "10.", a registrant code that may be subdivided (10.1000.10),
# then "/" and a non-empty suffix.
_DOI_BODY = r"10\.[0-9]+(?:\.[0-9]+)*/\S+"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)")


def _to_pmcid(value: Any) -> str:
    """'8139827', 'pmc8139827', 8139827 -> 'PMC8139827'.

    Anything else passes through unchanged so the pattern check can reject it.
    """
    text = str(value).strip().upper()
    return f"PMC{text}" if text.isascii() and text.isdigit() else text


def _to_doi(value: Any) -> str:
    """'https://doi.org/10.7554/eLife.1', 'DOI: 10.7554/eLife.1' -> '10.7554/elife.1'.

    DOIs never contain whitespace, so line breaks from XML pretty-printing are removed.
    """
    text = "".join(str(value).split()).lower()
    return _DOI_PREFIX_RE.sub("", text)


def _empty_to_none(value: Any) -> Any:
    return None if value is None or str(value).strip() == "" else value


PMCID = Annotated[str, BeforeValidator(_to_pmcid), Field(pattern=rf"^{_PMCID_BODY}$")]
"""Required PMC ID, normalised to ``PMC<digits>``."""

PMCIDOrEmpty = Annotated[str, BeforeValidator(_to_pmcid), Field(pattern=rf"^(?:{_PMCID_BODY})?$")]
"""PMC ID, or ``""`` when the source has none."""

DOI = Annotated[str, BeforeValidator(_to_doi), Field(pattern=rf"^{_DOI_BODY}$")]
"""Required DOI, lowercased and stripped."""

DOIOrEmpty = Annotated[str, BeforeValidator(_to_doi), Field(pattern=rf"^(?:{_DOI_BODY})?$")]
"""DOI, or ``""`` when the source has none."""

SHA256 = Annotated[str, Field(pattern=_SHA256_RE.pattern)]
"""Lowercase hex SHA-256 digest."""


class _Record(BaseModel):
    """Immutable and strict about unknown fields: typos fail loudly."""

    model_config = ConfigDict(frozen=True, extra="forbid")


# --- Parsed articles and corpus rows ----------------------------------------


class JatsRecord(_Record):
    """One article parsed from PMC JATS XML."""

    pmcid: PMCIDOrEmpty
    doi: DOIOrEmpty = ""
    title: str = ""
    abstract: str = ""
    body: str = ""
    source_path: str

    @property
    def has_body(self) -> bool:
        """True when the article has non-empty ``<body>`` text.

        A plain property, not a computed_field, so ``model_dump()`` output
        validates back into a ``JatsRecord`` despite ``extra="forbid"``.
        """
        return bool(self.body)


class CorpusRow(_Record):
    """One row of ``corpus.parquet``. Field order is the parquet column order."""

    pmcid: PMCID
    doi: DOIOrEmpty = ""
    title: str = ""
    abstract: str = ""
    body: str = ""
    has_body: bool = False
    sha256: str = ""
    missing_xml: bool = False

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.has_body != bool(self.body):
            raise ValueError("has_body must be True exactly when body is non-empty")
        if self.missing_xml:
            if any((self.doi, self.title, self.abstract, self.body, self.sha256)):
                raise ValueError("a missing_xml row must not carry content or a sha256")
        elif not _SHA256_RE.fullmatch(self.sha256):
            raise ValueError("a row with XML needs a 64-char lowercase hex sha256")
        return self

    @classmethod
    def from_record(cls, rec: JatsRecord, *, sha256: str, fallback_pmcid: str = "") -> Self:
        """Build a row from a parsed record. ``fallback_pmcid`` covers XML with no PMC ID."""
        return cls(
            pmcid=rec.pmcid or fallback_pmcid,
            doi=rec.doi,
            title=rec.title,
            abstract=rec.abstract,
            body=rec.body,
            has_body=rec.has_body,
            sha256=sha256,
            missing_xml=False,
        )

    @classmethod
    def missing(cls, pmcid: str) -> Self:
        """Placeholder row for a PMCID whose XML file is not on disk."""
        return cls(pmcid=pmcid, missing_xml=True)


# --- Committed CSV manifests -------------------------------------------------


class CorpusManifestRow(_Record):
    """``manifests/corpus_v0.csv``."""

    pmcid: PMCID
    doi: DOI
    oa: bool
    has_body: bool
    sha256: SHA256
    bytes: NonNegativeInt
    title: str


class GreyDropRow(_Record):
    """``manifests/dropped_grey.csv``: non-fly papers to hard-drop by DOI."""

    doi: DOI
    title: str
    year: int = Field(ge=1900, le=2100)
    reason: str
    pmcid: Annotated[PMCID | None, BeforeValidator(_empty_to_none)] = None


class NoBodyDropRow(_Record):
    """``manifests/dropped_nobody_efetch.csv``: body-less EFetch files to hard-drop."""

    pmcid: PMCID
    bytes: NonNegativeInt
    sha256: SHA256
    in_oa: bool
    has_body: bool
    source: str


M = TypeVar("M", bound=BaseModel)


def load_manifest(path: Path, model: type[M]) -> list[M]:
    """Read a CSV manifest and validate every row, naming the file and line on failure."""
    rows: list[M] = []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            try:
                rows.append(model.model_validate(raw))
            except ValidationError as err:
                raise ValueError(f"{path.name} line {reader.line_num}: {err}") from err
    return rows


# --- Runtime settings --------------------------------------------------------


class NcbiSettings(BaseSettings):
    """NCBI E-utilities config from ``NCBI_EMAIL``, ``NCBI_API_KEY``, ``NCBI_TOOL``
    and ``NCBI_SLEEP_S``.

    No ``.env`` is read by default, so a stray file in the working directory can
    never inject someone else's key. Pass one explicitly with
    ``NcbiSettings(_env_file=path)``; ``build_corpus.py`` uses the repo-root ``.env``.
    Real environment variables always win over the file. Empty values are ignored.
    """

    model_config = SettingsConfigDict(
        env_prefix="NCBI_",
        env_file=None,
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        frozen=True,
    )

    email: str = "dlandayan@ucmerced.edu"
    api_key: SecretStr | None = None
    tool: str = "flybraingpt"
    sleep_s: float = Field(default=0.35, ge=0, description="Pause between EFetch calls")

    @field_validator("api_key", mode="before")
    @classmethod
    def _blank_key_is_none(cls, value: Any) -> Any:
        return _empty_to_none(value)
