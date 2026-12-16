"""Build corpus.parquet from a PMCID list via NCBI EFetch (JATS XML, not PDF)."""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import requests
from pydantic import ValidationError

# Allow `python scripts/build_corpus.py` without install
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flybraingpt.drops import filter_pmcids, load_doi_set, load_pmcid_set  # noqa: E402
from flybraingpt.jats import looks_like_jats, parse_jats  # noqa: E402
from flybraingpt.models import CorpusRow, NcbiSettings  # noqa: E402

EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

_ARROW_TYPES: dict[object, pa.DataType] = {str: pa.large_string(), bool: pa.bool_()}
# Typed parquet schema derived from CorpusRow, so even an empty corpus keeps real
# column types instead of Arrow `null`.
CORPUS_SCHEMA = pa.schema(
    [(name, _ARROW_TYPES[field.annotation]) for name, field in CorpusRow.model_fields.items()]
)


def load_pmcids(path: Path) -> list[str]:
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        num = line.upper().replace("PMC", "")
        if not num.isdigit():
            raise ValueError(f"not a PMCID: {line!r}")
        ids.append(num)
    return ids


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def efetch_jats(
    pmcid_num: str, dest: Path, session: requests.Session, settings: NcbiSettings
) -> None:
    params = {
        "db": "pmc",
        "id": pmcid_num,
        "retmode": "xml",
        "tool": settings.tool,
        "email": settings.email,
    }
    if settings.api_key is not None:
        params["api_key"] = settings.api_key.get_secret_value()
    # POST keeps the API key out of the URL, which requests echoes into
    # HTTPError / ConnectionError messages and urllib3 debug logs.
    r = session.post(EFETCH, data=params, timeout=90)
    r.raise_for_status()
    if not looks_like_jats(r.content):
        raise ValueError(f"PMC{pmcid_num}: response is not JATS")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(r.content)


def build(
    pmcids_path: Path,
    xml_dir: Path,
    out_parquet: Path,
    fetch: bool,
    drop_no_body: bool,
    settings: NcbiSettings,
    dropped_pmcids: set[str] | None = None,
    dropped_dois: set[str] | None = None,
) -> pd.DataFrame:
    session = requests.Session()
    session.headers.update({"User-Agent": f"{settings.tool}/0.1 (mailto:{settings.email})"})
    rows: list[CorpusRow] = []
    ids = filter_pmcids(load_pmcids(pmcids_path), dropped_pmcids or set())
    ids = [i[3:] if i.startswith("PMC") else i for i in ids]
    dropped_dois = {d.lower() for d in (dropped_dois or set())}
    xml_dir.mkdir(parents=True, exist_ok=True)
    for i, num in enumerate(ids, 1):
        dest = xml_dir / f"PMC{num}.xml"
        if fetch and not dest.exists():
            efetch_jats(num, dest, session, settings)
            time.sleep(settings.sleep_s)
        if not dest.exists():
            rows.append(CorpusRow.missing(num))
            print(f"[{i}/{len(ids)}] MISSING PMC{num}", flush=True)
            continue
        try:
            rec = parse_jats(dest)
            if rec.doi and rec.doi in dropped_dois:
                print(f"[{i}/{len(ids)}] GREY-DOI skip {rec.pmcid} {rec.doi}", flush=True)
                continue
            row = CorpusRow.from_record(rec, sha256=sha256_file(dest), fallback_pmcid=f"PMC{num}")
        except ValidationError as err:
            # One malformed file must not abort a long fetch; it is cached on disk,
            # so a crash here would repeat on every rerun.
            print(f"[{i}/{len(ids)}] INVALID PMC{num}: {_summarise(err)}", flush=True)
            continue
        rows.append(row)
        status = "BODY" if row.has_body else "NO-BODY"
        print(f"[{i}/{len(ids)}] {status} {row.pmcid} {row.title[:50]}", flush=True)
    # Explicit columns keep the schema even when every ID was dropped.
    df = pd.DataFrame([r.model_dump() for r in rows], columns=list(CorpusRow.model_fields))
    if drop_no_body:
        # .loc + astype(bool): on an empty frame the column is object dtype, and
        # df[mask] would read it as a list of column labels and drop every column.
        df = df.loc[df["has_body"].astype(bool)].copy()
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_parquet, index=False, schema=CORPUS_SCHEMA)
    return df


def _summarise(err: ValidationError) -> str:
    """One line per field, without echoing whole input values."""
    return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'row'}: {e['msg']}" for e in err.errors())


def main() -> None:
    p = argparse.ArgumentParser(description="PMCID list → JATS → corpus.parquet")
    p.add_argument("--pmcids", type=Path, required=True)
    p.add_argument("--xml-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fetch", action="store_true", help="EFetch missing XML files")
    p.add_argument("--keep-empty-body", action="store_true")
    p.add_argument(
        "--sleep",
        type=float,
        default=None,
        help="Seconds between EFetch calls (default: NCBI_SLEEP_S or 0.35)",
    )
    p.add_argument(
        "--drop-pmcids",
        type=Path,
        default=ROOT / "manifests" / "dropped_nobody_efetch.csv",
        help="CSV/txt of PMCIDs to hard-drop (default: 25 body-less EFetch files)",
    )
    p.add_argument(
        "--drop-dois",
        type=Path,
        default=ROOT / "manifests" / "dropped_grey.csv",
        help="CSV of grey-list DOIs to hard-drop (mosquito/mammal/mouse/hypothalamic)",
    )
    args = p.parse_args()
    overrides = {} if args.sleep is None else {"sleep_s": args.sleep}
    try:
        settings = NcbiSettings(_env_file=ROOT / ".env", **overrides)
    except ValidationError as err:
        p.error(f"invalid NCBI settings: {_summarise(err)}")
    dropped_pmcids = load_pmcid_set(args.drop_pmcids) if args.drop_pmcids.exists() else set()
    dropped_dois = load_doi_set(args.drop_dois) if args.drop_dois.exists() else set()
    df = build(
        args.pmcids,
        args.xml_dir,
        args.out,
        fetch=args.fetch,
        drop_no_body=not args.keep_empty_body,
        settings=settings,
        dropped_pmcids=dropped_pmcids,
        dropped_dois=dropped_dois,
    )
    print(f"wrote {args.out} rows={len(df)} has_body={int(df['has_body'].sum()) if len(df) else 0}")


if __name__ == "__main__":
    main()
