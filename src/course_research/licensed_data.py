"""Read an independently authorised SPX snapshot without implicit network access."""
import csv
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

import exchange_calendars as xc
import numpy as np
import pandas as pd

SCOPE = "spx_term_structure_educational_ml"
COLUMNS = ("spx", "vix9d", "vix", "vix3m", "vix6m", "vix1y")
MAX_CSV_BYTES = 12 * 1024 * 1024
REQUIRED = {
    "schema_version", "scope", "permission_reference", "source", "file",
    "sha256", "market_start", "market_end",
}
OPTIONAL = {"url", "snapshot_published_at_utc"}
DIRECT_VENDOR_DOMAINS = ("stlouisfed.org", "cboe.com", "cboe.net", "tiingo.com")


def _iso_day(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value) is None:
        raise ValueError(f"Expected an ISO market day, YYYY-MM-DD: {value!r}")
    return date.fromisoformat(value)


def _institution_url(value):
    if not isinstance(value, str) or not value or any(c.isspace() for c in value) or "\\" in value:
        raise ValueError("Licensed snapshot URL must be a stable HTTPS address")
    url = urlsplit(value)
    host = (url.hostname or "").rstrip(".")
    if (
        url.scheme != "https"
        or not re.fullmatch(r"[a-z0-9-]+(?:\.[a-z0-9-]+)+", host)
        or url.port not in (None, 443)
        or url.username is not None
        or url.password is not None
        or any(c in value for c in "?#")
        or not url.path
    ):
        raise ValueError("Use a stable HTTPS institutional URL without credentials, query or fragment")
    if any(host == domain or host.endswith(f".{domain}") for domain in DIRECT_VENDOR_DOMAINS):
        raise ValueError("Direct FRED, Cboe and Tiingo downloads are excluded from this runner")
    return value


def _read_manifest(path):
    payload = path.read_bytes()
    specification = json.loads(payload)
    if not isinstance(specification, dict) or not REQUIRED <= specification.keys() <= REQUIRED | OPTIONAL:
        raise ValueError("Licensed snapshot manifest has missing or unknown fields")
    if type(specification["schema_version"]) is not int or specification["schema_version"] != 1:
        raise ValueError("Unknown licensed snapshot schema version")
    if specification["scope"] != SCOPE:
        raise ValueError(f"Licensed snapshot must declare permission scope {SCOPE}")
    for key in ("source", "permission_reference"):
        if not isinstance(specification[key], str) or not specification[key].strip():
            raise ValueError(f"Licensed snapshot requires non-empty {key}")
    basename = specification["file"]
    if not isinstance(basename, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_. -]*\.csv", basename):
        raise ValueError("Licensed CSV must be a simple filename beside the manifest")
    fingerprint = specification["sha256"]
    if not isinstance(fingerprint, str) or re.fullmatch(r"[0-9a-f]{64}", fingerprint) is None:
        raise ValueError("Licensed snapshot requires the exact lowercase SHA256")
    start = _iso_day(specification["market_start"])
    end = _iso_day(specification["market_end"])
    if start > end:
        raise ValueError("Licensed snapshot's market range is reversed")
    timestamp = specification.get("snapshot_published_at_utc")
    if timestamp is not None:
        if not isinstance(timestamp, str) or "T" not in timestamp:
            raise ValueError("Snapshot publication timestamp must be ISO datetime in UTC or null")
        parsed = datetime.fromisoformat(timestamp)
        if parsed.utcoffset() != timedelta(0) or parsed.date() < end:
            raise ValueError("Snapshot publication timestamp must be in UTC and on/after the last market date")
    if "url" in specification:
        _institution_url(specification["url"])
    return specification, start, end, sha256(payload).hexdigest()


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        raise ValueError("Licensed snapshot URL redirected. Record its stable approved address instead")


def _download(url):
    try:
        with build_opener(_NoRedirect()).open(url, timeout=30) as response:
            return response.read(MAX_CSV_BYTES + 1)
    except (URLError, TimeoutError) as error:
        raise OSError("Licensed institutional snapshot could not be downloaded") from error


def _read_file(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Licensed snapshot must be an ordinary local CSV file")
    with path.open("rb") as stream:
        return stream.read(MAX_CSV_BYTES + 1)


def _read_prices(payload, expected_hash, start, end):
    if len(payload) > MAX_CSV_BYTES:
        raise ValueError("Licensed snapshot exceeds 12 MiB")
    if sha256(payload).hexdigest() != expected_hash:
        raise ValueError("Licensed snapshot SHA256 differs from its manifest")
    reader = csv.reader(StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
    if next(reader, None) != ["date", *COLUMNS]:
        raise ValueError("Licensed snapshot CSV header must be date," + ",".join(COLUMNS))
    dates, values = [], []
    for row_number, row in enumerate(reader, 2):
        if len(row) != 1 + len(COLUMNS):
            raise ValueError(f"Incomplete or overlong row {row_number} of licensed CSV")
        dates.append(_iso_day(row[0]))
        numeric_row = []
        for column, value in zip(COLUMNS, row[1:]):
            try:
                number = float(value) if value.strip() else np.nan
            except ValueError as error:
                raise ValueError(f"Nonnumeric value in licensed snapshot row {row_number}, column {column}") from error
            if (value.strip() or column == "spx") and not (np.isfinite(number) and number > 0):
                raise ValueError(f"Invalid value in licensed snapshot row {row_number}, column {column}")
            numeric_row.append(number)
        values.append(numeric_row)
    if not dates or dates[0] != start or dates[-1] != end:
        raise ValueError("Licensed snapshot dates differ from its declared market range")
    index = pd.DatetimeIndex(dates, name="date")
    if not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("Licensed snapshot market dates must be unique and ascending")
    calendar = xc.get_calendar("XNYS", start=start - timedelta(days=7), end=end + timedelta(days=7))
    sessions = calendar.sessions_in_range(start, end)
    if not index.equals(sessions):
        raise ValueError("Licensed snapshot must include every XNYS session once, including sessions with absent curve points")
    return pd.DataFrame(values, index=index, columns=COLUMNS, dtype=float)


def _publish(payload, path):
    with NamedTemporaryFile(prefix=".snapshot-", dir=path.parent) as staged:
        staged.write(payload)
        staged.flush()
        os.fsync(staged.fileno())
        try:
            os.link(staged.name, path)
        except FileExistsError:
            if _read_file(path) != payload:
                raise ValueError("A different licensed snapshot was published concurrently") from None
            return False
    return True


def load_licensed(manifest: Path, end: str, acquire: bool = False) -> tuple[pd.DataFrame, dict]:
    """Return local-authorised prices and a calendar audit on the requested prefix.

    The receipt documents the permissions supplied by the institution. It does
    not independently establish those rights. Literal blanks in the volatility
    columns are preserved on the fixed calendar. Dates identify sessions, not
    the time at which a model could access a closing observation.
    """
    if not isinstance(acquire, bool):
        raise TypeError("acquire must be a boolean")
    manifest = Path(manifest)
    specification, market_start, market_end, manifest_hash = _read_manifest(manifest)
    stop = _iso_day(end)
    if not market_start <= stop <= market_end:
        raise ValueError("Requested evaluation cutoff falls outside the declared market range")
    path = manifest.parent / specification["file"]
    received_at = None
    if path.exists() or path.is_symlink():
        payload = _read_file(path)
    elif acquire and "url" in specification:
        payload = _download(specification["url"])
        received_at = datetime.now(timezone.utc).isoformat()
    else:
        raise FileNotFoundError("Licensed CSV absent. Supply the approved file beside its manifest or explicitly enable an authorised institutional download")
    prices = _read_prices(payload, specification["sha256"], market_start, market_end)
    published = _publish(payload, path) if received_at else False
    prefix = prices.loc[:end].copy()
    audit = {
        "scope": SCOPE,
        "source": specification["source"],
        "permission_reference": specification["permission_reference"],
        "sha256": specification["sha256"],
        "manifest_sha256": manifest_hash,
        "market_start": market_start.isoformat(),
        "market_end": market_end.isoformat(),
        "start": prefix.index[0].date().isoformat(),
        "end": prefix.index[-1].date().isoformat(),
        "sessions": len(prefix),
        "missing": {column: int(prefix[column].isna().sum()) for column in COLUMNS},
        "calendar": "XNYS",
        "units": {"spx": "index points", "volatility": "annualized volatility percentage points"},
        "snapshot_published_at_utc": specification.get("snapshot_published_at_utc"),
        "download_received_at_utc": received_at,
        "download_published": published,
        "historical_availability_confirmed": False,
    }
    return prefix, audit
