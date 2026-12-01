# Lia Lammert

import io
import os
import re
import threading
import time
import requests
import astropy.units as u
import pandas as pd
from astropy.io import fits
from pyvo.dal.adhoc import DatalinkResults, SodaQuery
from pyvo.dal.exceptions import DALRateLimitError
from pyvo.dal.sia2 import SIA2Service
from requests.adapters import HTTPAdapter

PIXEL_SCALE_ARCSEC = 0.2


class SharedRateLimiter:
    """Thread-safe request pacer + shared 429 cooldown across worker threads."""

    def __init__(self, requests_per_sec: float = 2.0):
        self.min_interval = 1.0 / requests_per_sec
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self):
        with self._lock:
            now = time.monotonic()
            sleep_for = max(0.0, self._next_allowed - now)
            self._next_allowed = max(now, self._next_allowed) + self.min_interval
        if sleep_for > 0:
            time.sleep(sleep_for)

    def penalize(self, seconds: float):
        with self._lock:
            self._next_allowed = max(self._next_allowed, time.monotonic() + seconds)


def make_session(token_file: str, pool_size: int = 4) -> requests.Session:
    with open(os.path.expanduser(token_file)) as f:
        token = f.read().strip()
    s = requests.Session()
    s.headers["Authorization"] = f"Bearer {token}"
    del token
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    s.mount("https://", adapter)
    return s


def _retry_delay_seconds(exc: Exception, attempt: int) -> float:
    match = re.search(r"Retry after (\d+(?:\.\d+)?)\s*seconds", str(exc), re.IGNORECASE)
    if match:
        return float(match.group(1)) + 1.0
    return min(60.0, 2.0 ** attempt)


def prefetch_datalinks(
    s: requests.Session,
    sia_url: str,
    df: pd.DataFrame,
    bands: list[str],
) -> dict[tuple[int, int, str], DatalinkResults]:
    """Resolve SIAv2 + DatalinkResults once per unique (tract, patch, band)."""
    sia = SIA2Service(sia_url, session=s)
    dl_cache: dict[tuple[int, int, str], DatalinkResults] = {}

    for (tract, patch), group in df.groupby(["tract", "patch"]):
        tract_i, patch_i = int(tract), int(patch)
        ra_med = float(group["coord_ra"].median())
        dec_med = float(group["coord_dec"].median())

        tbl = sia.search(pos=(ra_med, dec_med, 0.0005), calib_level=3).to_table()
        for r in tbl:
            band = str(r["lsst_band"])
            if (
                str(r["dataproduct_subtype"]) == "lsst.deep_coadd"
                and int(r["lsst_tract"]) == tract_i
                and int(r["lsst_patch"]) == patch_i
                and band in bands
            ):
                dl_cache[(tract_i, patch_i, band)] = DatalinkResults.from_result_url(
                    str(r["access_url"]), session=s
                )
    return dl_cache


def fetch_soda_cutout_bytes(
    s: requests.Session,
    dl: DatalinkResults,
    ra: float,
    dec: float,
    radius_deg: float,
    limiter: SharedRateLimiter | None = None,
    max_retries: int = 5,
) -> bytes:
    """Mode A & B: Fetch a single SODA MaskedImage cutout with optional pacing and 429 retry."""
    service = dl.get_adhocservice_by_id("cutout-sync-maskedimage")
    for attempt in range(max_retries):
        if limiter is not None:
            limiter.wait()
        try:
            sq = SodaQuery.from_resource(dl, service, session=s)
            sq.circle = (ra * u.deg, dec * u.deg, radius_deg * u.deg)
            data = sq.execute_stream().read()
            sq.raise_if_error()
            return data
        except DALRateLimitError as exc:
            if attempt == max_retries - 1:
                raise
            wait_s = _retry_delay_seconds(exc, attempt)
            if limiter is not None:
                limiter.penalize(wait_s)
            print(f"[429 Rate Limit] Cooling down {wait_s:.1f}s (retry {attempt + 1}/{max_retries})...")
    raise RuntimeError("Unreachable")


def fetch_full_patch_hdul(s: requests.Session, dl: DatalinkResults) -> fits.HDUList:
    """Mode C: Download the entire deep_coadd patch FITS once (bypasses SODA rate limits)."""
    full_url = dl.getrecord(0).getdataurl()
    resp = s.get(full_url)
    resp.raise_for_status()
    return fits.open(io.BytesIO(resp.content), memmap=False)