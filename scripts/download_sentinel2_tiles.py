"""Download Sentinel-2 L2A pixel stacks for 25 x 25 km tiles of Estonia.

Adapted from the partner's ``scripts/download_pixel_stack_subregion2_pilot.py``
(https://github.com/LiisL/TreeSpecies): same evalscript, 14 output bands,
26 ten-day windows, 10 m grid in EPSG:3301. Each tile/date is saved as
``<out-dir>/<tile>/pixel_stack_<date>.tif`` (about 350 MB, ~9 GB per tile).

Differences from the original:

* several CDSE accounts: when one runs out of processing units
  (403 ``ACCESS_INSUFFICIENT_PROCESSING_UNITS``) the next one is used;
* retries on 5xx responses and dropped connections;
* files are written as ``.part`` and renamed when complete, so a rerun skips
  finished dates and redownloads interrupted ones.

Credentials are read from an env file (default: ``.env`` in the repo root,
see ``.env.example``) with numbered pairs ``CDSE_CLIENT_ID_1`` /
``CDSE_CLIENT_SECRET_1``, ``CDSE_CLIENT_ID_2`` / ``CDSE_CLIENT_SECRET_2``, ...

Uses only the standard library. Examples::

    python scripts/download_sentinel2_tiles.py --list
    python scripts/download_sentinel2_tiles.py --tiles t64 t60
    python scripts/download_sentinel2_tiles.py --tiles all --out-dir /gpfs/.../data/sentinel2_tiles
    python scripts/download_sentinel2_tiles.py --tiles estonia --out-dir /gpfs/.../data/sentinel2_tiles

``all`` is the 5 Subregion 2 tiles above. ``estonia`` is every other tile with labelled
stands (``scripts/estonia_tiles.csv``, built by ``make_estonia_tiles.py``), most stands
first, so whatever the quota allows covers as many labels as possible. Tiles are
downloaded one at a time; when every account is out of units the script stops, and a
rerun next month continues where it stopped.
"""

from __future__ import annotations

import argparse
import csv
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
)
PROCESS_URL = "https://sh.dataspace.copernicus.eu/api/v1/process"

# Most-forested tiles of the partner's Subregion 2 tiling grid (EPSG:3301),
# as listed by the partner. Key: "t" + forest share in percent.
TILES = {
    "t64": (511678.0, 6531098.0, 528234.0, 6556098.0),
    "t60": (486678.0, 6531098.0, 511678.0, 6556098.0),
    "t51": (486678.0, 6481098.0, 511678.0, 6506098.0),
    "t50": (511678.0, 6556098.0, 528234.0, 6581098.0),
    "t49_pilot": (486678.0, 6506098.0, 511678.0, 6531098.0),
}

# The rest of Estonia on the same grid, most labelled stands first.
# Built by scripts/make_estonia_tiles.py; selected with ``--tiles estonia``.
ESTONIA_TILES_CSV = REPO_ROOT / "scripts" / "estonia_tiles.csv"
GRID_ORIGIN = (486678.0, 6481098.0)
GRID_STEP = 25000.0
# Measured: a full 2500 x 2500 px tile with 26 dates costs about 4,550 PU.
PU_PER_PIXEL = 4550 / (2500 * 2500)

# The 26 ten-day windows the thesis models were trained on.
DATES = (
    "2025-01-31", "2025-02-10", "2025-02-20", "2025-03-02", "2025-03-12",
    "2025-04-01", "2025-04-11", "2025-04-21", "2025-05-01", "2025-05-11",
    "2025-05-21", "2025-05-31", "2025-06-10", "2025-06-20", "2025-06-30",
    "2025-07-10", "2025-07-20", "2025-07-30", "2025-08-09", "2025-08-19",
    "2025-08-29", "2025-09-08", "2025-09-18", "2025-09-28", "2025-10-08",
    "2025-10-18",
)  # fmt: skip

WINDOW_DAYS = 10
RESOLUTION = 10
TARGET_EPSG = 3301
MAX_ATTEMPTS = 5
BAND_NAMES = (
    "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12",
    "NDVI", "NDRE", "NDMI", "NBR",
)  # fmt: skip

# Identical to the partner's evalscript: pixels that are not vegetation,
# bare soil or water in the scene classification (SCL) become -9999.
EVALSCRIPT = """
//VERSION=3
function setup() {
  return {
    input: [{
      bands: ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12", "SCL", "dataMask"],
      units: ["REFLECTANCE", "REFLECTANCE", "REFLECTANCE", "REFLECTANCE", "REFLECTANCE",
              "REFLECTANCE", "REFLECTANCE", "REFLECTANCE", "REFLECTANCE", "REFLECTANCE",
              "DN", "DN"]
    }],
    output: {
      bands: 14,
      sampleType: "FLOAT32",
      nodataValue: -9999
    }
  };
}

function evaluatePixel(sample) {
  let good = sample.dataMask == 1 && (sample.SCL == 4 || sample.SCL == 5 || sample.SCL == 6);

  let ndvi = (sample.B08 - sample.B04) / (sample.B08 + sample.B04 + 1e-6);
  let ndre = (sample.B08 - sample.B05) / (sample.B08 + sample.B05 + 1e-6);
  let ndmi = (sample.B08 - sample.B11) / (sample.B08 + sample.B11 + 1e-6);
  let nbr  = (sample.B08 - sample.B12) / (sample.B08 + sample.B12 + 1e-6);

  if (good) {
    return [
      sample.B02, sample.B03, sample.B04, sample.B05, sample.B06, sample.B07,
      sample.B08, sample.B8A, sample.B11, sample.B12,
      ndvi, ndre, ndmi, nbr
    ];
  } else {
    return [
      -9999, -9999, -9999, -9999, -9999, -9999,
      -9999, -9999, -9999, -9999,
      -9999, -9999, -9999, -9999
    ];
  }
}
"""


class NoAccountsLeft(Exception):
    """Every configured account has run out of processing units."""


@dataclass
class Account:
    name: str
    client_id: str
    client_secret: str
    token: str | None = None
    token_expires: float = 0.0
    exhausted: bool = False
    refused: bool = False


def read_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def load_accounts(env_path: Path) -> list[Account]:
    """Read numbered credential pairs; environment variables override the file."""
    values = read_env_file(env_path)
    values.update({k: v for k, v in os.environ.items() if k.startswith("CDSE_CLIENT_")})

    accounts = []
    index = 1
    while f"CDSE_CLIENT_ID_{index}" in values:
        secret = values.get(f"CDSE_CLIENT_SECRET_{index}")
        if not secret:
            raise SystemExit(f"CDSE_CLIENT_SECRET_{index} is missing in {env_path}")
        accounts.append(Account(f"account {index}", values[f"CDSE_CLIENT_ID_{index}"], secret))
        index += 1
    # Also accept the single, unnumbered pair used by the partner's scripts.
    if not accounts and values.get("CDSE_CLIENT_ID") and values.get("CDSE_CLIENT_SECRET"):
        accounts.append(
            Account("account 1", values["CDSE_CLIENT_ID"], values["CDSE_CLIENT_SECRET"])
        )
    if not accounts:
        raise SystemExit(
            f"No CDSE credentials found in {env_path}. "
            "Copy .env.example to .env and fill in CDSE_CLIENT_ID_1 / CDSE_CLIENT_SECRET_1."
        )
    return accounts


def fetch_token(account: Account) -> str:
    """Return a valid access token, requesting a new one shortly before expiry."""
    if account.token and time.time() < account.token_expires - 60:
        return account.token
    body = urllib.parse.urlencode(
        {
            "grant_type": "client_credentials",
            "client_id": account.client_id,
            "client_secret": account.client_secret,
        }
    ).encode()
    request = urllib.request.Request(TOKEN_URL, data=body, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as error:
        raise SystemExit(
            f"Could not get a token for {account.name} ({error.code}): "
            f"{error.read().decode(errors='replace')[:500]}"
        ) from error
    account.token = payload["access_token"]
    account.token_expires = time.time() + payload.get("expires_in", 600)
    return account.token


def tile_size_px(bbox: tuple[float, float, float, float]) -> tuple[int, int]:
    minx, miny, maxx, maxy = bbox
    return round((maxx - minx) / RESOLUTION), round((maxy - miny) / RESOLUTION)


def date_window(date_str: str) -> tuple[str, str]:
    # Same window as the partner's script, so the pixels match the training data.
    start = datetime.strptime(date_str, "%Y-%m-%d")
    end = start + timedelta(days=WINDOW_DAYS)
    return start.strftime("%Y-%m-%dT00:00:00Z"), end.strftime("%Y-%m-%dT23:59:59Z")


def make_payload(bbox: tuple[float, float, float, float], date_str: str) -> bytes:
    width, height = tile_size_px(bbox)
    start_time, end_time = date_window(date_str)
    payload = {
        "input": {
            "bounds": {
                "bbox": list(bbox),
                "properties": {"crs": f"http://www.opengis.net/def/crs/EPSG/0/{TARGET_EPSG}"},
            },
            "data": [
                {
                    "type": "sentinel-2-l2a",
                    "dataFilter": {
                        "timeRange": {"from": start_time, "to": end_time},
                        "maxCloudCoverage": 30,
                        "mosaickingOrder": "leastCC",
                    },
                }
            ],
        },
        "output": {
            "width": width,
            "height": height,
            "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}],
        },
        "evalscript": EVALSCRIPT,
    }
    return json.dumps(payload).encode()


def request_tile(account: Account, payload: bytes, part_path: Path) -> None:
    """POST one Process API request and stream the TIFF into ``part_path``.

    HTTP and network errors propagate to the caller, which decides whether
    to retry, switch account or give up.
    """
    request = urllib.request.Request(
        PROCESS_URL,
        data=payload,
        method="POST",
        headers={
            "Authorization": f"Bearer {fetch_token(account)}",
            "Content-Type": "application/json",
            "Accept": "image/tiff",
        },
    )
    with urllib.request.urlopen(request, timeout=600) as response, part_path.open("wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)
    with part_path.open("rb") as written:
        if written.read(4) not in (b"II*\x00", b"MM\x00*"):
            raise RuntimeError(f"Response is not a TIFF: {part_path.read_bytes()[:300]!r}")


def download_date(accounts: list[Account], payload: bytes, date_str: str, out_tif: Path) -> None:
    """Download one Process API request to out_tif, switching accounts and retrying."""
    part_path = out_tif.with_suffix(".tif.part")
    attempt = 0
    while True:
        account = next((a for a in accounts if not a.exhausted), None)
        if account is None:
            raise NoAccountsLeft
        attempt += 1
        try:
            request_tile(account, payload, part_path)
            part_path.replace(out_tif)
            account.refused = False
            size_mb = out_tif.stat().st_size / 1e6
            print(f"  saved {out_tif.name} ({size_mb:.0f} MB, {account.name})", flush=True)
            return
        except urllib.error.HTTPError as error:
            body = error.read().decode(errors="replace")
            # CDSE also answers "Invalid or expired account" (COMMON_INSUFFICIENT_PERMISSIONS)
            # once the monthly units are gone. Try once with a fresh token, then move on.
            if (
                error.code == 403
                and "COMMON_INSUFFICIENT_PERMISSIONS" in body
                and not account.refused
            ):
                print(f"  {account.name}: 403 invalid or expired account, new token", flush=True)
                account.token = None
                account.refused = True
                continue
            if error.code == 403 and (
                "ACCESS_INSUFFICIENT_PROCESSING_UNITS" in body
                or ("COMMON_INSUFFICIENT_PERMISSIONS" in body and account.refused)
            ):
                print(f"  {account.name}: processing units used up, switching", flush=True)
                account.exhausted = True
                attempt = 0
                continue
            if error.code == 401:
                account.token = None
            elif error.code != 429 and error.code < 500:
                raise RuntimeError(f"Process API error {error.code}: {body[:500]}") from error
            reason = f"HTTP {error.code}"
        except (urllib.error.URLError, http.client.HTTPException, OSError) as error:
            reason = f"{type(error).__name__}: {error}"
        finally:
            if part_path.exists() and not out_tif.exists():
                part_path.unlink()

        if attempt >= MAX_ATTEMPTS:
            raise RuntimeError(f"Giving up on {date_str} after {attempt} attempts ({reason})")
        wait = 30 * attempt
        print(f"  {reason}, retry {attempt}/{MAX_ATTEMPTS - 1} in {wait}s", flush=True)
        time.sleep(wait)


def write_band_order(tile_dir: Path) -> None:
    with (tile_dir / "band_order.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["band_index", "band_name"])
        writer.writerows(enumerate(BAND_NAMES, start=1))


def read_estonia_tiles() -> dict[str, tuple[float, float, float, float]]:
    if not ESTONIA_TILES_CSV.exists():
        return {}
    with ESTONIA_TILES_CSV.open(newline="", encoding="utf-8") as f:
        return {
            row["tile"]: tuple(float(row[k]) for k in ("minx", "miny", "maxx", "maxy"))
            for row in csv.DictReader(f)
        }


def estimate_pu(bbox: tuple[float, float, float, float]) -> int:
    width, height = tile_size_px(bbox)
    return round(width * height * PU_PER_PIXEL)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--tiles",
        nargs="+",
        default=["t64"],
        help='tile keys, "all" (the 5 Subregion 2 tiles) or "estonia" (the rest of the country)',
    )
    parser.add_argument(
        "--out-dir", type=Path, default=REPO_ROOT / "data" / "raw" / "sentinel2_tiles"
    )
    parser.add_argument("--env-file", type=Path, default=REPO_ROOT / ".env")
    parser.add_argument("--list", action="store_true", help="print the tiles and exit")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    estonia = read_estonia_tiles()
    known = {**TILES, **estonia}
    if args.list:
        total = 0
        for key, bbox in known.items():
            width, height = tile_size_px(bbox)
            total += estimate_pu(bbox)
            print(
                f"{key:12} bbox={bbox} size={width}x{height} px "
                f"~{estimate_pu(bbox):,} PU (running total {total:,})"
            )
        return 0

    tiles: list[str] = []
    for item in args.tiles:
        if item == "all":
            tiles += list(TILES)
        elif item == "estonia":
            if not estonia:
                raise SystemExit(f"{ESTONIA_TILES_CSV} is missing, run make_estonia_tiles.py")
            tiles += list(estonia)
        else:
            tiles.append(item)
    unknown = [t for t in tiles if t not in known]
    if unknown:
        raise SystemExit(f"Unknown tiles: {unknown}. See --list for the available tiles.")
    TILES.update(estonia)

    accounts = load_accounts(args.env_file)
    print(f"{len(accounts)} CDSE account(s), {len(tiles)} tile(s), {len(DATES)} dates each")

    failed = []
    for tile in tiles:
        tile_dir = args.out_dir / tile
        tile_dir.mkdir(parents=True, exist_ok=True)
        write_band_order(tile_dir)
        print(f"\n=== {tile} {TILES[tile]} -> {tile_dir}", flush=True)
        for i, date_str in enumerate(DATES, start=1):
            out_tif = tile_dir / f"pixel_stack_{date_str}.tif"
            if out_tif.exists():
                print(f"[{i}/{len(DATES)}] {date_str} already downloaded")
                continue
            print(f"[{i}/{len(DATES)}] {date_str}", flush=True)
            try:
                download_date(accounts, make_payload(TILES[tile], date_str), date_str, out_tif)
            except NoAccountsLeft:
                print("\nAll accounts are out of processing units. Add another account to")
                print("the env file or wait for the monthly reset, then rerun.")
                print("Finished dates are kept.")
                return 2
            except RuntimeError as error:
                print(f"  FAILED: {error}", flush=True)
                failed.append(f"{tile} {date_str}")

    if failed:
        print("\nFailed downloads (rerun the script to retry them):")
        print("\n".join(f"  {item}" for item in failed))
        return 1
    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
