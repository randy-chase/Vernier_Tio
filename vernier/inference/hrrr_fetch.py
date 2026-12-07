"""Fetch HRRR forecasts from the public archive and build the forecast store the readers expect.

For every forecast product (an initialisation and a lead hour) only the GRIB messages of the variables the model
reads are downloaded: their byte ranges come from the product's ``.idx`` file. The messages are kept in a cache
folder and decoded with ecCodes into a Zarr store with the layout of the training archive: dimensions
``init_time``, ``lead_hour``, ``y``, ``x`` on the full HRRR grid, winds relative to the grid as in the GRIB files,
and the grid attributes (``grib_grid_attrs``) from which the loader rotates them to earth-relative.

Decoding needs the ``eccodes`` package, an optional dependency: ``pip install 'vernier[hrrr]'``.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

AWS_BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
# store variable -> (GRIB abbreviation, level) as written in the archive's .idx files
FIELDS: dict[str, tuple[str, str]] = {
    "sp": ("PRES", "surface"),
    "skin_t": ("TMP", "surface"),
    "soil_moisture": ("MSTAV", "0 m underground"),
    "t2m": ("TMP", "2 m above ground"),
    "td": ("DPT", "2 m above ground"),
    "u10": ("UGRD", "10 m above ground"),
    "v10": ("VGRD", "10 m above ground"),
    "cloud_cover": ("TCDC", "entire atmosphere"),
}
UNITS = {"sp": "Pa", "skin_t": "K", "soil_moisture": "%", "t2m": "K", "td": "K", "u10": "m s-1", "v10": "m s-1"}
UNITS["cloud_cover"] = "%"
# the grid keys of a GRIB message kept in the store (prefixed GRIB_, as in the training archive)
_GRID_KEYS = (
    "Nx",
    "Ny",
    "DxInMetres",
    "DyInMetres",
    "LaDInDegrees",
    "Latin1InDegrees",
    "Latin2InDegrees",
    "LoVInDegrees",
    "latitudeOfFirstGridPointInDegrees",
    "longitudeOfFirstGridPointInDegrees",
    "uvRelativeToGrid",
    "iScansNegatively",
    "jScansPositively",
    "gridType",
)
INSTALL_HINT = (
    "Reading HRRR GRIB files needs the eccodes package. Install it with: pip install 'vernier[hrrr]' "
    "(or: pip install eccodes). To skip the download, pass an existing forecast store with --hrrr."
)


def product_name(init, lead: int) -> str:
    """The archive's path of a surface forecast file: ``hrrr.YYYYMMDD/conus/hrrr.tHHz.wrfsfcfFF.grib2``."""
    init = pd.Timestamp(init)
    return f"hrrr.{init:%Y%m%d}/conus/hrrr.t{init:%H}z.wrfsfcf{int(lead):02d}.grib2"


def cycle_length(init) -> int:
    """The longest lead hour a cycle can have in the archive (00/06/12/18 UTC -> 48 h, others -> 18 h)."""
    return 48 if pd.Timestamp(init).hour in (0, 6, 12, 18) else 18


def idx_available(init, lead: int, *, base: str = AWS_BASE, get=None) -> bool:
    """Whether the archive currently has the product's ``.idx`` sidecar."""
    get = get or http_get
    url = f"{base}/{product_name(init, int(lead))}.idx"
    try:
        get(url)
    except FileNotFoundError:
        return False
    return True


def latest_cycle(leads, *, now=None, lookback: int = 8, base: str = AWS_BASE, get=None) -> pd.Timestamp:
    """Newest cycle in the last ``lookback`` hours whose requested leads are available."""
    get = get or http_get
    want = sorted({int(lead) for lead in leads})
    if not want or min(want) < 0:
        raise ValueError("latest_cycle needs at least one nonnegative lead hour")
    if int(lookback) < 0:
        raise ValueError("lookback must be nonnegative")
    stamp = pd.Timestamp.utcnow().floor("h") if now is None else pd.Timestamp(now).floor("h")
    if stamp.tz is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    for back in range(int(lookback) + 1):
        init = stamp - pd.Timedelta(hours=back)
        if max(want) > cycle_length(init):
            continue
        if all(idx_available(init, lead, base=base, get=get) for lead in want):
            return init
    raise FileNotFoundError(
        f"No cycle in the last {int(lookback)} h has leads {want}; newest candidate {stamp:%Y-%m-%d %H} UTC."
    )


def wait_for_products(
    init,
    leads,
    *,
    timeout: float,
    interval: float,
    base: str = AWS_BASE,
    get=None,
    sleep=time.sleep,
    clock=time.monotonic,
) -> None:
    """Wait until all requested leads of ``init`` have ``.idx`` sidecars, or raise ``TimeoutError``."""
    get = get or http_get
    want = sorted({int(lead) for lead in leads})
    if not want or min(want) < 0:
        raise ValueError("wait_for_products needs at least one nonnegative lead hour")
    if max(want) > cycle_length(init):
        raise ValueError(
            f"Cycle {pd.Timestamp(init):%Y-%m-%d %H} UTC reaches {cycle_length(init)} h; requested lead {max(want)} h."
        )
    timeout = float(timeout)
    interval = float(interval)
    if timeout < 0 or interval < 0:
        raise ValueError("timeout and interval must be nonnegative")
    deadline = clock() + timeout
    while True:
        missing = [lead for lead in want if not idx_available(init, lead, base=base, get=get)]
        if not missing:
            return
        if clock() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for {pd.Timestamp(init):%Y-%m-%d %H} UTC leads {missing} after {timeout:.0f} s."
            )
        sleep(interval)


def model_variables(cfg) -> list[str]:
    """The HRRR variables a checkpoint reads: those of its ``hrrr`` and ``hrrr_cond`` dataset children."""
    from vernier.data.derived import expand_raw

    names: list[str] = []
    for child in ("hrrr", "hrrr_cond"):
        node = cfg.dataset.datasets.get(child)
        if node is not None:
            names += [v for group in node.data_vars.values() for v in group]
    wanted = list(dict.fromkeys(expand_raw(names)))
    unknown = [v for v in wanted if v not in FIELDS]
    if unknown:
        raise ValueError(
            f"This checkpoint reads HRRR variables {unknown} that the fetch does not know: {sorted(FIELDS)}"
        )
    return wanted


def parse_idx(text: str) -> list[tuple[int, str, str, str]]:
    """``(byte offset, abbreviation, level, forecast)`` for every line of an ``.idx`` file, in file order."""
    entries = []
    for line in text.splitlines():
        parts = line.strip().split(":")
        if len(parts) < 6 or not parts[1].isdigit():
            continue
        entries.append((int(parts[1]), parts[3], parts[4], parts[5]))
    return entries


def plan_ranges(idx_text: str, lead: int, variables) -> dict[str, tuple[int, int | None]]:
    """``{variable: (first byte, last byte)}`` of the messages to download for a product at lead hour ``lead``.

    The last byte is the one before the next message; ``None`` means "to the end of the file" (the last message).
    Only the instantaneous field at that lead is taken (``anl`` at lead 0), never an average or a maximum."""
    entries = parse_idx(idx_text)
    if not entries:
        raise ValueError("The .idx file has no message lines")
    offsets = sorted({e[0] for e in entries})
    forecast = "anl" if int(lead) == 0 else f"{int(lead)} hour fcst"
    ranges: dict[str, tuple[int, int | None]] = {}
    for name in variables:
        abbreviation, level = FIELDS[name]
        hits = [e for e in entries if e[1:] == (abbreviation, level, forecast)]
        if len(hits) != 1:
            raise ValueError(
                f"The .idx file lists {len(hits)} messages for {name} ({abbreviation}:{level}:{forecast}); expected 1"
            )
        start = hits[0][0]
        later = [o for o in offsets if o > start]
        ranges[name] = (start, later[0] - 1 if later else None)
    return ranges


def coalesce(ranges) -> list[tuple[int, int | None]]:
    """Merge touching byte ranges (10 m u and v are neighbours in the file) into the fewest requests, in order."""
    merged: list[tuple[int, int | None]] = []
    for start, end in sorted(set(ranges), key=lambda r: r[0]):
        if merged:
            last_start, last_end = merged[-1]
            if last_end is None:
                continue  # already reading to the end of the file
            if start <= last_end + 1:
                merged[-1] = (last_start, None if end is None else max(last_end, end))
                continue
        merged.append((start, end))
    return merged


def http_get(url: str, byte_range: tuple[int, int | None] | None = None, *, retries: int = 4) -> bytes:
    """GET ``url`` (or one byte range of it), retrying transient failures. A missing file raises FileNotFoundError."""
    request = urllib.request.Request(url)
    if byte_range is not None:
        start, end = byte_range
        request.add_header("Range", f"bytes={start}-{'' if end is None else end}")
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except urllib.error.HTTPError as err:
            if err.code in (403, 404):
                raise FileNotFoundError(f"{url} is not in the archive (HTTP {err.code})") from err
            if err.code not in (429, 500, 502, 503, 504) or attempt == retries:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries:
                raise
        time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def fetch_product(init, lead: int, cache, variables, *, base: str = AWS_BASE, get=http_get) -> Path:
    """Download the messages of ``variables`` for one product into ``cache`` and return the GRIB file.

    The file holds only those messages, in file order. A sidecar ``.json`` records the variables and byte ranges;
    a cached file is reused when it holds every wanted variable and has the recorded size."""
    name = product_name(init, lead)
    path = Path(cache) / name
    sidecar = path.with_name(path.name + ".json")
    if path.is_file() and sidecar.is_file():
        record = json.loads(sidecar.read_text())
        if set(variables) <= set(record["variables"]) and path.stat().st_size == record["bytes"]:
            return path
    url = f"{base}/{name}"
    try:
        idx_text = get(url + ".idx").decode()
    except FileNotFoundError as err:
        raise FileNotFoundError(
            f"HRRR has no forecast initialised {pd.Timestamp(init):%Y-%m-%d %H} UTC at lead {int(lead)} h in the "
            f"archive ({url}). Cycles at 00, 06, 12 and 18 UTC reach 48 h, the others 18 h."
        ) from err
    ranges = plan_ranges(idx_text, lead, variables)
    requests = coalesce(ranges.values())
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as out:
        for byte_range in requests:
            out.write(get(url, byte_range))
    size = tmp.stat().st_size
    closed = [(start, end) for start, end in requests if end is not None]
    expected = sum(end - start + 1 for start, end in closed)
    if size < expected or (len(closed) == len(requests) and size != expected):
        tmp.unlink()
        raise OSError(f"{url}: downloaded {size} bytes, expected {expected}")
    tmp.replace(path)
    path.with_name(path.name + ".idx").write_text(idx_text)
    record = {"url": url, "variables": list(variables), "ranges": {k: list(v) for k, v in ranges.items()}}
    sidecar.write_text(json.dumps({**record, "bytes": size}, indent=2))
    return path


def check_decoder() -> None:
    """Stop, before anything is downloaded, when the GRIB decoder is not installed."""
    try:
        import eccodes  # noqa: F401
    except ImportError as err:
        raise SystemExit(INSTALL_HINT) from err


def decode_grib(path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Decode a GRIB file with ecCodes: ``({variable: (ny, nx) float32}, grid attributes)``.

    Each message is assigned by its short name, level type and level, as when the training archive was built:
    2 m temperature and dew point, 10 m wind, and the instantaneous surface pressure, skin temperature, total cloud
    cover and moisture availability. Missing values become NaN. Rows run south to north."""
    try:
        from eccodes import codes_get, codes_get_array, codes_grib_new_from_file, codes_release
    except ImportError as err:
        raise ImportError(INSTALL_HINT) from err

    def get(gid, key, default=None):
        try:
            return codes_get(gid, key)
        except Exception:
            return default

    data: dict[str, np.ndarray] = {}
    grid: dict[str, Any] = {}
    soil_level = None
    with open(path, "rb") as f:
        while True:
            gid = codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                short, level_type, level, step = (
                    get(gid, k) for k in ("shortName", "typeOfLevel", "level", "stepType")
                )
                name = None
                if level_type == "heightAboveGround" and level == 2:
                    name = {"t2m": "t2m", "2t": "t2m", "d2m": "td", "2d": "td"}.get(short)
                elif level_type == "heightAboveGround" and level == 10:
                    name = {"u10": "u10", "10u": "u10", "v10": "v10", "10v": "v10"}.get(short)
                elif level_type == "surface" and step == "instant":
                    name = {"t": "skin_t", "sp": "sp"}.get(short)
                elif level_type == "atmosphere" and short == "tcc":
                    name = "cloud_cover"
                elif level_type == "depthBelowLand" and step == "instant" and short == "mstav":
                    # the shallowest level, as in the training archive
                    if soil_level is None or (level is not None and level < soil_level):
                        name, soil_level = "soil_moisture", level
                        data.pop("soil_moisture", None)
                if name is None or name in data:
                    continue
                if not grid:
                    grid = {f"GRIB_{k}": get(gid, k) for k in _GRID_KEYS}
                    if grid["GRIB_gridType"] != "lambert" or grid["GRIB_iScansNegatively"] != 0:
                        raise ValueError(f"{path}: not the HRRR Lambert grid scanned west to east: {grid}")
                    if grid["GRIB_jScansPositively"] != 1:
                        raise ValueError(f"{path}: rows are not scanned south to north")
                ny, nx = int(grid["GRIB_Ny"]), int(grid["GRIB_Nx"])
                values = codes_get_array(gid, "values").reshape(ny, nx).astype(np.float32, copy=False)
                missing = get(gid, "missingValue")
                if missing is not None:
                    values = np.where(values == missing, np.nan, values).astype(np.float32, copy=False)
                data[name] = values
            finally:
                codes_release(gid)
    return data, {k: (v.item() if isinstance(v, np.generic) else v) for k, v in grid.items()}


def lcc_crs(attrs):
    """The HRRR Lambert projection (spherical earth) of a store's ``grib_grid_attrs``."""
    from pyproj import CRS

    lon_0 = float(attrs["GRIB_LoVInDegrees"])
    lon_0 = lon_0 - 360 if lon_0 > 180 else lon_0
    return CRS.from_proj4(
        f"+proj=lcc +a=6371229 +b=6371229 +lon_0={lon_0} +lat_0={float(attrs['GRIB_LaDInDegrees'])} "
        f"+lat_1={float(attrs['GRIB_Latin1InDegrees'])} +lat_2={float(attrs['GRIB_Latin2InDegrees'])} "
        "+x_0=0.0 +y_0=0.0 +no_defs"
    )


def lcc_axes(attrs) -> tuple[np.ndarray, np.ndarray]:
    """1-D ``x`` (eastward) and ``y`` (northward) cell-centre coordinates in projected metres. Grid index 0 is the
    south-west corner."""
    from pyproj import Transformer

    lon0 = float(attrs["GRIB_longitudeOfFirstGridPointInDegrees"])
    lon0 = lon0 - 360 if lon0 > 180 else lon0
    lat0 = float(attrs["GRIB_latitudeOfFirstGridPointInDegrees"])
    crs = lcc_crs(attrs)
    x0, y0 = Transformer.from_crs(crs.geodetic_crs, crs, always_xy=True).transform(lon0, lat0)
    nx, ny = int(attrs["GRIB_Nx"]), int(attrs["GRIB_Ny"])
    x = x0 + np.arange(nx, dtype=np.float64) * float(attrs["GRIB_DxInMetres"])
    y = y0 + np.arange(ny, dtype=np.float64) * float(attrs["GRIB_DyInMetres"])
    return x, y


def window_leads(products, frames: int, ref_frame) -> list[tuple[pd.Timestamp, int]]:
    """Every ``(init, lead)`` file the products need: each product reads the ``frames`` hourly leads of its
    conditioning window (one for the released models)."""
    from vernier.inference.geometry import time_window

    needed: dict[tuple[pd.Timestamp, int], None] = {}
    for init, lead in products:
        _, _, first = time_window(init, lead, frames, ref_frame)
        for hour in range(first, first + frames):
            needed[(pd.Timestamp(init), hour)] = None
    return list(needed)


def build_store(files, cache, store, variables, *, fetch=None, decode=None) -> Path:
    """Fetch (or reuse) every ``(init, lead)`` of ``files`` and write the forecast store ``store``.

    The store spans the listed initialisations and the union of their leads on the full HRRR grid; a product
    that was not asked for stays NaN, and the reader refuses to use it."""
    import xarray as xr
    from pyproj import Transformer

    fetch, decode = fetch or fetch_product, decode or decode_grib
    files = [(pd.Timestamp(init), int(lead)) for init, lead in files]
    inits = sorted({init for init, _ in files})
    leads = sorted({lead for _, lead in files})
    arrays: dict[str, np.ndarray] = {}
    attrs: dict[str, Any] = {}
    for init, lead in files:
        path = fetch(init, lead, cache, variables)
        fields, grid = decode(path)
        missing = [v for v in variables if v not in fields]
        if missing:
            raise ValueError(f"{path}: no message decoded for {missing}")
        if not attrs:
            attrs = dict(grid)
            if int(attrs["GRIB_uvRelativeToGrid"]) != 1:
                raise ValueError("Expected HRRR winds relative to the grid (uvRelativeToGrid = 1)")
            shape = (len(inits), len(leads), int(attrs["GRIB_Ny"]), int(attrs["GRIB_Nx"]))
            arrays = {v: np.full(shape, np.nan, dtype=np.float32) for v in variables}
        elif any(grid[k] != attrs[k] for k in attrs):
            raise ValueError(f"{path}: its grid differs from the first file's")
        for v in variables:
            arrays[v][inits.index(init), leads.index(lead)] = fields[v]
        print(f"[hrrr] {product_name(init, lead)}: {path.stat().st_size / 1e6:.1f} MB", flush=True)
    x, y = lcc_axes(attrs)
    crs = lcc_crs(attrs)
    lon, lat = Transformer.from_crs(crs, crs.geodetic_crs, always_xy=True).transform(*np.meshgrid(x, y))
    dims = ("init_time", "lead_hour", "y", "x")
    ds = xr.Dataset(
        {v: (dims, arrays[v], {"units": UNITS[v]}) for v in variables},
        coords={
            "init_time": np.array([t.to_datetime64() for t in inits], dtype="datetime64[ns]"),
            "lead_hour": np.asarray(leads, dtype=np.int32),
            "y": y,
            "x": x,
            "latitude": (("y", "x"), lat.astype(np.float32)),
            "longitude": (("y", "x"), lon.astype(np.float32)),
        },
        attrs={
            "source": f"HRRR forecasts from {AWS_BASE}",
            "wind_frame": "u10 / v10 are relative to the grid (GRIB uvRelativeToGrid = 1); the loader rotates them",
            "grib_grid_attrs": attrs,
        },
    )
    store = Path(store)
    chunks = (1, 1, len(y), len(x))
    ds.to_zarr(store, mode="w", encoding={v: {"chunks": chunks} for v in variables})
    return store
