"""The inputs of a Searchlight forecast: HRRR fetched from the archive (byte ranges, cache, decode to a store), the
static stores of the data release and their coverage, the embedding year, and the files a forecast writes.
Nothing here uses the network: the archive and the GRIB decoder are replaced by small stand-ins."""

import json
import shutil
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr
from omegaconf import OmegaConf
from pyproj import CRS as ProjCRS
from pyproj import Transformer

from tests.test_domain_inference import CRS, INITS, make_checkpoint
from tests.test_searchlight import LARGE, TILE, _paths, _region
from vernier.inference import hrrr_fetch
from vernier.inference.data import TileReader
from vernier.inference.model import Predictor
from vernier.inference.searchlight_forecast import run_forecast
from vernier.inference.static import check_coverage, embedding_year, missing_chunks, release_static


@pytest.fixture(autouse=True)
def no_boundary_downloads(monkeypatch):
    monkeypatch.setattr("vernier.inference.plots.add_boundaries", lambda ax: None)


# The lines of a real index file that matter (HRRR 2025-01-07 00 UTC, lead 15), a neighbour of each, and the last
# line of the file.
IDX = """\
62:39159834:d=2025010700:PRES:surface:15 hour fcst:
63:40684901:d=2025010700:HGT:surface:15 hour fcst:
64:42838596:d=2025010700:TMP:surface:15 hour fcst:
65:44000000:d=2025010700:ASNOW:surface:0-15 hour acc fcst:
66:44777800:d=2025010700:MSTAV:0 m underground:15 hour fcst:
67:46000000:d=2025010700:CNWAT:surface:15 hour fcst:
71:48164463:d=2025010700:TMP:2 m above ground:15 hour fcst:
72:50000000:d=2025010700:POT:2 m above ground:15 hour fcst:
74:51934074:d=2025010700:DPT:2 m above ground:15 hour fcst:
75:53000000:d=2025010700:RH:2 m above ground:15 hour fcst:
77:55583118:d=2025010700:UGRD:10 m above ground:15 hour fcst:
78:57964733:d=2025010700:VGRD:10 m above ground:15 hour fcst:
79:60346348:d=2025010700:WIND:10 m above ground:14-15 hour max fcst:
80:61000000:d=2025010700:TMP:2 m above ground:14-15 hour max fcst:
119:87526310:d=2025010700:TCDC:entire atmosphere:15 hour fcst:
"""
VARIABLES = ["t2m", "td", "u10", "v10", "cloud_cover", "skin_t", "sp", "soil_moisture"]


def test_byte_ranges_come_from_the_index_and_hold_only_the_wanted_messages():
    assert hrrr_fetch.product_name("2025-01-07T00", 15) == "hrrr.20250107/conus/hrrr.t00z.wrfsfcf15.grib2"
    ranges = hrrr_fetch.plan_ranges(IDX, 15, VARIABLES)
    assert ranges["sp"] == (39159834, 40684900)  # up to the byte before the next message
    assert ranges["skin_t"] == (42838596, 43999999) and ranges["soil_moisture"] == (44777800, 45999999)
    assert ranges["t2m"] == (48164463, 49999999) and ranges["td"] == (51934074, 52999999)  # not the 2 m maximum
    assert ranges["u10"] == (55583118, 57964732) and ranges["v10"] == (57964733, 60346347)  # not the gust maximum
    assert ranges["cloud_cover"] == (87526310, None)  # the last message: to the end of the file
    # u and v are neighbours: one request for both; seven requests for eight variables
    requests = hrrr_fetch.coalesce(ranges.values())
    assert len(requests) == 7 and (55583118, 60346347) in requests and requests[-1] == (87526310, None)
    assert requests == sorted(requests)
    wanted = sum(end - start + 1 for start, end in requests[:-1])
    assert wanted < 0.1 * 161_501_955  # a small part of the 161 MB file
    with pytest.raises(ValueError, match="lists 0 messages for t2m"):
        hrrr_fetch.plan_ranges(IDX, 14, ["t2m"])  # another lead is another file
    assert hrrr_fetch.plan_ranges(IDX.replace("15 hour fcst", "anl"), 0, ["t2m"])["t2m"][0] == 48164463
    with pytest.raises(ValueError, match="no message lines"):
        hrrr_fetch.plan_ranges("<Error>NoSuchKey</Error>", 15, ["t2m"])
    assert hrrr_fetch.coalesce([(0, 9), (10, 19), (30, None), (40, 49)]) == [(0, 19), (30, None)]


class FakeArchive:
    """Stands for the HTTP archive: one file whose byte k holds ``k % 251``, and its index."""

    def __init__(self, idx=IDX, available=None):
        self.idx, self.calls = idx, []
        self.available = None if available is None else {(pd.Timestamp(i), int(lead)) for i, lead in available}

    @staticmethod
    def _product(url):
        m = re.search(r"hrrr\.(\d{8})/conus/hrrr\.t(\d{2})z\.wrfsfcf(\d{2})\.grib2", url)
        if not m:
            return None
        day, hour, lead = m.groups()
        return pd.Timestamp(f"{day}T{hour}"), int(lead)

    def __call__(self, url, byte_range=None):
        self.calls.append((url, byte_range))
        product = self._product(url)
        if self.available is None:
            if "20250108" in url:
                raise FileNotFoundError(url)
        elif product not in self.available:
            raise FileNotFoundError(url)
        if url.endswith(".idx"):
            return self.idx.encode()
        start, end = byte_range
        end = start + 999 if end is None else end
        return bytes(np.arange(start, end + 1, dtype=np.int64).astype(np.uint8) % 251)


def test_fetch_downloads_only_those_ranges_and_reuses_the_cache(tmp_path):
    idx = "\n".join(
        f"{n}:{n * 100}:d=2025010700:{var}:{level}:15 hour fcst:"
        for n, (var, level) in enumerate([("HGT", "surface"), *hrrr_fetch.FIELDS.values(), ("REFC", "x")], start=1)
    )
    archive = FakeArchive(idx)
    variables = ["t2m", "u10", "v10"]
    path = hrrr_fetch.fetch_product("2025-01-07T00", 15, tmp_path, variables, get=archive)
    assert path == tmp_path / "hrrr.20250107/conus/hrrr.t00z.wrfsfcf15.grib2"
    ranges = hrrr_fetch.plan_ranges(idx, 15, variables)
    assert [c[1] for c in archive.calls] == [None, ranges["t2m"], (ranges["u10"][0], ranges["v10"][1])]
    assert archive.calls[1][0] == f"{hrrr_fetch.AWS_BASE}/hrrr.20250107/conus/hrrr.t00z.wrfsfcf15.grib2"
    wanted = archive("file", ranges["t2m"]) + archive("file", ranges["u10"]) + archive("file", ranges["v10"])
    assert path.read_bytes() == wanted and len(wanted) == 300  # the three messages, in file order, nothing else
    del archive.calls[3:]
    record = json.loads(path.with_name(path.name + ".json").read_text())
    assert record["variables"] == variables and record["bytes"] == 300
    # the same request again: nothing is downloaded; a variable the file lacks: downloaded again
    hrrr_fetch.fetch_product("2025-01-07T00", 15, tmp_path, ["u10", "t2m"], get=archive)
    assert len(archive.calls) == 3
    hrrr_fetch.fetch_product("2025-01-07T00", 15, tmp_path, [*variables, "td"], get=archive)
    assert len(archive.calls) > 3
    with pytest.raises(FileNotFoundError, match="no forecast initialised 2025-01-08 03 UTC at lead 30 h"):
        hrrr_fetch.fetch_product("2025-01-08T03", 30, tmp_path, variables, get=archive)


def _grid_attrs(x, y):
    """GRIB grid attributes of a Lambert grid with the HRRR projection and the given cell centres."""
    crs = ProjCRS.from_user_input(CRS)
    lon, lat = Transformer.from_crs(crs, crs.geodetic_crs, always_xy=True).transform(x[0], y[0])
    return {
        "GRIB_Nx": len(x),
        "GRIB_Ny": len(y),
        "GRIB_DxInMetres": float(x[1] - x[0]),
        "GRIB_DyInMetres": float(y[1] - y[0]),
        "GRIB_LaDInDegrees": 38.5,
        "GRIB_Latin1InDegrees": 38.5,
        "GRIB_Latin2InDegrees": 38.5,
        "GRIB_LoVInDegrees": 262.5,
        "GRIB_latitudeOfFirstGridPointInDegrees": lat,
        "GRIB_longitudeOfFirstGridPointInDegrees": lon % 360,
        "GRIB_uvRelativeToGrid": 1,
        "GRIB_iScansNegatively": 0,
        "GRIB_jScansPositively": 1,
        "GRIB_gridType": "lambert",
    }


def _fake_fetch_and_decode(hrrr_path, u=3.0, v=4.0, shift=0.0):
    """Stand-ins for the archive and ecCodes: every "file" decodes to the fixture's HRRR fields on the fixture's
    grid (moved east by ``shift`` metres), with grid-relative winds ``(u, v)``."""
    with xr.open_zarr(hrrr_path) as source:
        x, y = source.x.values + shift, source.y.values
        fields = {v: source[v].isel(init_time=0, lead_hour=0).values.astype(np.float32) for v in VARIABLES}
    fields["u10"], fields["v10"] = np.full_like(fields["u10"], u), np.full_like(fields["v10"], v)
    fetched = []

    def fetch(init, lead, cache, variables):
        fetched.append((pd.Timestamp(init), int(lead)))
        path = cache / hrrr_fetch.product_name(init, lead)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"GRIB")
        return path

    def decode(path):
        return {k: a + (int(str(path)[-8:-6]) if k == "t2m" else 0) for k, a in fields.items()}, _grid_attrs(x, y)

    return fetch, decode, fetched


def test_decoded_fields_become_the_store_the_reader_expects(tmp_path):
    """The store keeps grid-relative winds and the GRIB grid attributes, so the loader rotates them to earth-relative
    exactly as it does for the training archive; a product that was not fetched stays empty."""
    from vernier.data.dataset import ForecastZarrDataset
    from vernier.data.fm_loader import configure_wind_frame
    from vernier.data.wind_frame import grid_angle

    _, cfg = make_checkpoint(tmp_path)
    west = -2.0e6  # 2000 km west of the central meridian, where grid north is about 14 degrees off true north
    fetch, decode, fetched = _fake_fetch_and_decode(cfg.dataset.datasets.hrrr.path, shift=west)
    files = [(INITS[0], 3), (INITS[0], 5), (INITS[1], 3)]
    store = hrrr_fetch.build_store(
        files, tmp_path / "cache", tmp_path / "cache" / "hrrr.zarr", VARIABLES, fetch=fetch, decode=decode
    )
    assert fetched == files
    with xr.open_zarr(store) as ds:
        assert ds.u10.dims == ("init_time", "lead_hour", "y", "x") and ds.lead_hour.values.tolist() == [3, 5]
        assert list(pd.DatetimeIndex(ds.init_time.values)) == list(INITS)
        assert ds.attrs["grib_grid_attrs"]["GRIB_uvRelativeToGrid"] == 1 and ds.longitude.dims == ("y", "x")
        np.testing.assert_allclose(ds.x.values[:2] - west, [-7500.0, -6500.0], atol=0.01)  # from the first grid point
        np.testing.assert_allclose(ds.y.values[:2], [-7500.0, -6500.0], atol=0.01)
        assert float(ds.t2m.sel(init_time=INITS[0], lead_hour=5).mean()) == pytest.approx(285 + 5)  # file f05
        assert np.isnan(ds.t2m.sel(init_time=INITS[1], lead_hour=5).values).all()  # not asked for
        lon = ds.longitude.sel(x=slice(west - 2100, west + 2100), y=slice(-2100, 2100)).values.astype(np.float64)
    # The loader on this store, as for a released checkpoint (no wind frame declared on the child): rotated at read.
    child = ForecastZarrDataset(
        str(store), x_dim="x", y_dim="y", data_vars={"lr": ["t2m", "td", "u10", "v10"]}, chunks=None
    )
    assert configure_wind_frame({"hrrr": child}, "earth")["rotated"] == ["hrrr"]
    t = INITS[0] + pd.Timedelta(hours=3)
    window = (slice(west - 2100, west + 2100), slice(-2100, 2100))
    read = child[(*window, slice(t, t + pd.Timedelta(nanoseconds=1), (3, INITS[0])))]
    a = grid_angle(lon, -97.5, 38.5, 38.5)
    assert lon.shape == (4, 4) and 0.2 < abs(float(a.mean())) < 0.3  # about 14 degrees
    u_earth, v_earth = 3 * np.cos(a) + 4 * np.sin(a), -3 * np.sin(a) + 4 * np.cos(a)
    got_u, got_v = read["lr"][2, 0].numpy(), read["lr"][3, 0].numpy()
    assert np.allclose(got_u, u_earth, atol=1e-3) or np.allclose(got_u, 3 * np.cos(a) - 4 * np.sin(a), atol=1e-3)
    assert abs(float(got_u.mean()) - 3.0) > 0.5  # really rotated
    np.testing.assert_allclose(np.hypot(got_u, got_v), 5.0, atol=1e-4)  # a rotation keeps the speed
    del v_earth
    # every file must decode every variable
    with pytest.raises(ValueError, match="no message decoded for"):
        hrrr_fetch.build_store(
            files[:1], tmp_path / "c2", tmp_path / "c2" / "h.zarr", VARIABLES, fetch=fetch, decode=lambda p: ({}, {})
        )


def test_model_variables_and_the_files_of_a_window():
    cfg = OmegaConf.create(
        {
            "dataset": {
                "datasets": {
                    "hrrr": {"data_vars": {"lr": ["t2m", "td", "u10", "v10"]}},
                    "hrrr_cond": {"data_vars": {"hrrr_cond": ["skin_t", "sp"]}},
                }
            }
        }
    )
    assert hrrr_fetch.model_variables(cfg) == ["t2m", "td", "u10", "v10", "skin_t", "sp"]
    cfg.dataset.datasets.hrrr_cond.data_vars.hrrr_cond = ["blh"]
    with pytest.raises(ValueError, match="does not know"):
        hrrr_fetch.model_variables(cfg)
    assert hrrr_fetch.window_leads([(INITS[0], 15)], 1, "last") == [(INITS[0], 15)]  # the released models: one frame
    assert hrrr_fetch.window_leads([(INITS[0], 5), (INITS[0], 6)], 3, "last") == [(INITS[0], h) for h in (3, 4, 5, 6)]


def test_missing_grib_decoder_says_what_to_install(tmp_path):
    try:
        import eccodes  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match=r"pip install 'vernier\[hrrr\]'"):
            hrrr_fetch.decode_grib(tmp_path / "x.grib2")
        with pytest.raises(SystemExit, match=r"pip install 'vernier\[hrrr\]'"):  # before any download
            hrrr_fetch.check_decoder()
    else:
        pytest.skip("eccodes is installed")


def test_latest_cycle_and_wait_for_products():
    assert hrrr_fetch.cycle_length("2025-01-08T00") == 48 and hrrr_fetch.cycle_length("2025-01-08T03") == 18
    archive = FakeArchive(available=[("2025-01-08T00", 24), ("2025-01-08T03", 3)])
    # 24 h cannot come from 03 UTC (18 h cycle): latest_cycle must skip it and pick 00 UTC.
    chosen = hrrr_fetch.latest_cycle([24], now="2025-01-08T03", lookback=4, get=archive)
    assert chosen == pd.Timestamp("2025-01-08T00")
    with pytest.raises(FileNotFoundError, match="No cycle in the last 1 h"):
        hrrr_fetch.latest_cycle([12], now="2025-01-08T03", lookback=1, get=FakeArchive(available=[]))
    ticks = {"now": 0.0, "tries": 0}

    def clock():
        return ticks["now"]

    def sleep(dt):
        ticks["now"] += dt

    def get_then_appear(url, byte_range=None):
        if url.endswith(".idx"):
            ticks["tries"] += 1
            if ticks["tries"] < 3:
                raise FileNotFoundError(url)
            return b"ok"
        raise AssertionError("wait_for_products only polls .idx files")

    hrrr_fetch.wait_for_products("2025-01-08T00", [3], timeout=10, interval=2, get=get_then_appear, sleep=sleep, clock=clock)
    assert ticks["tries"] == 3

    def get_missing(url, byte_range=None):
        raise FileNotFoundError(url)

    with pytest.raises(TimeoutError, match="Timed out waiting"):
        hrrr_fetch.wait_for_products(
            "2025-01-08T00", [3], timeout=5, interval=2, get=get_missing, sleep=sleep, clock=clock
        )


def _drop_chunks(store, variable, keep):
    """Delete the chunk files of ``variable`` whose index ``keep`` rejects, as in a release's partial static store."""
    removed = 0
    for path in (store / variable).iterdir():
        if not path.name.startswith(".") and not keep(tuple(int(i) for i in path.name.split("."))):
            path.unlink()
            removed += 1
    return removed


def _rechunk(source, target, n=40):
    """Copy a store with ``n`` x ``n`` cell chunks, so that a test domain spans several chunks."""
    with xr.open_zarr(source) as ds:
        ds = ds.load()
    for name in ds.variables:
        ds[name].encoding.clear()
    encoding = {v: {"chunks": tuple(n if d in ("x", "y") else len(ds[d]) for d in ds[v].dims)} for v in ds.data_vars}
    ds.to_zarr(target, mode="w", encoding={k: e for k, e in encoding.items() if ds[k].ndim >= 2})


def test_release_static_stores_and_their_coverage(tmp_path):
    """A release keeps only the static chunks its samples touch. A domain over a missing chunk is refused before
    anything is read, with the place that is missing; a domain inside the stored part runs."""
    assert release_static("/data/release.zarr") == {
        "terrain": "/data/release.zarr/static/terrain.zarr",
        "aef": "/data/release.zarr/static/oe64.zarr",
    }
    checkpoint, cfg = make_checkpoint(tmp_path)
    release = tmp_path / "release.zarr" / "static"
    release.mkdir(parents=True)
    _rechunk(cfg.dataset.datasets.terrain.path, release / "terrain.zarr")
    _rechunk(cfg.dataset.datasets.aef.path, release / "oe64.zarr")
    paths = {**release_static(tmp_path / "release.zarr"), "hrrr": cfg.dataset.datasets.hrrr.path}
    p = Predictor(checkpoint, device="cpu", paths=paths)
    reader = TileReader(p)
    try:
        whole = missing_chunks(reader.terrain, slice(1800, 6600), slice(1800, 6600))
        assert whole == {"needed": 16, "missing": 0, "bounds": None}  # 2 x 2 chunks of elevation, slope and two aspects
        # the terrain east of x = 4050 m (chunk column 3 and beyond) is not in the "release"
        assert _drop_chunks(release / "terrain.zarr", "slope", lambda index: index[1] < 3) > 0
        found = missing_chunks(reader.terrain, slice(1800, 6600), slice(1800, 6600))
        assert found["missing"] == 2 and found["needed"] == 16
        assert found["bounds"] == (4050.0, 7950.0, 50.0, 7950.0)
        with pytest.raises(ValueError, match=r"terrain store .* does not cover the domain: 2 of the 16 chunks") as err:
            check_coverage(reader.terrain, slice(1800, 6600), slice(1800, 6600), "terrain", to_lonlat=reader.to_lonlat)
        assert "x 4050 to 7950 m" in str(err.value) and " N, " in str(err.value)
        assert check_coverage(reader.terrain, slice(1800, 3400), slice(1800, 3400), "terrain")["missing"] == 0
    finally:
        reader.close()
    opt = OmegaConf.create({"inits": [str(INITS[0])], "leads": "3", "members": 2})
    with pytest.raises(ValueError, match="terrain store .* does not cover the domain"):
        run_forecast([(checkpoint, 1.0)], paths, _region(tmp_path, LARGE), tmp_path / "east", opt, torch.device("cpu"))
    assert not (tmp_path / "east" / "fields.zarr").exists()
    # the embedding of one corner is missing: same refusal, naming the embedding
    shutil.rmtree(release / "terrain.zarr")
    _rechunk(cfg.dataset.datasets.terrain.path, release / "terrain.zarr")
    assert _drop_chunks(release / "oe64.zarr", "embedding", lambda index: index[-2:] != (3, 3)) == 1
    with pytest.raises(ValueError, match="embedding store .* does not cover the domain: 1 of the 4 chunks"):
        run_forecast([(checkpoint, 1.0)], paths, _region(tmp_path, LARGE), tmp_path / "ne", opt, torch.device("cpu"))
    # a domain inside the stored part runs from the release's static stores
    out = run_forecast([(checkpoint, 1.0)], paths, _region(tmp_path, TILE), tmp_path / "ok", opt, torch.device("cpu"))
    with xr.open_zarr(out.store) as fields:
        assert fields.attrs["complete"] and fields.attrs["data"]["terrain"].endswith("static/terrain.zarr")


def test_embedding_year_follows_the_training_loaders_rule(tmp_path):
    """The loader's rule (``month_threshold: 8`` in the release configs): up to August the previous year's embedding,
    from September the current year's, clamped to the years in the store. The reader applies it to the valid time."""
    checkpoint, cfg = make_checkpoint(tmp_path, years=(2018, 2019, 2020))
    assert cfg.dataset.datasets.aef.month_threshold == 8 and cfg.dataset.datasets.aef.fixed_year is None
    p = Predictor(checkpoint, device="cpu")
    reader = TileReader(p)
    try:
        child = reader.children["aef"]
        assert embedding_year(child, "2020-01-01T04") == 2019  # January: the previous year
        assert embedding_year(child, "2020-08-31T23") == 2019 and embedding_year(child, "2020-09-01T00") == 2020
        assert embedding_year(child, "2025-01-07T15") == 2020  # clamped to the last year in the store
        assert embedding_year(child, "2017-03-01") == 2018  # and to the first
        assert embedding_year(reader.terrain, "2020-01-01") is None  # no year axis
        child.fixed_year = 2018
        assert embedding_year(child, "2020-09-01") == 2018
        child.fixed_year = None
        # what the reader hands the model for a forecast valid on 2020-01-01: the 2019 embedding (0.3 in the fixture)
        sample = reader((2400.0, 2400.0), INITS[0], 4)
        np.testing.assert_allclose(sample["aef"].float().numpy(), 0.3, atol=1e-3)
    finally:
        reader.close()
    opt = OmegaConf.create({"inits": [str(INITS[0])], "valid": ["2020-01-01T04"], "members": 2})
    paths = _paths(cfg)
    out = run_forecast([(checkpoint, 1.0)], paths, _region(tmp_path, TILE), tmp_path / "o", opt, torch.device("cpu"))
    with xr.open_zarr(out.store) as fields:
        assert fields.attrs["embedding_year"] == {"2020-01-01 04:00:00": 2019} and fields.lead.values.tolist() == [4]


def test_command_line_fetches_hrrr_reads_the_release_and_writes_npz_and_maps(tmp_path, monkeypatch):
    """``--init`` and ``--valid`` with no HRRR store: the fields are fetched into ``<out>/hrrr_cache`` (here from
    stand-ins), terrain and embedding come from ``--data``; ``--save-npz`` and ``--plots`` write the per-hour files."""
    from vernier import searchlight

    run_dir = tmp_path / "vernier-prob-hrrr-ops"
    run_dir.mkdir()
    _, cfg = make_checkpoint(run_dir, ramp=True)
    release = tmp_path / "release.zarr" / "static"
    release.mkdir(parents=True)
    shutil.copytree(cfg.dataset.datasets.terrain.path, release / "terrain.zarr")
    shutil.copytree(cfg.dataset.datasets.aef.path, release / "oe64.zarr")
    fetch, decode, fetched = _fake_fetch_and_decode(cfg.dataset.datasets.hrrr.path)
    monkeypatch.setattr(hrrr_fetch, "fetch_product", fetch)
    monkeypatch.setattr(hrrr_fetch, "decode_grib", decode)
    monkeypatch.setattr(hrrr_fetch, "check_decoder", lambda: None)
    monkeypatch.setenv("VERNIER_RELEASE", str(tmp_path / "release.zarr"))  # --data would do the same
    out = tmp_path / "topanga"
    argv = [str(run_dir), "--region", str(_region(tmp_path, (2000, 2000, 5200, 4400))), "--init", "2020-01-01T00"]
    argv += ["--valid", "2020-01-01T03", "--valid", "2020-01-01T05", "--members", "3", "--device", "cpu"]
    searchlight.main([*argv, "--out", str(out), "--save-npz", "--plots"])
    assert fetched == [(INITS[0], 3), (INITS[0], 5)]  # only the leads asked for
    assert (out / "hrrr_cache" / "hrrr_forecast.zarr").is_dir()
    with xr.open_zarr(out / "fields.zarr") as fields:
        assert fields.u10.shape[:3] == (1, 2, 3) and fields.lead.values.tolist() == [3, 5]
        assert fields.attrs["data"]["hrrr"].endswith("hrrr_cache/hrrr_forecast.zarr")
        assert fields.attrs["data"]["aef"].endswith("release.zarr/static/oe64.zarr")
        mask = fields.domain_mask.values
        zarr_u10 = fields.u10.values[0, 1]
        with xr.open_zarr(out / "fields.zarr", group="hrrr") as hrrr:
            np.testing.assert_allclose(hrrr.wind_speed.values[0, 0][mask], 5.0, atol=1e-3)  # |(3, 4)|, rotated
    # one .npz per forecast hour, cut to the region's bounding box
    label = "20200101T0000Z_L005"
    with np.load(out / label / "fields.npz") as npz:
        assert set(npz.files) == {
            "members", "mean", "spread", "background", "physics", "mask", "x", "y", "variables", "init_time",
            "lead_hour", "valid_time", "crs",
        }  # fmt: skip
        assert npz["variables"].tolist() == ["t2m", "td", "u10", "v10", "wind_speed"]
        k, v, h, w = npz["members"].shape
        assert (k, v) == (3, 5) and npz["mask"].shape == (h, w) == (len(npz["y"]), len(npz["x"])) and npz["mask"].all()
        assert (h, w) == (24, 32)  # the 2.4 x 3.2 km region, not the 40 px model square
        assert npz["mean"].shape == npz["spread"].shape == npz["background"].shape == (5, h, w)
        assert npz["physics"].shape == (2, h, w) and str(npz["valid_time"]) == "2020-01-01 05:00:00"
        assert int(npz["lead_hour"]) == 5 and "lcc" in str(npz["crs"]).lower() or "Lambert" in str(npz["crs"])
        np.testing.assert_allclose(npz["mean"], npz["members"].mean(0), atol=1e-6)
        np.testing.assert_allclose(npz["background"][4], 5.0, atol=1e-3)  # HRRR wind speed on the grid
        np.testing.assert_allclose(npz["background"][0], 290.0, atol=1e-2)  # HRRR 2 m temperature of file f05
        rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
        np.testing.assert_allclose(npz["members"][:, 2], zarr_u10[:, rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1])
    # map PNGs of every forecast hour: wind speed, temperature and dew point, for the mean, a member and the spread
    for hour in ("20200101T0000Z_L003", label):
        for view in ("mean", "member_000", "stdev"):
            for variable in ("wind_speed", "t2m", "td", "u10", "v10"):
                assert (out / hour / "images" / view / f"{variable}.png").is_file()
        assert (out / hour / "images" / "hrrr" / "wind_speed.png").is_file()
        assert (out / hour / "images" / "physics" / "wind_speed.png").is_file()
    # a second run reuses the folder's cache but never overwrites a finished forecast
    with pytest.raises(FileExistsError):
        searchlight.main([*argv, "--out", str(out)])
    with pytest.raises(ValueError, match="either as leads or as valid times"):
        searchlight.main([*argv, "--leads", "3", "--out", str(tmp_path / "both")])


def test_command_line_latest_and_center_box(tmp_path, monkeypatch):
    """`--latest` resolves one cycle and `--lat`/`--lon`/`--size-km` define the square domain without GeoJSON."""
    from vernier import searchlight

    run_dir = tmp_path / "vernier-det-ops"
    run_dir.mkdir()
    _, cfg = make_checkpoint(run_dir, "vernier_det_operational", ramp=True)
    release = tmp_path / "release.zarr" / "static"
    release.mkdir(parents=True)
    shutil.copytree(cfg.dataset.datasets.terrain.path, release / "terrain.zarr")
    shutil.copytree(cfg.dataset.datasets.aef.path, release / "oe64.zarr")
    fetch, decode, fetched = _fake_fetch_and_decode(cfg.dataset.datasets.hrrr.path)
    monkeypatch.setattr(hrrr_fetch, "fetch_product", fetch)
    monkeypatch.setattr(hrrr_fetch, "decode_grib", decode)
    monkeypatch.setattr(hrrr_fetch, "check_decoder", lambda: None)
    monkeypatch.setattr(hrrr_fetch, "latest_cycle", lambda leads, **_: pd.Timestamp("2020-01-01T00"))
    monkeypatch.setenv("VERNIER_RELEASE", str(tmp_path / "release.zarr"))
    lon, lat = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True).transform(2600.0, 2600.0)
    out = tmp_path / "forecasts" / "{init}"
    argv = [str(run_dir), "--latest", "--leads", "3", "--lat", str(lat), "--lon", str(lon), "--size-km", "1.6"]
    searchlight.main([*argv, "--out", str(out), "--device", "cpu", "--members", "4"])
    final = tmp_path / "forecasts" / "20200101T00Z"
    assert (final / "fields.zarr").is_dir() and fetched == [(INITS[0], 3)]
    # Existing result + --skip-existing is a no-op success.
    searchlight.main([*argv, "--out", str(out), "--device", "cpu", "--skip-existing"])
    with pytest.raises(ValueError, match="either --region or --lat/--lon/--size-km"):
        searchlight.main(
            [*argv, "--region", str(_region(tmp_path, TILE, name="r.geojson")), "--out", str(tmp_path / "bad"), "--device", "cpu"]
        )


def test_latest_with_wait_prefers_newest_ready_cycle(monkeypatch):
    """With --wait, resolve_latest_init should fall back to the newest already-published cycle before waiting."""
    from vernier import searchlight

    monkeypatch.setattr(
        searchlight,
        "_latest_candidates",
        lambda now=None, lookback=8: [pd.Timestamp("2026-12-07T20"), pd.Timestamp("2026-12-07T19")],
    )
    monkeypatch.setattr(searchlight, "_cycle_leads", lambda init, leads, valid: [1, 2, 3])
    from vernier.inference import hrrr_fetch

    monkeypatch.setattr(hrrr_fetch, "cycle_length", lambda init: 18)
    monkeypatch.setattr(hrrr_fetch, "idx_available", lambda init, lead: pd.Timestamp(init).hour == 19)
    waited = {"n": 0}

    def fake_wait(*args, **kwargs):
        waited["n"] += 1

    monkeypatch.setattr(hrrr_fetch, "wait_for_products", fake_wait)
    args = SimpleNamespace(hrrr=None, lookback=8, wait=5400.0, poll_interval=60.0, leads="1:18", valid=[])
    chosen = searchlight.resolve_latest_init(args)
    assert chosen == pd.Timestamp("2026-12-07T19") and waited["n"] == 0
