"""Searchlight domain inference: the field-of-view mask, parity with the ordinary forward, the tiled physics prior,
the exact chunked decoder and the forecast driver, on small synthetic stores."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import shapely
import torch
import torch.nn.functional as F
import xarray as xr
from omegaconf import OmegaConf
from pyproj import Transformer
from shapely.ops import transform

from tests.test_domain_inference import CRS, INITS, latents, make_checkpoint
from vernier.fgn_mode import evaluation_dropout_context
from vernier.inference.data import TileReader, _replicate_pad, _window_clamped
from vernier.inference.geometry import Domain, Mosaic, region_box
from vernier.inference.model import Predictor
from vernier.inference.searchlight import (
    ChunkedConvDecoder,
    SearchlightPredictor,
    check_supported,
    conv_decoder_halo_px,
    dense_keep_mask,
    fov_counts,
    full_physics_px,
    georef_bicubic,
    physics_tiles,
    searchlight_domain,
    stitch_physics,
)
from vernier.inference.searchlight_forecast import (
    allocate_members,
    forecast_products,
    physics_geometry,
    requested_products,
    run_forecast,
)

INIT = INITS[0]
TILE = (1800, 1800, 3400, 3400)  # a 16 px box on the training token / HRRR phase of the fixture
LARGE = (1800, 1800, 6600, 6600)  # 48 px


@pytest.fixture(autouse=True)
def no_boundary_downloads(monkeypatch):
    monkeypatch.setattr("vernier.inference.plots.add_boundaries", lambda ax: None)


def _domain(predictor, reader, box):
    fine, coarse, coarse_res = reader.grid_origins()
    return searchlight_domain(
        shapely.box(*box), reader.crs.to_wkt(), reader.res_m, fine, coarse, coarse_res, predictor.trained_size, 8
    )


def _region(tmp_path, box, name="region.geojson"):
    to_ll = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True).transform
    path = tmp_path / name
    path.write_text(json.dumps(shapely.geometry.mapping(transform(to_ll, shapely.box(*box)))))
    return path


def _paths(cfg):
    children = cfg.dataset.datasets
    return {"hrrr": children.hrrr.path, "terrain": children.terrain.path, "aef": children.aef.path}


def test_region_box_matches_projected_square():
    lon, lat = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True).transform(2600.0, 2600.0)
    box = region_box(lat, lon, 1.6, CRS)
    np.testing.assert_allclose(np.asarray(box.bounds), np.asarray(TILE, dtype=np.float64), atol=1e-3)
    with pytest.raises(ValueError, match="positive"):
        region_box(lat, lon, 0.0, CRS)


def test_georef_bicubic_matches_interpolate_on_coextensive_crops():
    field = torch.randn(2, 3, 4, 5)
    # 4 cells of 8 fine px exactly covering 32 px: the first cell centre is 4 px from the edge.
    ours = georef_bicubic(field[..., :4, :4], (4.0, 4.0), 8.0, 32)
    ref = F.interpolate(field[..., :4, :4].reshape(-1, 1, 4, 4), size=(32, 32), mode="bicubic", align_corners=False)
    np.testing.assert_allclose(ours.reshape(-1, 32, 32).numpy(), ref[:, 0].numpy(), atol=1e-5)


@pytest.mark.parametrize("config", ["vernier_prob_weather_operational", "vernier_det_operational"])
def test_trained_size_domain_reproduces_the_ordinary_forward(tmp_path, config):
    """Parity. On a domain of the training size the field of view covers everything, so the mask keeps every key;
    with the registered HRRR tokens placed as in training (``registered_rope="nominal"``) the Searchlight forward
    is the ordinary forward on that tile: same members, same background, for Vernier-Prob and Vernier-Det."""
    checkpoint, _ = make_checkpoint(tmp_path, config, ramp=True)
    p = Predictor(checkpoint, device="cpu")
    members = 3 if p.ensemble else 1
    reader = TileReader(p)
    try:
        domain = _domain(p, reader, TILE)
        assert len(domain.x) == p.trained_size and domain.mask.all()
        z = latents(p, members)
        context = evaluation_dropout_context(p.model, [0], 0, members, "cpu")
        tile = reader(domain.centre((0, 0)), INIT, 4)
        ordinary, batch = p.batch([tile], z, context)
        physics = torch.stack([ordinary["u_mean"][0], ordinary["u_mean"][1]], 1)[0, :, 0].numpy()  # (2, H, W)
        light = SearchlightPredictor(p, domain, fov_px=p.trained_size, registered_rope="nominal")
        try:
            assert bool(dense_keep_mask(light.windows).all())
            assert torch.equal(light.model.rope_cos, p.model.rope_cos)  # training's token positions exactly
            sample = light.read(INIT, 4)
            for key in ("terrain", "aef", "hrrr", "hrrr_cond", "bg_lift"):
                torch.testing.assert_close(sample[key], tile[key], rtol=0, atol=0)
            result, _, bg = light(sample, physics, z, return_result=True, dropout_context=context)
            torch.testing.assert_close(result["final_z"], ordinary["final_z"], rtol=0, atol=1e-4)
            torch.testing.assert_close(result["u_final"][0], ordinary["u_final"][0], rtol=0, atol=1e-4)
            torch.testing.assert_close(bg[:, 0], ordinary["u_bg"][0], rtol=0, atol=1e-5)
            assert float(result["delta_z"].abs().max()) > 1e-3  # the correction is not trivially zero
            # The array interface: wind members, the background, and the correction before it is added.
            wind, background, delta = light(sample, physics, z, dropout_context=context)
            assert wind.shape == (members, 2, 16, 16) and background.shape == (2, 16, 16)
            np.testing.assert_allclose(delta + physics[None], wind, atol=1e-5)
            np.testing.assert_allclose(wind[:, 0], ordinary["u_final"][0][:, 0, 0].numpy(), atol=1e-4)
        finally:
            light.close()
        # The true positions of the registered cells (8 px apart, not the nominal 10) are another RoPE geometry.
        real = SearchlightPredictor(p, domain, fov_px=p.trained_size)
        try:
            assert real.registered_rope == "real" and light.registered_rope == "nominal"
            assert [(g.y0, g.dy) for g in real.grids if g.dy != 8] == []  # every stream on its real 8 px lattice
            assert not torch.equal(real.model.rope_cos, p.model.rope_cos)
            other, _, _ = real(real.read(INIT, 4), physics, z, return_result=True, dropout_context=context)
            assert torch.isfinite(other["final_z"]).all()
        finally:
            real.close()
    finally:
        reader.close()


def test_chunked_conv_decoder_matches_the_whole_domain_decode():
    """The covariate decoder is local: core chunks with the derived halo reproduce the full decode exactly."""
    from vernier.models.covariate_decoder import CovariateDecoder

    torch.manual_seed(0)
    dec = CovariateDecoder(16, 2, 8, {"terrain": [0, 1], "aef": [2]}, [3, 4], k=4).eval()
    for head in dec.output_heads():  # the heads are zero-initialised; give them something to decode
        torch.nn.init.normal_(head.weight, std=0.1)
    tokens = torch.randn(1, 16, 1, 24, 24)
    skip = torch.randn(1, 5, 1, 192, 192)
    with torch.no_grad():
        whole = dec(tokens, skip)
        chunked = ChunkedConvDecoder(dec, 8, core_px=64)(tokens, skip)
    assert chunked.shape == whole.shape and conv_decoder_halo_px(dec) == 24
    torch.testing.assert_close(chunked, whole, rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError, match="whole 8 px tokens"):
        ChunkedConvDecoder(dec, 8, core_px=60)


def test_fov_windows_give_exact_key_counts_and_flex_matches_dense(tmp_path):
    checkpoint, _ = make_checkpoint(tmp_path, ramp=True)
    p = Predictor(checkpoint, device="cpu")
    reader = TileReader(p)
    try:
        domain = _domain(p, reader, LARGE)
        assert len(domain.x) == 48
        flex = SearchlightPredictor(p, domain, fov_px=16)
        dense = SearchlightPredictor(p, domain, fov_px=16, dense=True)
        chunked = SearchlightPredictor(p, domain, fov_px=16, conv_chunk_px=16)
        try:
            win, counts = flex.windows, fov_counts(flex.model, 16)
            keep = dense_keep_mask(win)[0, 0].numpy()
            assert not keep.all()
            for s, g in enumerate(flex.grids):
                in_stream = win.stream == s
                # Every query (any stream) sees exactly ny*nx*T keys of stream s, edges included.
                assert (keep[:, in_stream].sum(1) == counts[s][0] * counts[s][1] * g.t).all()
            density = flex.mask_stats["block_density"]
            assert isinstance(density, (float, int)) and density <= 1.0
            assert chunked.conv_chunk == {"chunk_px": 16, "halo_px": 24} and flex.conv_chunk is None
            # The physics prior on its own tiles: 40 px (whole 10 px HRRR cells and 8 px patches) at half-tile stride.
            solver = Predictor(checkpoint, size=40, device="cpu")
            solver_reader = TileReader(solver, skip=("aef",))
            try:
                physics, ntiles = stitch_physics(
                    solver, solver_reader, domain, INIT, 4, tile_px=40, stride=20, blend="interior", scratch=None
                )
            finally:
                solver_reader.close()
            assert physics.shape == (2, len(domain.y), len(domain.x)) and ntiles == 4 and np.isfinite(physics).all()
            sample = flex.read(INIT, 4)
            z = latents(p, 2)
            context = evaluation_dropout_context(p.model, [0], 0, 2, "cpu")
            a, bg_a, _ = flex(sample, physics, z, dropout_context=context)
            b, bg_b, _ = dense(sample, physics, z, dropout_context=context)
            c, _, _ = chunked(sample, physics, z, dropout_context=context)
            np.testing.assert_allclose(a, b, atol=1e-4)
            np.testing.assert_allclose(a, c, atol=1e-4)
            np.testing.assert_allclose(bg_a, bg_b)
            assert np.isfinite(a).all()
        finally:
            flex.close()
            dense.close()
            chunked.close()
    finally:
        reader.close()


def test_registered_background_is_the_same_field_on_a_larger_domain(tmp_path):
    """A spatially varying HRRR field catches lost halos and shifted registration."""
    checkpoint, _ = make_checkpoint(tmp_path, ramp=True)
    predictor = Predictor(checkpoint, device="cpu")
    reader = TileReader(predictor)
    try:
        domain = _domain(predictor, reader, TILE)
        light = SearchlightPredictor(predictor, domain, fov_px=predictor.trained_size)
        larger_domain = _domain(predictor, reader, LARGE)
        larger_light = SearchlightPredictor(predictor, larger_domain, fov_px=predictor.trained_size)
        try:
            sample, larger = light.read(INIT, 4), larger_light.read(INIT, 4)
            assert light.reader.registered
            assert sample["lr_halo"].shape[-2:] == tuple(n + 4 for n in sample["hrrr"].shape[-2:])
            u10 = 2  # bg_lift carries the HRRR child's variables: t2m, td, u10, v10
            for dom, s in ((domain, sample), (larger_domain, larger)):
                expected = 3 + 0.001 * dom.x[None, :] + 0.002 * dom.y[:, None]
                np.testing.assert_allclose(s["bg_lift"][u10, -1].numpy(), expected, atol=0.2)
            # The larger domain keeps the same physical background at the shared pixels, the former edges included.
            ix, iy = np.searchsorted(larger_domain.x, domain.x), np.searchsorted(larger_domain.y, domain.y)
            np.testing.assert_array_equal(larger_domain.x[ix], domain.x)
            shared = larger["bg_lift"][u10, -1].numpy()[np.ix_(iy, ix)]
            np.testing.assert_allclose(shared, sample["bg_lift"][u10, -1].numpy(), atol=1e-3)
        finally:
            light.close()
            larger_light.close()
    finally:
        reader.close()


def test_physics_tiles_start_nw_on_hrrr_edges_and_stay_inside_the_cell_lattice():
    # 100 m fine grid with edges at 0; 3 km HRRR cells with edges at 0 (centres at 1500 m).
    reader = SimpleNamespace(grid_origins=lambda: (np.array([0.0, 0.0]), np.array([1500.0, 1500.0]), 3000.0))
    x = 1200 + (np.arange(3000) + 0.5) * 100  # a 300 km domain starting 1.2 km off an HRRR edge
    y = 900 + (np.arange(3000) + 0.5) * 100
    domain = Domain(x, y, np.ones((3000, 3000), bool), [(0, 0)], 3000, 3000, 100.0, None, "EPSG:3857")
    tiles = physics_tiles(domain, reader, 240, 210)
    west, north = tiles.x[0] - 50, tiles.y[-1] + 50
    assert west == 0 and north == 303000  # outward onto HRRR edges: <= one cell
    assert (tiles.x[-1] + 50) >= x[-1] + 50 and (tiles.y[0] - 50) <= y[0] - 50
    assert len(tiles.x) == len(tiles.y) == 3030  # the extent (3012 px) rounded up to whole cells, not tiles
    ncols = 1 + int(np.ceil((3012 - 240) / 210))
    assert len(tiles.tiles) == ncols * ncols
    # First tile is the NW one; every tile edge is an HRRR edge (30 px); the last column / row
    # is shifted inward onto the lattice edge instead of striding past it.
    j, i = tiles.tiles[0]
    assert i == 0 and j + 240 == len(tiles.y)
    assert all(t[0] % 30 == 0 and t[1] % 30 == 0 for t in tiles.tiles)
    assert all(0 <= t[0] <= 3030 - 240 and 0 <= t[1] <= 3030 - 240 for t in tiles.tiles)
    assert max(t[1] for t in tiles.tiles) == 3030 - 240 and min(t[0] for t in tiles.tiles) == 0
    # Big tiles: a 2 x 2 lattice of 1800 px tiles (stride 1500 would overrun by 1290 px) ends on the edge.
    big = physics_tiles(domain, reader, 1800, 1500)
    assert sorted(big.tiles) == [(0, 0), (0, 1230), (1230, 0), (1230, 1230)] and len(big.x) == 3030
    with pytest.raises(ValueError, match="HRRR cells"):
        physics_tiles(domain, reader, 240, 200)


def test_interior_stitch_at_half_tile_stride_is_a_centre_crop(tmp_path):
    reader = SimpleNamespace(grid_origins=lambda: (np.array([0.0, 0.0]), np.array([1500.0, 1500.0]), 3000.0))

    def stitch(px, offset_m, name):
        x = offset_m + (np.arange(px) + 0.5) * 100
        domain = Domain(x, x, np.ones((px, px), bool), [(0, 0)], px, px, 100.0, None, "EPSG:3857")
        tiles = physics_tiles(domain, reader, 240, 120)
        mosaic = Mosaic(tiles, 1, tmp_path / name, "interior")
        for j, i in tiles.tiles:
            mosaic.add((j, i), np.full((1, 240, 240), j * 10000 + i, np.float32))
        out = mosaic.finish()[0]
        # Every pixel comes from the ONE tile whose centre is nearest (per axis, the lattice being a product): the
        # overlaps are cut at the midpoint between the centres, nothing is blended, edge tiles reach the lattice edge.
        rows, cols = (np.array(sorted({t[k] for t in tiles.tiles})) for k in (0, 1))
        centres = (np.arange(len(tiles.x)) + 0.5)[:, None]
        near_r = rows[np.argmin(np.abs(centres - (rows + 120)[None, :]), axis=1)]
        near_c = cols[np.argmin(np.abs(centres - (cols + 120)[None, :]), axis=1)]
        np.testing.assert_array_equal(out, near_r[:, None] * 10000 + near_c[None, :])
        np.testing.assert_array_equal(mosaic.total, 1)
        return tiles

    # 60 km of whole HRRR cells: a regular 4 x 4 lattice of 240 px tiles at stride 120 (the default, 50 % overlap).
    tiles = stitch(600, 0, "regular")
    assert len(tiles.x) == 600 and len(tiles.tiles) == 16
    # A domain that is not a whole number of strides: the last row / column shifts inward (a 210 px overlap with its
    # neighbour instead of 120); the cut is still the midpoint between the two solve centres, no pixel is averaged.
    tiles = stitch(500, 1200, "shifted")
    assert len(tiles.x) == 540 and max(i for _, i in tiles.tiles) == 300 and min(j for j, _ in tiles.tiles) == 0


def test_full_physics_tile_covers_the_domain_in_one_solve():
    reader = SimpleNamespace(grid_origins=lambda: (np.array([0.0, 0.0]), np.array([1500.0, 1500.0]), 3000.0))
    x = 1200 + (np.arange(3008) + 0.5) * 100
    y = 900 + (np.arange(3008) + 0.5) * 100
    domain = Domain(x, y, np.ones((3008, 3008), bool), [(0, 0)], 3008, 3008, 100.0, None, "EPSG:3857")
    n = full_physics_px(domain, reader, 8)
    # 3008 px + the outward snap = 3021 px, rounded up to whole HRRR cells AND 8 px patches.
    assert n % 30 == 0 and n % 8 == 0 and n == 3120
    tiles = physics_tiles(domain, reader, n, n)
    assert len(tiles.tiles) == 1
    assert tiles.x[-1] + 50 >= x[-1] + 50 and tiles.y[0] - 50 <= y[0] - 50


def test_coarse_window_clamped_at_the_store_edge_is_replicate_padded():
    axis = 1500.0 + 3000.0 * np.arange(100)  # 100 HRRR cells, edges at 0 and 300 km
    window, pads, (first, spacing) = _window_clamped(axis, 150_000.0, 20)  # interior: 20 cells, no pads
    assert pads == (0, 0) and spacing == 3000.0 and first == axis[40]
    assert window.start < axis[40] < window.stop and window.start < axis[59] < window.stop and axis[60] > window.stop
    window, pads, (first, spacing) = _window_clamped(axis, 295_500.0, 20)  # cells 89..108: 9 past the edge
    assert pads == (0, 9) and first == axis[89] and axis[99] < window.stop
    assert len(axis[(axis > window.start) & (axis < window.stop)]) == 11
    with pytest.raises(ValueError, match="beyond data coverage"):
        _window_clamped(axis, 330_000.0, 20)  # fewer than half the cells inside
    patch = torch.arange(11.0).view(1, 1, 1, 11).expand(2, 1, 4, 11)
    padded = _replicate_pad(patch, pads, (0, 0))
    assert padded.shape == (2, 1, 4, 20) and torch.equal(padded[..., 10:], padded[..., 10:11].expand(2, 1, 4, 10))


def test_searchlight_rejects_banded_rope():
    with pytest.raises(ValueError, match="trained wavelength"):
        check_supported(SimpleNamespace(rope_calibration="banded"))
    check_supported(SimpleNamespace(rope_calibration="fixed"))


def test_members_per_checkpoint_follow_the_weights():
    assert allocate_members([1, 1], 64) == [32, 32]
    assert allocate_members([3, 1], 8) == [6, 2]
    assert allocate_members([1, 1, 1], 4) == [2, 1, 1]
    assert allocate_members([100, 1], 4) == [3, 1]  # every checkpoint gets at least one member
    with pytest.raises(ValueError, match="at least one member"):
        allocate_members([1, 1, 1], 2)
    with pytest.raises(ValueError, match="positive"):
        allocate_members([1, 0], 4)


def test_physics_geometry_and_the_product_schedule():
    assert physics_geometry(144, 30, 8) == (240, 120)  # the release geometry: 3 km cells, 8 px patches
    assert physics_geometry(16, 10, 8) == (40, 20)
    assert physics_geometry(144, 30, 8, tile_px=480, stride=90) == (480, 90)
    with pytest.raises(ValueError, match="whole 30 px HRRR cells"):
        physics_geometry(144, 30, 8, stride=100)
    leads = np.arange(8)
    products = requested_products(["2020-01-01T06:00Z", "2020-01-01T00"], leads="2,5")
    assert products == [(INITS[1], 2), (INITS[1], 5), (INITS[0], 2), (INITS[0], 5)]  # initialisation-major
    assert forecast_products(INITS, leads, products, 1, "last") == products
    # valid times instead of leads: the lead is the valid time minus the initialisation
    by_valid = requested_products(["2020-01-01T00", "2020-01-01T06"], valid=["2020-01-01T09:00Z", "2020-01-01T07"])
    assert by_valid == [(INITS[0], 7), (INITS[0], 9), (INITS[1], 1), (INITS[1], 3)]
    with pytest.raises(ValueError, match="not a whole number of hours after"):
        requested_products(["2020-01-01T06"], valid=["2020-01-01T03"])
    with pytest.raises(ValueError, match="either as leads or as valid times"):
        requested_products(["2020-01-01T06"])
    with pytest.raises(ValueError, match="either as leads or as valid times"):
        requested_products(["2020-01-01T06"], leads="1", valid=["2020-01-01T07"])
    with pytest.raises(ValueError, match="each once"):
        requested_products([INITS[0], INITS[0]], leads="2")
    with pytest.raises(ValueError, match="no forecast initialised"):
        forecast_products(INITS, leads, [(pd.Timestamp("2020-01-02"), 2)], 1, "last")
    with pytest.raises(ValueError, match="lacks lead hours"):
        forecast_products(INITS, leads, [(INITS[0], 9)], 1, "last")


def test_forecast_of_a_region_with_two_checkpoints_as_one_ensemble(tmp_path):
    """The driver end to end: two checkpoints (weather-conditioned and global noise) give one 4-member ensemble over
    a region for two initialisations and two leads; the physics mean is solved once for both."""
    a, cfg = make_checkpoint(tmp_path, "vernier_prob_weather_operational", ramp=True, name="a.pt")
    b, _ = make_checkpoint(tmp_path, "vernier_prob_global_operational", ramp=True, name="b.pt")
    region = _region(tmp_path, (2000, 2000, 5200, 4400))  # not square, not on the patch lattice
    seen = []
    opt = OmegaConf.create(
        {"inits": [str(t) for t in INITS], "leads": "2,5", "members": 4, "member_batch": 1, "save_hrrr": True}
    )
    out = run_forecast(
        [(a, 1.0), (b, 1.0)], _paths(cfg), region, tmp_path / "out", opt, torch.device("cpu"), field_sink=seen.append
    )
    fields = xr.open_zarr(out.store)
    assert (
        fields.attrs["complete"] and fields.attrs["inference"] == "searchlight" and fields.attrs["noise_key"] == "init"
    )
    assert [c["members"] for c in fields.attrs["checkpoints"]] == [2, 2]
    assert fields.attrs["physics_tile_px"] == 40 and fields.attrs["physics_stride"] == 20
    n = fields.attrs["domain_px"]
    assert n == 40 and fields.u10.shape == (2, 2, 4, n, n)  # the bounding square on whole 8 px patches
    assert set(fields.data_vars) >= {"t2m", "td", "u10", "v10", "wind_speed", "u10_mean", "u10_std", "domain_mask"}
    mask = fields.domain_mask.values
    assert mask.any() and not mask.all()  # the polygon, not its bounding square
    values = fields.u10.values
    assert np.isfinite(values[..., mask]).all() and np.isnan(values[..., ~mask]).all()
    np.testing.assert_allclose(
        fields.wind_speed.values[..., mask], np.hypot(values, fields.v10.values)[..., mask], atol=1e-4
    )
    assert float(fields.u10_std.values[..., mask].min()) > 0  # the members differ everywhere
    np.testing.assert_allclose(fields.t2m.values[..., mask], 285, atol=2.0)  # physical units (K), near the HRRR input
    assert fields.valid_time.values[1, 1] == np.datetime64("2020-01-01T11")
    with xr.open_zarr(out.store, group="physics") as physics, xr.open_zarr(out.store, group="hrrr") as hrrr:
        assert set(physics.data_vars) == set(hrrr.data_vars) == {"u10", "v10", "wind_speed"}
        y, x = np.meshgrid(fields.y.values, fields.x.values, indexing="ij")
        np.testing.assert_allclose(hrrr.u10.values[0, 0][mask], (3 + 0.001 * x + 0.002 * y)[mask], atol=0.2)
    # One record per product, in schedule order; every lead of an initialisation shares its noise index.
    assert [s["index"] for s in seen] == [0, 1, 2, 3] and [s["lead"] for s in seen] == [2, 5, 2, 5]
    assert seen[0]["noise_index"] == seen[1]["noise_index"] != seen[2]["noise_index"] == seen[3]["noise_index"]
    assert seen[0]["pred_z"].shape == (4, 1, 4, 1, n, n) and seen[0]["member_shares"] == [2, 2]
    assert len(json.loads((tmp_path / "out" / "metrics.json").read_text())) == 4
    with pytest.raises(FileExistsError):
        run_forecast([(a, 1.0)], _paths(cfg), region, tmp_path / "out", opt, torch.device("cpu"))


def test_command_line_runs_a_deterministic_checkpoint_folder(tmp_path, monkeypatch):
    """``python -m vernier.searchlight <folder>``: Vernier-Det gives one field per product; plots are opt-in."""
    from vernier import searchlight

    run_dir = tmp_path / "vernier-det-hrrr-ops"
    run_dir.mkdir()
    checkpoint, cfg = make_checkpoint(run_dir, "vernier_det_operational")
    paths = _paths(cfg)
    region = _region(tmp_path, TILE)
    argv = [str(run_dir), "--region", str(region), "--hrrr", paths["hrrr"], "--terrain", paths["terrain"]]
    argv += ["--embedding", paths["aef"], "--init", "2020-01-01T00", "--leads", "3", "--device", "cpu"]
    searchlight.main([*argv, "--out", str(tmp_path / "det"), "--members", "8", "--physics-mode", "full", "--plots"])
    fields = xr.open_zarr(tmp_path / "det" / "fields.zarr")
    assert fields.u10.shape == (1, 1, 1, 16, 16) and fields.attrs["members"] == 1
    assert fields.attrs["physics_mode"] == "full" and np.isfinite(fields.u10.values).all()
    assert (tmp_path / "det" / "20200101T0000Z_L003" / "images" / "mean" / "u10.png").is_file()
    assert (tmp_path / "det" / "20200101T0000Z_L003" / "images" / "physics" / "quiver.png").is_file()
    assert searchlight.parse_checkpoint(f"{run_dir}:0.25") == (checkpoint, 0.25)
    assert searchlight.parse_checkpoint(str(checkpoint)) == (checkpoint, 1.0)
    with pytest.raises(FileNotFoundError):
        searchlight.parse_checkpoint(str(tmp_path / "missing"))
    monkeypatch.delenv("VERNIER_RELEASE", raising=False)
    with pytest.raises(SystemExit, match="--terrain and --embedding"):  # no internal default for any store
        searchlight.main([str(run_dir), "--region", str(region), "--init", "2020-01-01", "--leads", "3", "--out", "x"])
    # W&B is off unless asked for; when asked, the run is finished with the outcome.
    from unittest.mock import MagicMock

    import wandb

    run = MagicMock()
    monkeypatch.setattr(wandb, "init", lambda **kwargs: run)
    searchlight.main([*argv, "--out", str(tmp_path / "logged"), "--wandb-project", "test"])
    assert run.log.call_count == 1 and run.log.call_args.args[0]["lead"] == 3
    run.finish.assert_called_once_with(exit_code=0)


def test_driver_refuses_bad_requests(tmp_path):
    checkpoint, cfg = make_checkpoint(tmp_path)
    det_dir = tmp_path / "det"
    det_dir.mkdir()
    det, _ = make_checkpoint(det_dir, "vernier_det_operational")
    region = _region(tmp_path, LARGE)
    base = {"inits": [str(INIT)], "leads": "3", "members": 2}
    cpu = torch.device("cpu")

    def run(checkpoints=((checkpoint, 1.0),), name="o", **changes):
        return run_forecast(
            list(checkpoints), _paths(cfg), region, tmp_path / name, OmegaConf.create({**base, **changes}), cpu
        )

    with pytest.raises(ValueError, match="noise_key"):
        run(noise_key="lead")
    with pytest.raises(ValueError, match="Unknown Searchlight option"):
        run(noise="init")
    with pytest.raises(ValueError, match="domain_max_pixels"):
        run(domain_max_pixels=100)
    with pytest.raises(ValueError, match="deterministic checkpoint cannot join"):
        run(checkpoints=((checkpoint, 1.0), (det, 1.0)))
    with pytest.raises(ValueError, match="no forecast initialised"):
        run(inits=["2021-06-01"])
    assert not (tmp_path / "o").exists()
    assert pd.Timestamp(INIT) == INITS[0]
