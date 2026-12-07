"""Searchlight forecasts over a region: the products, the member noise, and the loop that writes the fields.

For every forecast product (an initialisation and a lead hour) the physics mean is solved on its own tiles and
stitched, then each checkpoint runs ONE masked forward over the whole domain for its share of the members
(:class:`~vernier.inference.searchlight.SearchlightPredictor`). The members go to ``fields.zarr``
(:class:`~vernier.inference.output.Output`). See docs/searchlight.md.
"""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from vernier.inference.geometry import parse_leads, read_region, region_box, time_window, utc_time

DOMAIN_ID = "region"  # the domain's name in the noise key: one region per run
NOISE_KEYS = ("init", "frame", "domain")
PHYSICS_BLENDS = ("interior", "linear", "uniform")
# Top-level config keys the physics mean depends on, besides the data children.
_PHYSICS_CFG_KEYS = (
    "prior",
    "phys_head",
    "hrrr_wind_frame",
    "terrain_frame",
    "hrrr_registered",
    "hrrr_lift",
    "grid_registration",
    "residual_mode",
    "residual_stats_name",
    "target_res_px",
    "forecast_corrector",
)


def noise_seed_index(opt, index: int, cell, init) -> int:
    """The sample index that seeds a product's member stochasticity: the member latents and the member-dropout
    masks both use it. ``opt.noise_key``:

    * ``init`` (default): one draw per domain and forecast initialisation. Every lead of a forecast shares member
      k's noise AND dropout mask, so a member is one coherent scenario in time.
    * ``frame``: the product's schedule index, a fresh draw per initialisation and lead. A member's number then
      means nothing from one lead to the next.
    * ``domain``: one draw per domain, for every initialisation and lead.

    Scores of a single hour are the same under every key; only the behaviour over time changes."""
    key = str(opt.get("noise_key", "init") or "init")
    if key == "frame":
        return int(index)
    if key not in ("init", "domain"):
        raise ValueError(f"noise_key must be frame, init or domain, got {key!r}")
    ident = f"{cell}|{pd.Timestamp(init).isoformat()}" if key == "init" else f"{cell}"
    return int.from_bytes(hashlib.blake2b(ident.encode(), digest_size=4).digest(), "little") & 0x7FFFFFFF


def member_context(model, indices, seed: int, members: int, device, *, member_offset: int):
    """Indexed member-dropout masks for a chunk of a domain ensemble; None when the checkpoint has no
    evaluation-time member dropout (deterministic and dropout-off models)."""
    from vernier.models.member_dropout import indexed_member_context

    raw = getattr(model, "module", model)
    dropout = getattr(raw, "dropout_config", None)
    if dropout is None or dropout.p == 0 or dropout.eval == "off":
        return None
    return indexed_member_context(indices, seed, members, device, member_offset=member_offset)


def member_noise(opt, model, rank: int, index: int, init, members: int, device, *, first: int = 0, last=None):
    """``(latents, dropout context, noise index)`` of members ``first .. last-1`` of the ``members``-member ensemble
    for the product at schedule position ``index`` of the forecast started at ``init``.

    The latents are ``(last - first, 1, rank)``. Member k has the same latent and the same mask whichever chunk
    it is generated in. With several checkpoints each one takes its own range of member numbers."""
    from vernier.eval_metrics import _indexed_fgn_latents

    last = members if last is None else last
    noise_index = noise_seed_index(opt, index, DOMAIN_ID, init)
    latents = _indexed_fgn_latents(torch.tensor([noise_index]), int(opt.seed), int(rank), members, device)
    context = member_context(model, [noise_index], int(opt.seed), last - first, device, member_offset=first)
    return latents[first:last], context, noise_index


def allocate_members(weights, total: int) -> list[int]:
    """Members per checkpoint of a multi-checkpoint ensemble from the mix weights: proportional, largest-remainder
    rounding, every checkpoint at least one member (so ``total`` must be >= the number of checkpoints)."""
    w = np.asarray([float(x) for x in weights], dtype=np.float64)
    if len(w) == 0 or (w <= 0).any():
        raise ValueError("ensemble weights must be positive")
    if total < len(w):
        raise ValueError(f"members={total} cannot give each of {len(w)} checkpoints at least one member")
    raw = w / w.sum() * total
    counts = np.maximum(np.floor(raw).astype(int), 1)
    order = list(np.argsort(-(raw - np.floor(raw))))
    i = 0
    while counts.sum() != total:
        j = order[i % len(order)]
        if counts.sum() < total:
            counts[j] += 1
        elif counts[j] > 1:
            counts[j] -= 1
        i += 1
    return [int(c) for c in counts]


def physics_geometry(trained_px: int, coarse_ratio: int, patch_px: int, tile_px: int = 0, stride: int = 0):
    """The physics tiling: the tile rounded up to whole HRRR cells AND patches (144 -> 240 px for 3 km cells and
    8 px patches), the stride half of it in whole cells (120 px) unless given."""
    multiple = math.lcm(coarse_ratio, patch_px)
    requested = int(tile_px or 0) or int(trained_px)
    tile = max(multiple, ((requested + multiple - 1) // multiple) * multiple)
    stride = int(stride or 0) or max(coarse_ratio, (tile // 2) // coarse_ratio * coarse_ratio)
    if stride % coarse_ratio or not 0 < stride <= tile:
        raise ValueError(f"physics stride must be whole {coarse_ratio} px HRRR cells and <= the {tile} px tile")
    return tile, stride


def _physics_key(cfg) -> str:
    """Fingerprint of everything the physics mean depends on, so several checkpoints solve it once per recipe."""
    parts: dict[str, Any] = {}
    for k in _PHYSICS_CFG_KEYS:
        value = cfg.get(k)
        parts[k] = OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value
    parts["children"] = {
        name: OmegaConf.to_container(child, resolve=True)
        for name, child in cfg.dataset.datasets.items()
        if not str(child._target_).endswith("StationDataset")
    }
    return json.dumps(parts, sort_keys=True, default=str)


def domain_size_report(domain, light, members: int, member_batch: int) -> str:
    """One line per domain: pixels, tokens, block-mask sparsity and a ROUGH bf16 activation estimate for one
    member chunk (tokens x width x 2 B x ~14 live tensors), plus the int32 hazard for flex_attention."""
    tokens = int(light.mask_stats.get("tokens", 0))
    width = next((m.in_features for m in light.model.blocks[0].modules() if isinstance(m, torch.nn.Linear)), 0)
    est_gb = tokens * width * 2 * 14 * max(1, min(members, member_batch)) / 1e9
    hazard = " INT32-HAZARD(q/k/v > 2^31 elements)" if tokens * width > 2**31 else ""
    precision = "fp32" if getattr(light, "attn_fp32", None) else "bf16"
    decoder = f", conv decoder chunks {light.conv_chunk}" if getattr(light, "conv_chunk", None) else ""
    return (
        f"[searchlight] domain {len(domain.x)} x {len(domain.y)} px, {tokens} tokens, width {width}, "
        f"{light.mask_stats}, attention {precision}{decoder}, members {members} in chunks of {member_batch}: "
        f"~{est_gb:.0f} GB bf16 activations per chunk (rough){hazard}"
    )


def requested_products(inits, leads=None, valid=None) -> list[tuple[pd.Timestamp, int]]:
    """The schedule: ``(init, lead)`` for every requested product, initialisation-major. A product is its position
    in this list (``noise_key=frame`` seeds from it).

    Give the hours either as ``leads`` (a comma list or an inclusive ``start:stop[:step]`` range, applied to every
    initialisation) or as ``valid`` times (UTC; the lead is the valid time minus the initialisation)."""
    wanted = [utc_time(t) for t in inits]
    if not wanted or len(set(wanted)) != len(wanted):
        raise ValueError("Give at least one forecast initialisation, each once")
    if bool(leads) == bool(valid):
        raise ValueError("Give the forecast hours either as leads or as valid times")
    if leads:
        hours = parse_leads(str(leads))
        return [(init, lead) for init in wanted for lead in hours]
    products = []
    for init in wanted:
        for when in sorted({utc_time(t) for t in valid}):
            lead = (when - init) / pd.Timedelta(hours=1)
            if lead < 0 or lead != int(lead):
                raise ValueError(f"Valid time {when} is not a whole number of hours after the initialisation {init}")
            products.append((init, int(lead)))
    return products


def forecast_products(store_inits, store_leads, products, frames, ref_frame) -> list[tuple[pd.Timestamp, int]]:
    """``products`` checked against the HRRR store: raises when it lacks an initialisation or a lead hour of a
    product's conditioning window."""
    have_inits = {pd.Timestamp(t) for t in pd.DatetimeIndex(store_inits)}
    have_leads = {int(x) for x in np.asarray(store_leads)}
    missing = sorted({str(init) for init, _ in products if init not in have_inits})
    if missing:
        raise ValueError(f"The HRRR store has no forecast initialised at {missing}")
    for init, lead in products:
        _, _, first = time_window(init, lead, frames, ref_frame)
        if not set(range(first, first + frames)) <= have_leads:
            raise ValueError(f"The HRRR store lacks lead hours {first}..{first + frames - 1} needed for lead {lead}")
    return list(products)


def save_product_npz(path, fields, background, physics, domain, variables, init, lead) -> Path:
    """One forecast hour as an ``.npz`` file, cut to the bounding box of the region.

    Arrays: ``members`` ``(member, variable, y, x)``, ``mean`` and ``spread`` (standard deviation over the members)
    ``(variable, y, x)``, ``background`` (HRRR interpolated to the grid, same variables), ``physics`` (the u and v of
    the physics prior), ``mask`` (inside the region), ``x`` and ``y`` (projected metres), ``variables``,
    ``init_time``, ``lead_hour``, ``valid_time`` and ``crs``."""
    rows, cols = np.flatnonzero(domain.mask.any(axis=1)), np.flatnonzero(domain.mask.any(axis=0))
    ys, xs = slice(int(rows.min()), int(rows.max()) + 1), slice(int(cols.min()), int(cols.max()) + 1)
    members = np.asarray(fields[..., ys, xs], np.float32)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        members=members,
        mean=members.mean(0),
        spread=members.std(0),
        background=np.asarray(background[..., ys, xs], np.float32),
        physics=np.asarray(physics[..., ys, xs], np.float32),
        mask=domain.mask[ys, xs],
        x=domain.x[xs],
        y=domain.y[ys],
        variables=np.asarray(list(variables)),
        init_time=str(init),
        lead_hour=int(lead),
        valid_time=str(init + pd.Timedelta(hours=int(lead))),
        crs=domain.crs,
    )
    return path


def default_options():
    """The options of :func:`run_forecast` and their defaults."""
    return OmegaConf.create(
        {
            "inits": [],  # forecast initialisations (UTC)
            "leads": None,  # output lead hours: a comma list or an inclusive start:stop[:step] range
            "valid": [],  # or the valid times (UTC) to produce; give leads or valid, not both
            "members": 32,  # ensemble size (a deterministic checkpoint always gives one field)
            "member_batch": 4,  # members per forward
            "seed": 1234,  # selects the ensemble: the member latents and dropout masks are functions of it
            "noise_key": "init",  # init | frame | domain: what seeds the member noise and dropout masks
            "ema": True,  # use the checkpoint's EMA weights
            "fov_px": 0,  # attention field of view; 0 = the trained tile
            "physics_mode": "tiled",  # tiled | full
            "physics_tile_px": 0,  # 0 = the trained tile rounded up to whole HRRR cells and patches
            "physics_stride": 0,  # 0 = half the physics tile, in whole HRRR cells
            "physics_blend": "interior",  # interior | linear | uniform
            "physics_tile_batch": 8,  # physics tiles per solve
            "attn_fp32": None,  # None keeps the checkpoint's attention precision
            "conv_chunk_px": 0,  # decode in exact spatial chunks of this many px (0 = the whole domain at once)
            "conv_halo_px": None,
            "domain_max_pixels": 0,  # refuse larger domains (0 = no cap)
            "save_hrrr": False,  # also store the HRRR wind background in fields.zarr
            "save_npz": False,  # also write one .npz per forecast hour (members, mean, spread, HRRR, physics)
            "plots": False,  # render PNG maps and spectra of every product
            "plot_members": False,  # with plots: every member, not only member 0
        }
    )


def run_forecast(checkpoints, paths, region, output, opt, device, *, field_sink=None, tracker=None):
    """Searchlight forecasts of ``checkpoints`` over ``region``, written to the new folder ``output``.

    ``checkpoints``: ``[(path of a .pt file, weight), ...]``. Several checkpoints form ONE ensemble: the members
    are split in proportion to the weights and each checkpoint generates its own range of member numbers.
    ``paths``: ``{data child: store}`` for the HRRR forecast, terrain and embedding stores.
    ``region``: a GeoJSON polygon in EPSG:4326, a projected shapely polygon in the reader's CRS, or
    ``{"lat": .., "lon": .., "size_km": ..}`` for a centre box; the model runs on its bounding square and the
    output keeps the polygon.
    ``opt``: the options (:func:`default_options`). ``field_sink`` is called once per product with that product's
    fields by reference (it must copy what it keeps). ``tracker`` is called with ``(label, timing)``.
    Returns the :class:`~vernier.inference.output.Output`."""
    from vernier.data.fm_loader import select_frames
    from vernier.data.transforms import denormalize
    from vernier.inference.data import TileReader, axis_window
    from vernier.inference.model import Predictor, load_checkpoint_snapshot
    from vernier.inference.output import Output
    from vernier.inference.searchlight import (
        SearchlightPredictor,
        full_physics_px,
        physics_tiles,
        searchlight_domain,
        stitch_physics,
    )
    from vernier.inference.static import check_coverage, embedding_year

    unknown = sorted(set(opt) - set(default_options()))
    if unknown:
        raise ValueError(f"Unknown Searchlight option(s) {unknown}; known {sorted(default_options())}")
    opt = OmegaConf.merge(default_options(), opt)
    if str(opt.noise_key) not in NOISE_KEYS:
        raise ValueError(f"noise_key must be one of {NOISE_KEYS}, got {opt.noise_key!r}")
    if str(opt.physics_blend) not in PHYSICS_BLENDS or str(opt.physics_mode) not in ("tiled", "full"):
        raise ValueError("physics_blend must be interior, linear or uniform; physics_mode tiled or full")
    if min(int(opt.members), int(opt.member_batch)) < 1:
        raise ValueError("members and member_batch must be positive")
    output = Path(output)
    if (output / "fields.zarr").exists():
        raise FileExistsError(f"Output already exists: {output}")
    requested = requested_products(opt.inits, opt.leads, opt.valid)
    mix = [(Path(p), float(w)) for p, w in checkpoints]
    snapshots = [load_checkpoint_snapshot(p) for p, _ in mix]
    predictors = [
        Predictor(path, device=str(device), ema=bool(opt.ema), snapshot=snap, paths=paths)
        for (path, _), snap in zip(mix, snapshots)
    ]
    predictor = predictors[0]
    if len(predictors) > 1:
        for extra in predictors[1:]:
            if extra.variables != predictor.variables or extra.trained_size != predictor.trained_size:
                raise ValueError("the checkpoints of one ensemble must share the output variables and the tile size")
        if not all(p.ensemble for p in predictors):
            raise ValueError("a deterministic checkpoint cannot join an ensemble; run it alone (one member)")
    if not all(bool(p.cfg.get("hrrr_registered", False)) for p in predictors):
        raise NotImplementedError("Searchlight forecasts need hrrr_registered checkpoints (every released one is)")
    with ExitStack() as stack:
        reader = TileReader(predictor, skip=("aef",))  # the grids and the HRRR store's products; reads no tile
        stack.callback(reader.close)
        if isinstance(region, dict):
            polygon = region_box(region["lat"], region["lon"], region["size_km"], reader.crs)
        elif isinstance(region, (str, Path)):
            polygon = read_region(Path(region).expanduser(), reader.crs)
        else:
            polygon = region
            if polygon is None or polygon.is_empty or not polygon.is_valid or polygon.geom_type not in {"Polygon", "MultiPolygon"}:
                raise ValueError("Region must be a valid, nonempty polygon")
        fine, coarse, coarse_res = reader.grid_origins()
        patch_px = int(predictor.model.stream_infos[0].patch[-1])
        domain = searchlight_domain(
            polygon, reader.crs.to_wkt(), reader.res_m, fine, coarse, coarse_res, predictor.trained_size, patch_px
        )
        limit = int(opt.domain_max_pixels)  # 0 = no cap
        if limit > 0 and len(domain.x) * len(domain.y) > limit:
            raise ValueError(
                f"The region needs {len(domain.x)} x {len(domain.y)} pixels; exceeds domain_max_pixels={limit}. "
                "No smaller region was substituted."
            )
        schedule = forecast_products(
            reader.hrrr._dataset.init_time.values,
            reader.hrrr._dataset.lead_hour.values,
            requested,
            predictor.frames,
            predictor.ref_frame,
        )
        inits = list(dict.fromkeys(init for init, _ in schedule))
        leads = sorted({lead for _, lead in schedule})
        members = int(opt.members) if predictor.ensemble else 1
        shares = allocate_members([w for _, w in mix], members) if len(mix) > 1 else [members]
        offsets = [int(o) for o in np.cumsum([0] + shares[:-1])]
        # The physics mean: `tiled` = training-size tiles (or physics_tile_px) at physics_stride (default half the
        # tile) stitched per physics_blend (default interior: every pixel from the solve whose centre is nearest);
        # `full` = ONE solve over the domain. Several checkpoints solve it once per distinct physics recipe.
        ratio = int(round(coarse_res / reader.res_m))
        tile_px, stride = physics_geometry(
            predictor.trained_size, ratio, patch_px, int(opt.physics_tile_px or 0), int(opt.physics_stride or 0)
        )
        if str(opt.physics_mode) == "full":
            tile_px = stride = full_physics_px(domain, reader, patch_px)
        physics_keys = [_physics_key(p.cfg) for p in predictors]
        key_first: dict[str, int] = {}
        for i, key in enumerate(physics_keys):
            key_first.setdefault(key, i)
        physics_cache: dict[str, tuple[Any, Any]] = {}

        def physics_for(key: str) -> tuple[Any, Any]:
            """The physics predictor and reader of recipe ``key`` at the physics tile size (built once)."""
            if key not in physics_cache:
                i = key_first[key]
                physics = predictors[i]
                if tile_px != physics.size:
                    physics = Predictor(
                        mix[i][0],
                        size=tile_px,
                        device=str(device),
                        ema=bool(opt.ema),
                        snapshot=snapshots[i],
                        paths=paths,
                    )
                # Its own reader without the embedding: the mean solve never reads it.
                physics_reader = TileReader(physics, skip=("aef",))
                stack.callback(physics_reader.close)
                physics_cache[key] = (physics, physics_reader)
            return physics_cache[key]

        fov_px = int(opt.fov_px or 0) or predictor.trained_size
        lights = []
        for pred in predictors:
            lights.append(
                SearchlightPredictor(
                    pred,
                    domain,
                    fov_px=fov_px,
                    attn_fp32=opt.attn_fp32,
                    conv_chunk_px=int(opt.conv_chunk_px or 0),
                    conv_halo_px=opt.conv_halo_px,
                )
            )
            stack.callback(lights[-1].close)
        light = lights[0]
        print(domain_size_report(domain, light, members, int(opt.member_batch)), flush=True)
        # Static coverage, before anything is read: the terrain under the physics tiles (with its halo) and the
        # embedding under the domain, in the year the loader's rule picks for each valid time.
        lattice = physics_tiles(domain, reader, tile_px, stride)
        margin = (max(reader.halo_px.values(), default=0) + 0.49) * reader.res_m
        x0, x1 = min(lattice.x[0], domain.x[0]), max(lattice.x[-1], domain.x[-1])
        y0, y1 = min(lattice.y[0], domain.y[0]), max(lattice.y[-1], domain.y[-1])
        coverage = {
            "terrain": check_coverage(
                reader.terrain,
                slice(x0 - margin, x1 + margin),
                slice(y0 - margin, y1 + margin),
                "terrain",
                to_lonlat=reader.to_lonlat,
            )
        }
        years: dict[str, int] = {}
        embedding = light.reader.children.get("aef")
        if embedding is not None:
            centre = domain.centre((0, 0))
            xs = axis_window(embedding._dataset[embedding.x_dim].values, centre[0], len(domain.x))
            ys = axis_window(embedding._dataset[embedding.y_dim].values, centre[1], len(domain.y))
            for init, lead in schedule:
                start, _, _ = time_window(init, lead, predictor.frames, predictor.ref_frame)
                year = embedding_year(embedding, start)
                if year is not None and year not in years.values():
                    coverage[f"embedding_{year}"] = check_coverage(
                        embedding, xs, ys, "embedding", year=year, to_lonlat=reader.to_lonlat
                    )
                if year is not None:
                    years[str(init + pd.Timedelta(hours=lead))] = year
        print(f"[static] every chunk the domain needs is stored: {coverage}; embedding year {years}", flush=True)
        variables = predictor.variables + predictor.derived
        wind = ("u10", "v10", "wind_speed")
        hr_variables = list(next(iter(predictor.cfg.dataset.datasets.hrrr.data_vars.values())))
        provenance = {
            "inference": "searchlight",
            "checkpoints": [
                {"path": str(p.absolute()), "weight": w, "members": m, "sha256": s["checkpoint_sha256"]}
                for (p, w), m, s in zip(mix, shares, snapshots)
            ],
            "ema": bool(opt.ema),
            "members": members,
            "seed": int(opt.seed),
            "noise_key": str(opt.noise_key),
            "trained_tile_size": predictor.trained_size,
            "domain_px": len(domain.x),
            "embedding_year": years,
            "fov_px": fov_px,
            "physics_mode": str(opt.physics_mode),
            "physics_tile_px": tile_px,
            "physics_stride": stride,
            "physics_blend": str(opt.physics_blend),
            "attention": dict(light.mask_stats),
            "grid_resolution_m": reader.res_m,
            "data": {str(k): str(v) for k, v in paths.items()},
        }
        out = Output(output, domain, inits, leads, members, variables, provenance)
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="searchlight-")))
        for index, (init, lead) in enumerate(schedule):
            started = time.monotonic()
            label = f"{init.strftime('%Y%m%dT%H%MZ')}_L{lead:03d}"
            means: dict[str, Any] = {}
            ntiles = 0
            for key in dict.fromkeys(physics_keys):
                physics, physics_reader = physics_for(key)
                means[key], ntiles = stitch_physics(
                    physics,
                    physics_reader,
                    domain,
                    init,
                    lead,
                    tile_px=tile_px,
                    stride=stride,
                    blend=str(opt.physics_blend),
                    scratch=scratch / "physics",
                    tile_batch=int(opt.physics_tile_batch),
                )
            physics_seconds = time.monotonic() - started
            parts = []
            batch = bg_uv = result = None
            noise_index = noise_seed_index(opt, index, DOMAIN_ID, init)
            for i, (pred, other) in enumerate(zip(predictors, lights)):
                sample = other.read(init, lead)
                for first in range(offsets[i], offsets[i] + shares[i], int(opt.member_batch)):
                    last = min(first + int(opt.member_batch), offsets[i] + shares[i])
                    latents, context, _ = member_noise(
                        opt, other.model, pred.rank, index, init, members, device, first=first, last=last
                    )
                    other_result, other_batch, other_bg = other(
                        sample, means[physics_keys[i]], latents, return_result=True, dropout_context=context
                    )
                    parts.append(other_result["final_z"].float().cpu())
                    if batch is None:  # the first checkpoint supplies the background the residuals are added to
                        batch, bg_uv, result = other_batch, other_bg, other_result
                del sample
            assert batch is not None and result is not None and bg_uv is not None
            pred_z = torch.cat(parts, 0)  # (K, 1, V, 1, H, W) in residual z-space
            # The HRRR background on the output grid in physical units: the loader's lift of every variable, with
            # the wind pair taken from the model's own background (the same field).
            background = select_frames(batch["bg_lift"].float(), 1, predictor.ref_frame)
            background = background[:, [hr_variables.index(v) for v in predictor.variables]]
            for c, name in enumerate(("u10", "v10")):
                background[:, predictor.variables.index(name)] = bg_uv[:, c]
            background = background.cpu()
            physical = denormalize(pred_z, predictor.cfg.residual_stats_name, predictor.variables, dim=2)
            fields = predictor.add_derived((physical + background.unsqueeze(0))[:, 0, :, 0].numpy())  # (K, V, H, W)
            mean = np.asarray(means[physics_keys[0]], np.float32)
            slot = (inits.index(init), leads.index(lead))
            out.write(slot, fields, label)
            out.write_single("physics", slot, np.concatenate([mean, np.hypot(*mean)[None]]), wind)
            hrrr = predictor.add_derived(background[0, :, 0].numpy())  # (V, H, W), HRRR on the output grid
            if bool(opt.save_hrrr) or bool(opt.plots):
                out.write_single("hrrr", slot, hrrr[[variables.index(v) for v in wind]], wind)
            if bool(opt.save_npz):
                save_product_npz(output / label / "fields.npz", fields, hrrr, mean, domain, variables, init, lead)
            timing = {
                "index": index,
                "noise_index": noise_index,
                "init": str(init),
                "lead": lead,
                "valid_time": str(init + pd.Timedelta(hours=lead)),
                "physics_tiles": ntiles,
                "physics_seconds": physics_seconds,
                "seconds": time.monotonic() - started,
                "members": members,
                "member_shares": shares,
            }
            out.record(label, timing)
            if tracker is not None:
                tracker(label, timing)
            print(f"[{label}] {timing}", flush=True)
            if field_sink is not None:
                field_sink(
                    {
                        **timing,
                        "init": init,
                        "domain": domain,
                        "variables": list(variables),
                        "fields": fields,
                        "pred_z": pred_z,
                        "base_z": result["base_z"],
                        "background": background,
                        "physics": mean,
                        "reader": light.reader,
                    }
                )
            del pred_z, parts, physical, fields, background, batch, result, means
        if bool(opt.plots):
            for _ in out.render(plot_members=bool(opt.plot_members)):
                pass
        out.complete()
        print(f"[done] {output}", flush=True)
        return out
