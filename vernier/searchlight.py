"""Searchlight: forecast a whole region with one masked forward per forecast hour.

    python -m vernier.searchlight /models/vernier-prob-hrrr-ops \\
        --data /data/vernier-training_v1.zarr --region region.geojson \\
        --init 2025-01-07T00 --valid 2025-01-07T15 --members 32 --out /scratch/topanga

A checkpoint is a folder holding ``final.pt`` (and ``cfg.yaml``), or a ``.pt`` file. Several checkpoints form one
ensemble. The HRRR forecast is downloaded from the public archive; terrain and embedding are read from the data
release. The members are written to ``<out>/fields.zarr``. See docs/searchlight.md.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

from vernier.inference.searchlight_forecast import (
    NOISE_KEYS,
    PHYSICS_BLENDS,
    default_options,
    requested_products,
    run_forecast,
)

try:
    from dotenv import load_dotenv

    load_dotenv()  # VERNIER_RELEASE from a .env file, as the trainer reads it
except ImportError:
    pass


def parse_checkpoint(entry: str) -> tuple[Path, float]:
    """``PATH[:WEIGHT]`` -> ``(checkpoint file, weight)``. A folder stands for its ``final.pt``; the weight
    defaults to 1."""
    text = str(entry).strip()
    head, sep, tail = text.rpartition(":")
    weight = 1.0
    if sep and head and re.fullmatch(r"[0-9]*\.?[0-9]+(e-?[0-9]+)?", tail or ""):
        text, weight = head, float(tail)
        if weight <= 0:
            raise ValueError(f"checkpoint {entry!r}: the weight must be positive")
    path = Path(text).expanduser()
    if path.is_dir():
        path = path / "final.pt"
    if not path.is_file():
        raise FileNotFoundError(f"No checkpoint at {path}")
    return path, weight


def static_paths(args) -> dict[str, str]:
    """The terrain and embedding stores: ``--terrain`` / ``--embedding``, else those of the data release
    (``--data`` or ``$VERNIER_RELEASE``)."""
    from vernier.inference.static import release_static

    release = args.data or os.environ.get("VERNIER_RELEASE")
    defaults = release_static(release) if release else {}
    paths = {"terrain": args.terrain or defaults.get("terrain"), "aef": args.embedding or defaults.get("aef")}
    missing = [flag for flag, name in (("--terrain", "terrain"), ("--embedding", "aef")) if not paths[name]]
    if missing:
        raise SystemExit(
            f"No store for {' and '.join(missing)}: give the data release with --data (or set VERNIER_RELEASE), "
            "whose static/ folder holds terrain and embedding, or pass the stores themselves."
        )
    return {k: str(v) for k, v in paths.items()}


def fetched_hrrr(checkpoints, products, cache: Path) -> str:
    """Download the HRRR fields the checkpoints read for ``products`` and build the forecast store in ``cache``."""
    import torch

    from vernier.inference import hrrr_fetch

    hrrr_fetch.check_decoder()
    variables: list[str] = []
    frames, ref_frame = 1, None
    for path, _ in checkpoints:
        cfg = OmegaConf.create(torch.load(path, map_location="cpu", weights_only=False)["cfg"])
        variables += [v for v in hrrr_fetch.model_variables(cfg) if v not in variables]
        frames = max(frames, *(int(inp.size[1]) for inp in cfg.model.inputs.values()))
        ref_frame = cfg.data.get("ref_frame")
    files = hrrr_fetch.window_leads(products, frames, ref_frame)
    print(f"[hrrr] {len(files)} forecast file(s) from {hrrr_fetch.AWS_BASE}: {', '.join(variables)}", flush=True)
    return str(hrrr_fetch.build_store(files, cache, cache / "hrrr_forecast.zarr", variables))


def _latest_candidates(now=None, lookback: int = 8) -> list[pd.Timestamp]:
    stamp = pd.Timestamp.utcnow().floor("h") if now is None else pd.Timestamp(now).floor("h")
    if stamp.tz is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return [stamp - pd.Timedelta(hours=back) for back in range(int(lookback) + 1)]


def _cycle_leads(init, leads, valid):
    """Leads requested for one initialisation, or None when this init cannot serve the request."""
    try:
        products = requested_products([str(pd.Timestamp(init))], leads, list(valid or []))
    except ValueError:
        return None
    return sorted({int(lead) for _, lead in products})


def resolve_latest_init(args) -> pd.Timestamp:
    """Resolve ``--latest`` to a concrete initialisation, optionally waiting for products to appear."""
    from vernier.inference import hrrr_fetch

    if args.hrrr:
        raise ValueError("--latest cannot be used with --hrrr (latest resolves archive products)")
    candidates = _latest_candidates(lookback=args.lookback)
    if not candidates:
        raise ValueError("No candidate initialisations to scan")
    eligible: list[tuple[pd.Timestamp, list[int]]] = []
    for init in candidates:
        leads = _cycle_leads(init, args.leads, args.valid)
        if leads and max(leads) <= hrrr_fetch.cycle_length(init):
            eligible.append((init, leads))
    if not eligible:
        raise FileNotFoundError(f"No cycle in the last {int(args.lookback)} h can satisfy this request")
    # --wait means: take the newest cycle that could satisfy the request, then poll for publication.
    if args.wait is not None:
        # Prefer an already-available cycle; only wait when none are complete yet.
        for init, leads in eligible:
            if all(hrrr_fetch.idx_available(init, lead) for lead in leads):
                return init
        for init, leads in eligible:
                print(f"[hrrr] waiting for latest cycle {init:%Y-%m-%d %H} UTC leads {leads}", flush=True)
                hrrr_fetch.wait_for_products(init, leads, timeout=args.wait, interval=args.poll_interval)
                return init
    if args.leads:
        leads = eligible[0][1]
        if not leads:
            raise ValueError("Invalid --leads request")
        return hrrr_fetch.latest_cycle(leads, lookback=args.lookback)
    for init, leads in eligible:
        if all(hrrr_fetch.idx_available(init, lead) for lead in leads):
            return init
    raise FileNotFoundError(f"No available cycle in the last {int(args.lookback)} h satisfies the requested valid times")


def resolve_region(args):
    has_region = args.region is not None
    has_lat = args.lat is not None
    has_lon = args.lon is not None
    has_size = args.size_km is not None
    if has_region and (has_lat or has_lon or has_size):
        raise ValueError("Use either --region or --lat/--lon/--size-km, not both")
    if not has_region and not (has_lat and has_lon and has_size):
        raise ValueError("Give --region, or all of --lat, --lon and --size-km")
    if has_region:
        return args.region
    if float(args.size_km) <= 0:
        raise ValueError("--size-km must be positive")
    return {"lat": float(args.lat), "lon": float(args.lon), "size_km": float(args.size_km)}


def expand_out(out: Path, inits: list[str]) -> Path:
    text = str(out)
    if "{init}" not in text:
        return out
    wanted = sorted({pd.Timestamp(t) for t in inits})
    if len(wanted) != 1:
        raise ValueError("--out contains {init} but this request has multiple initialisations")
    return Path(text.replace("{init}", wanted[0].strftime("%Y%m%dT%HZ")))


def parser() -> argparse.ArgumentParser:
    d = default_options()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "checkpoint",
        nargs="+",
        metavar="CHECKPOINT[:WEIGHT]",
        help="a checkpoint folder (its final.pt) or a .pt file; several form one ensemble, the members split in "
        "proportion to the weights (default 1 each)",
    )
    p.add_argument("--region", type=Path, help="GeoJSON polygon in EPSG:4326 (longitude, latitude)")
    p.add_argument("--lat", type=float, help="center latitude of a square domain (EPSG:4326)")
    p.add_argument("--lon", type=float, help="center longitude of a square domain (EPSG:4326)")
    p.add_argument("--size-km", type=float, help="square domain side length in kilometres (on the HRRR grid)")
    p.add_argument("--init", action="append", help="HRRR initialisation (UTC); repeat for more")
    p.add_argument("--latest", action="store_true", help="resolve the latest cycle available on the public archive")
    p.add_argument("--valid", action="append", help="valid time to forecast (UTC); repeat for more")
    p.add_argument("--leads", help="or the lead hours: 6,12,18 or an inclusive range 1:24[:step]")
    p.add_argument("--out", type=Path, required=True, help="output folder (a finished one is never overwritten)")
    p.add_argument(
        "--wait",
        nargs="?",
        const=3600.0,
        type=float,
        help="with --latest: wait this many seconds for requested leads to be published (default when set: 3600)",
    )
    p.add_argument("--poll-interval", type=float, default=60.0, help="seconds between archive checks while waiting")
    p.add_argument("--lookback", type=int, default=8, help="hours to scan backwards when resolving --latest")
    p.add_argument("--skip-existing", action="store_true", help="exit 0 when <out>/fields.zarr already exists")
    p.add_argument("--data", help="the data release, for terrain and embedding (default: $VERNIER_RELEASE)")
    p.add_argument("--terrain", help="terrain store (Zarr, 100 m) instead of the data release's")
    p.add_argument("--embedding", help="OlmoEarth embedding store (Zarr, 100 m) instead of the data release's")
    p.add_argument("--hrrr", help="an HRRR forecast store (Zarr) to read instead of downloading")
    p.add_argument("--hrrr-cache", type=Path, help="folder for the downloaded HRRR files (default: <out>/hrrr_cache)")
    p.add_argument("--members", type=int, default=d.members, help="ensemble size (Vernier-Det gives one field)")
    p.add_argument("--member-batch", type=int, default=d.member_batch, help="members per forward")
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument(
        "--noise-key",
        choices=NOISE_KEYS,
        default=d.noise_key,
        help="what seeds each member's noise and dropout mask: init (default) = one draw per forecast "
        "initialisation, so a member is coherent across lead hours; frame = a fresh draw per hour; domain = one "
        "draw for every initialisation and hour",
    )
    p.add_argument("--no-ema", dest="ema", action="store_false", help="use the raw weights, not the EMA weights")
    p.add_argument("--device", help="default: cuda if available, else cpu")
    p.add_argument("--physics-mode", choices=("tiled", "full"), default=d.physics_mode)
    p.add_argument("--physics-tile-px", type=int, default=d.physics_tile_px)
    p.add_argument("--physics-stride", type=int, default=d.physics_stride)
    p.add_argument("--physics-blend", choices=PHYSICS_BLENDS, default=d.physics_blend)
    p.add_argument("--fov-px", type=int, default=d.fov_px, help="attention field of view; default the trained tile")
    p.add_argument("--attn-fp32", choices=("auto", "true", "false"), default="auto")
    p.add_argument("--conv-chunk-px", type=int, default=d.conv_chunk_px, help="decode in spatial chunks of this size")
    p.add_argument("--domain-max-pixels", type=int, default=d.domain_max_pixels, help="refuse larger domains")
    p.add_argument("--save-npz", action="store_true", help="also write one .npz file per forecast hour")
    p.add_argument("--save-hrrr", action="store_true", help="also store the HRRR wind background in fields.zarr")
    p.add_argument("--plots", action="store_true", help="render PNG maps and spectra of every forecast hour")
    p.add_argument("--plot-members", action="store_true", help="with --plots: every member, not only member 0")
    p.add_argument("--wandb-project", help="also log the run to Weights & Biases (off by default)")
    return p


def main(argv=None) -> None:
    args = parser().parse_args(argv)
    import torch

    if args.latest and args.init:
        raise ValueError("Give either --init or --latest, not both")
    if not args.latest and not args.init:
        raise ValueError("Give --init (repeatable), or --latest")
    if args.wait is not None and not args.latest:
        raise ValueError("--wait requires --latest")
    region = resolve_region(args)
    inits = list(args.init or [])
    if args.latest:
        resolved = resolve_latest_init(args)
        print(f"[hrrr] latest cycle {resolved:%Y-%m-%d %H} UTC", flush=True)
        inits = [str(resolved)]
    checkpoints = [parse_checkpoint(entry) for entry in args.checkpoint]
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    opt = OmegaConf.create(
        {
            "inits": inits,
            "leads": args.leads,
            "valid": list(args.valid or []),
            "members": args.members,
            "member_batch": args.member_batch,
            "seed": args.seed,
            "noise_key": args.noise_key,
            "ema": args.ema,
            "fov_px": args.fov_px,
            "physics_mode": args.physics_mode,
            "physics_tile_px": args.physics_tile_px,
            "physics_stride": args.physics_stride,
            "physics_blend": args.physics_blend,
            "attn_fp32": {"auto": None, "true": True, "false": False}[args.attn_fp32],
            "conv_chunk_px": args.conv_chunk_px,
            "domain_max_pixels": args.domain_max_pixels,
            "save_npz": args.save_npz,
            "save_hrrr": args.save_hrrr,
            "plots": args.plots,
            "plot_members": args.plot_members,
        }
    )
    out = expand_out(args.out, opt.inits)
    products = requested_products(opt.inits, opt.leads, opt.valid)
    if (out / "fields.zarr").exists() and args.skip_existing:
        print(f"[skip] output already exists: {out}", flush=True)
        return
    if (out / "fields.zarr").exists():
        raise FileExistsError(f"Output already exists: {out}")
    paths = static_paths(args)
    paths["hrrr"] = args.hrrr or fetched_hrrr(checkpoints, products, args.hrrr_cache or out / "hrrr_cache")
    run = None
    if args.wandb_project:
        import wandb

        config = {**OmegaConf.to_container(opt), "checkpoints": [str(p) for p, _ in checkpoints]}
        run = wandb.init(project=args.wandb_project, name=out.name, job_type="searchlight", config=config)
    ok = False
    try:
        run_forecast(
            checkpoints,
            paths,
            region,
            out,
            opt,
            device,
            tracker=None if run is None else (lambda label, timing: run.log({"product": label, **timing})),
        )
        ok = True
    finally:
        if run is not None:
            run.finish(exit_code=0 if ok else 1)


if __name__ == "__main__":
    main()
