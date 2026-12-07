"""A fixed projected grid, overlapping tiles and their stitch, lead parsing and time windows."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.ops import transform


def parse_leads(value: str) -> list[int]:
    """Comma-separated hours or an INCLUSIVE start:stop[:step] range."""
    if ":" in value:
        parts = [int(p) for p in value.split(":")]
        if len(parts) not in (2, 3):
            raise ValueError("Leads require start:stop[:step] or comma-separated hours")
        start, stop = parts[:2]
        step = parts[2] if len(parts) == 3 else 1
        if step <= 0 or stop < start:
            raise ValueError("Lead ranges must increase with a positive step")
        leads = list(range(start, stop + 1, step))
    else:
        leads = [int(p) for p in value.split(",")]
    if not leads or min(leads) < 0 or len(set(leads)) != len(leads):
        raise ValueError("Leads must be distinct nonnegative integer hours")
    return sorted(leads)


def utc_time(value):
    stamp = pd.Timestamp(value)
    return stamp if stamp.tz is None else stamp.tz_convert("UTC").tz_localize(None)


def time_window(init, lead, frames, ref_frame):
    """``(start, stop, first_lead)`` of the conditioning window of a forecast product.

    ``lead`` labels the OUTPUT frame, not the start of the window: the window holds ``frames`` hourly frames
    and the output frame sits at ``ref_frame`` (``last`` for the released models)."""
    from vernier.data.forecast_window import reference_frame

    valid = utc_time(init) + pd.Timedelta(hours=int(lead))
    ref = reference_frame(ref_frame if ref_frame is not None else "centre", frames)
    start = valid - pd.Timedelta(hours=ref)
    stop = start + pd.Timedelta(hours=frames - 1)
    first_lead = int(lead) - ref
    if first_lead < 0:
        raise ValueError(f"Output lead {lead} needs negative conditioning lead {first_lead} for T={frames}")
    return start, stop, first_lead


def read_region(path, crs):
    obj = json.loads(Path(path).read_text())
    if obj["type"] == "FeatureCollection":
        geom = shapely.union_all([shapely.geometry.shape(f["geometry"]) for f in obj["features"]])
    else:
        geom = shapely.geometry.shape(obj.get("geometry", obj))
    if geom.is_empty or not geom.is_valid or geom.geom_type not in {"Polygon", "MultiPolygon"}:
        raise ValueError("Region must be a valid, nonempty GeoJSON Polygon or MultiPolygon in EPSG:4326")
    return transform(Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform, geom)


def region_box(lat: float, lon: float, size_km: float, crs):
    """A square polygon centred at ``(lat, lon)`` (EPSG:4326), in projected ``crs`` metres."""
    size_km = float(size_km)
    if size_km <= 0:
        raise ValueError("size_km must be positive")
    to_xy = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
    x, y = to_xy(float(lon), float(lat))
    half = size_km * 500.0  # km -> half-width in metres
    return shapely.box(x - half, y - half, x + half, y + half)


@dataclass
class Domain:
    x: np.ndarray
    y: np.ndarray
    mask: np.ndarray
    tiles: list[tuple[int, int]]  # bottom-left (row, column) on the output grid
    tile_size: int
    stride: int
    res_m: float
    polygon: object
    crs: str

    @classmethod
    def build(cls, polygon, crs, size, stride, res_m, fine_origin, coarse_origin, coarse_res):
        if size <= 0 or not 0 < stride <= size:
            raise ValueError("Require 0 < stride <= tile size")
        # Preserve one native coarse-grid phase across tiles. Patchify stride is irrelevant.
        ratio = coarse_res / res_m
        if not np.isclose(ratio, round(ratio)) or stride % round(ratio):
            raise ValueError(f"Stride {stride} must align with the coarse grid ({ratio:g} output pixels)")
        ncoarse = math.ceil(size / ratio)
        centre = np.asarray(coarse_origin) + (ncoarse - 1) * coarse_res / 2
        anchor = np.asarray(fine_origin) + np.rint((centre - size * res_m / 2 - fine_origin) / res_m) * res_m
        lo, hi = np.asarray(polygon.bounds[:2]), np.asarray(polygon.bounds[2:])
        origin = anchor + np.floor((lo - anchor) / (stride * res_m)) * stride * res_m
        counts = np.maximum(1, np.ceil((hi - origin - size * res_m) / (stride * res_m)).astype(int) + 1)
        nx, ny = (counts - 1) * stride + size
        x = origin[0] + (np.arange(nx) + 0.5) * res_m
        y = origin[1] + (np.arange(ny) + 0.5) * res_m
        mask = shapely.intersects_xy(polygon, x[None, :], y[:, None])
        if not mask.any():
            raise ValueError("Region contains no output pixel centres")
        tiles = [
            (j * stride, i * stride)
            for j in range(counts[1])
            for i in range(counts[0])
            if mask[j * stride : j * stride + size, i * stride : i * stride + size].any()
        ]
        return cls(x, y, mask, tiles, size, stride, res_m, polygon, str(crs))

    def centre(self, tile):
        j, i = tile
        return self.x[i] + (self.tile_size - 1) * self.res_m / 2, self.y[j] + (self.tile_size - 1) * self.res_m / 2


def blend_weights(size, mode):
    if mode == "uniform":
        return np.ones((size, size), np.float32)
    if mode != "linear":
        raise ValueError(f"Unknown blend mode {mode}")
    q = (np.arange(size) + 0.5 - size / 2) / (size / 2)
    return np.maximum(1e-6, 1 - np.hypot(q[:, None], q[None, :]) / np.sqrt(2)).astype(np.float32)


class Mosaic:
    """Disk-backed accumulation; GPU memory never scales with the domain size. ``directory=None`` accumulates in
    host memory instead (small domains)."""

    def __init__(self, domain, channels, directory, blend):
        self.domain = domain
        shape = (channels, len(domain.y), len(domain.x))
        if directory is None:
            self.values = np.zeros(shape, np.float32)
        else:
            directory = Path(directory)
            directory.mkdir(parents=True, exist_ok=True)
            self.values = np.memmap(directory / "sum.dat", dtype="float32", mode="w+", shape=shape)
        self.total = np.zeros(shape[-2:], np.float32)
        self.blend = blend
        self.weight = None if blend == "interior" else blend_weights(domain.tile_size, blend)
        # interior: the tile lattice's distinct row / column origins, for the cut with each neighbour.
        self.rows = sorted({j for j, _ in domain.tiles})
        self.cols = sorted({i for _, i in domain.tiles})

    @staticmethod
    def _span(origin, origins, n):
        """The rows (or columns) of the tile at ``origin``, relative to the tile, that are nearer to its centre
        than to any other tile's: the cut with each neighbour is the midpoint between the two centres (a pixel
        exactly on it goes to the later tile), the first / last tile extends to the lattice edge. Holds for any
        lattice, regular or not (``physics_tiles`` shifts its last row / column inward)."""
        k = origins.index(origin)
        lo = 0 if k == 0 else (origins[k - 1] + origin + n) // 2 - origin
        hi = n if k == len(origins) - 1 else (origin + origins[k + 1] + n) // 2 - origin
        return lo, hi

    def _weight(self, tile):
        """Give each pixel to ONE tile, the one whose centre is nearest: a centre crop, nothing blended."""
        if self.blend != "interior":
            return self.weight
        j, i = tile
        n = self.domain.tile_size
        r0, r1 = self._span(j, self.rows, n)
        c0, c1 = self._span(i, self.cols, n)
        weight = np.zeros((n, n), np.float32)
        weight[r0:r1, c0:c1] = 1
        return weight

    def add(self, tile, fields):
        j, i = tile
        n = self.domain.tile_size
        if fields.shape != (self.values.shape[0], n, n) or not np.isfinite(fields).all():
            raise ValueError(f"Non-finite or incorrectly shaped tile output: {fields.shape}")
        weight = self._weight(tile)
        self.values[:, j : j + n, i : i + n] += fields * weight
        self.total[j : j + n, i : i + n] += weight

    def finish(self):
        if np.any(self.domain.mask & (self.total <= 0)):
            raise ValueError("Uncovered pixels inside the requested region")
        for j in range(0, len(self.domain.y), 256):
            sl = slice(j, j + 256)
            self.values[:, sl] /= np.maximum(self.total[sl], 1e-30)
        if isinstance(self.values, np.memmap):
            self.values.flush()
        return self.values  # retain context outside polygon for spectra, mask only on output
