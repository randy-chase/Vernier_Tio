# Searchlight: forecasts over a whole region

Vernier is trained on 14.4 km tiles. Searchlight runs a trained model over a region of any size in **one forward pass
per forecast hour**, without stitching tiles. Every token attends only to the tokens inside a field of view the size
of a training tile, and that window moves with the token. The network therefore sees what it saw in training, and
its output has no seams.

Searchlight works with Vernier-Det (one field) and Vernier-Prob (an ensemble).

**What has been tested.** The code is covered by tests on small synthetic stores, on CPU: a domain of the training
size gives the same result as the ordinary forward, the sparse attention mask equals a dense mask, the member noise
follows `noise_key` as described below, and the HRRR download is planned, cached and decoded as described (with a
stand-in for the archive). One real case was run on CPU with the released weights: a 40 km domain around Topanga,
California (408 × 408 pixels, 8,253 tokens), valid 7 January 2025, 15 UTC, from the HRRR forecast started at 00 UTC.
Vernier-Det took 2 minutes and a 32-member ensemble of two Vernier-Prob checkpoints 16 minutes, on a 180-core
machine.

The inputs were checked against the data release on eight samples of the operational test set (leads 3 to 48 h).
HRRR fetched from the archive equals the HRRR stored with each sample: the six scalar fields bit for bit, and the
earth-relative wind to 2e-6 m/s. On a sample's own tile, Searchlight reads the same inputs as the validation path
and, with the tile's own physics prior and the training token positions, gives the same fields (mean difference
below 1e-4 K and 1e-5 m/s). With the command's settings (true token positions, physics prior on its own tiles) the
tile differs from the validation path by 0.02 m/s on average and 0.6 m/s at most; in a 44 km domain around the tile,
by 0.25 m/s on average. Against the 89 station observations of those samples, the mean absolute error of wind speed
was 2.53 m/s for HRRR, 0.80 for the validation path and 0.81 to 0.83 for Searchlight.

On a GPU (one H100) the Topanga case above takes 50 s for Vernier-Det and 57 s for 32 + 32 members, with 3.4 and
5.7 GB of GPU memory. The eight-sample check was repeated there for Vernier-Det and for the operational Vernier-Prob
pair, giving each member the validation path's own noise and member-dropout draws: on a sample's tile every member
equals the validation path's (mean difference 1e-5 m/s in fp32, 0.008 m/s with the command's bf16), and the fair CRPS
and spread-skill against the station observations are the same (0.508 and 0.99 for wind speed). With the command's
settings they are 0.518 and 0.96.

Searchlight's output has not been compared with the code the paper was run with. Scoring a forecast against station
observations is not part of this package.

## What you need

| Input | Argument | Where it comes from |
|---|---|---|
| Checkpoint | first argument | A folder holding `final.pt` and `cfg.yaml`, such as a released `vernier-prob-hrrr-ops`, or a `.pt` file. |
| Region | `--region` | A GeoJSON polygon in longitude and latitude (EPSG:4326). |
| Time | `--init`, and `--valid` or `--leads` | The HRRR initialisation and the valid times, or lead hours, to forecast (UTC). |
| HRRR forecast | downloaded | Fetched from the public HRRR archive. `--hrrr STORE` reads a store you already have instead. |
| Terrain and embedding | `--data` or `$VERNIER_RELEASE` | Read from the data release: `<store>/static/terrain.zarr` and `<store>/static/oe64.zarr`. `--terrain` and `--embedding` name other stores. |

Downloading HRRR needs a GRIB decoder, which is an optional dependency:

```bash
pip install 'vernier[hrrr]'      # or: uv sync --extra hrrr
```

Without it the command stops and says so.

## Run a forecast

```bash
python -m vernier.searchlight /models/vernier-prob-hrrr-ops \
    --data /data/vernier-training_v1.1.zarr --region topanga.geojson \
    --init 2025-01-07T00 --valid 2025-01-07T15 --members 32 \
    --out /scratch/topanga
```

`--init` is the start of an HRRR forecast (UTC). `--valid` is a time to forecast; repeat it for several. `--leads`
says the same in hours after the initialisation: a list (`6,12,18`) or an inclusive range (`1:24`, `0:48:3`). Give
`--valid` or `--leads`, not both. `--init` can be repeated too. A finished forecast is never overwritten.

The model runs on the smallest square that holds the region, aligned to the model's 8-pixel patches. Pixels outside
the polygon are stored as missing.

### Latest HRRR cycle (operational)

For scheduled runs, resolve the newest cycle from the archive with `--latest`. Use `--wait` to poll until the
requested leads are published, and include `{init}` in `--out` to keep one folder per cycle:

```bash
python -m vernier.searchlight /models/vernier-det-ops \
    --data /data/vernier-training_v1.1.zarr \
    --lat 34.09 --lon -118.60 --size-km 40 \
    --latest --leads 1:18 --wait 5400 \
    --hrrr-cache /scratch/hrrr_cache \
    --out /scratch/forecasts/{init} --skip-existing
```

Without `--wait`, the command falls back to the newest cycle in the lookback window whose requested leads are already
available. `--lookback` controls that window (default 8 h). The cycle rules match HRRR publication: 00/06/12/18 UTC
cycles reach 48 h, the others 18 h.

### Region from a center point

Searchlight accepts either:

- `--region <geojson>`: Polygon/MultiPolygon in EPSG:4326.
- `--lat`, `--lon`, `--size-km`: a square centred at that point, with side length in kilometres on the HRRR Lambert
  grid.

Give one mode or the other, not both. The terrain and embedding stores still must cover the requested domain (and the
physics halo around it).

### HRRR from the archive

The command reads HRRR from the public archive (`noaa-hrrr-bdp-pds` on AWS, no account needed). For each
initialisation and lead it downloads only the eight fields the model reads: 2 m temperature and dew point, 10 m
wind, surface pressure, skin temperature, total cloud cover and soil moisture availability. Their byte ranges are
taken from the file's `.idx` index, so about 12 MB of each 160 MB file is fetched. Only the leads asked for are
fetched.

The downloaded messages are kept in `--hrrr-cache` (default `<out>/hrrr_cache`) and reused by later runs that point
at the same folder. They are decoded into `hrrr_forecast.zarr` in that folder, on the full HRRR grid. HRRR winds are
relative to its grid; the store keeps them so, with the grid's GRIB attributes, and the loader rotates them to
earth-relative winds as it does for the training data.

HRRR runs started at 00, 06, 12 and 18 UTC reach 48 h; the others reach 18 h. Asking for a forecast that the archive
does not hold stops with a message that names it.

To use your own store, pass `--hrrr STORE`. It needs the dimensions `init_time`, `lead_hour`, `y`, `x`, the
variables `t2m`, `td`, `u10`, `v10`, `cloud_cover`, `skin_t`, `sp` and `soil_moisture`, a two-dimensional
`longitude`, and the attribute `grib_grid_attrs` (with `GRIB_uvRelativeToGrid: 1`) when the winds are relative to
the grid.

### Terrain and embedding from the data release

The data release holds terrain and embedding only where its training and test samples lie. Before reading
anything, the command checks that every chunk the domain needs is stored. If not, it stops and says how many chunks
are missing and where (projected metres and approximate latitude and longitude):

```text
The terrain store <store> does not cover the domain: <n> of the <m> chunks it needs are not stored, within
x <west> to <east> m, y <south> to <north> m (about <lat> to <lat> N, <lon> to <lon> E). ...
```

The terrain must also cover the tiles of the physics prior, which reach up to 24 km beyond a small region.

The embedding has one layer per year. The year is picked by the rule of the training loader, from the checkpoint's
config (`month_threshold: 8`): a forecast valid from January to August uses the previous year's embedding, one valid
from September to December uses that year's, and the result is limited to the years in the store (2017 to 2025 in
the release). A forecast valid on 7 January 2025 uses 2024. The year used is printed and recorded in the output.

A store given with `--terrain` holds `elevation`, `slope`, `aspect` and `aspect_earth` (tagged `frame: earth`) on
the 100 m grid, in the HRRR Lambert projection. One given with `--embedding` holds `embedding` with dimensions
`year`, `band` (64), `y`, `x`.

### Output

`<out>/fields.zarr` holds, for every variable (`t2m`, `td`, `u10`, `v10`, `wind_speed`):

- `<variable>` with dimensions `init`, `lead`, `member`, `y`, `x`;
- `<variable>_mean` and `<variable>_std` over the members;
- the group `physics`: the wind of the physics prior, before the network's correction;
- with `--save-hrrr` or `--plots`, the group `hrrr`: the HRRR wind interpolated to the 100 m grid.

Temperatures are in kelvin and winds in m/s. `x` and `y` are in metres in the HRRR Lambert projection (attribute
`crs_wkt`). The store's attributes record the checkpoints, their SHA-256, the seed, `noise_key`, the embedding year
and the physics options. `metrics.json` lists the timing of each forecast hour.

`--save-npz` also writes one file per forecast hour, `<out>/<init>_L<lead>/fields.npz`, cut to the bounding box of
the region:

| Array | Shape | Content |
|---|---|---|
| `members` | member, variable, y, x | every member |
| `mean`, `spread` | variable, y, x | mean and standard deviation over the members |
| `background` | variable, y, x | HRRR interpolated to the 100 m grid |
| `physics` | 2, y, x | u and v of the physics prior |
| `mask` | y, x | inside the region |
| `x`, `y`, `variables` | | coordinates (projected metres) and variable names |
| `init_time`, `lead_hour`, `valid_time`, `crs` | | time and projection |

`--plots` writes PNG maps of every forecast hour under `<out>/<init>_L<lead>/images/`: `mean/`, `member_000/` and
`stdev/` hold one map per variable (`wind_speed.png`, `t2m.png`, `td.png`, `u10.png`, `v10.png`) and a map of wind
vectors; `physics/` and `hrrr/` hold the wind of the prior and of HRRR. All hours share one colour scale per
variable. `--plot-members` adds every member. Spectra are written beside them.

The members of one forecast hour are held in host memory before they are written: 32 members on a 1000 × 1000 pixel
domain take about 1 GB, and the size grows with the area.

## Two checkpoints as one ensemble

Give several checkpoints to pool their members into one ensemble. The paper's operational forecast uses two
Vernier-Prob models, one with weather-conditioned noise injection and one with global noise injection, with 32 members each:

```bash
python -m vernier.searchlight /models/vernier-prob-hrrr-ops /models/vernier-prob-global-ops \
    --members 64 ...
```

`--members` is the size of the whole ensemble. It is split evenly, or in proportion to weights given as
`CHECKPOINT:WEIGHT` (for example `a:3 b:1`). The first checkpoint generates members 0 to 31 and the second members 32
to 63. The checkpoints must predict the same variables on the same tile size. When they share the same physics
prior, it is solved once.

## Member noise across lead times: `noise_key`

Each member has two random parts: the noise fed to the model, and the member's dropout mask. `noise_key` says how
often they are drawn again:

| `noise_key` | One draw per | Use it for |
|---|---|---|
| `init` (default) | region and forecast initialisation | Forecasts over several lead times. Member *k* uses the same noise and the same dropout mask at every lead of that forecast, so it is one coherent scenario in time. |
| `frame` | initialisation and lead | Independent hourly snapshots. A member's number means nothing from one lead to the next. |
| `domain` | region | One fixed draw for every initialisation and lead. |

On the command line:

```bash
python -m vernier.searchlight ... --noise-key init
```

From Python, it is the option `noise_key` of `vernier.inference.searchlight_forecast.run_forecast`:

```python
opt = {"inits": ["2025-01-07T12"], "leads": "1:24", "members": 32, "noise_key": "init"}
```

Things to know:

- Use `init` whenever members are followed in time: time series at a point, accumulated or maximum values over a
  period, animations. With `frame`, member 3 at 14:00 and member 3 at 15:00 are unrelated draws.
- Scores of a single hour are the same under every key. Only the behaviour over time changes.
- Both the noise and the dropout mask follow the key. A model without member dropout at evaluation only has the
  noise. Vernier-Det has neither and gives one field.
- With two checkpoints as one ensemble, each checkpoint keeps its own member numbers, so members stay coherent
  across leads there too.
- `--seed` selects the ensemble. Under `init`, the same seed and initialisation give the same draw whatever the
  member batch size and the leads requested. Under `frame` the draw depends on the position of the hour in the
  list of requested initialisations and leads.
- The key does not depend on the shape of the region: two regions run with the same seed and initialisation use the
  same member noise.

In the Palisades case study of the paper (4 initialisations × 24 h, 16 + 16 members), run with the code the paper
used:

| Measure | `frame` | `init` | Real error (observation − ensemble mean) |
|---|---|---|---|
| Correlation of a member's anomaly after one hour | 0.07 | 0.84 | 0.76 to 0.79 |
| Hourly CRPS | 1.187 | 1.172 | |
| CRPS of the 24 h mean | 0.969 | 0.841 | |

## How it works

- **Field of view.** A token may attend to the keys within half a training tile of it, in every input: 18 × 18
  tokens of the 100 m inputs and 5 × 5 HRRR cells for a 144-pixel tile. At the edge of the domain the window shifts
  inward instead of shrinking. `--fov-px` enlarges it.
- **Attention.** The mask is block-sparse: tokens are ordered by position, so that blocks of tokens outside the
  window are skipped (`torch.nn.attention.flex_attention`).
- **Positions.** The rotary position embedding uses the true position of every token in the domain.
- **Physics prior.** The prior is solved on its own tiles, of the training size rounded up to whole HRRR cells
  (240 pixels), half a tile apart. Each pixel takes the solve whose centre is nearest (`--physics-blend interior`);
  nothing is averaged. `--physics-mode full` solves the whole domain at once and needs more memory.
- **Members.** A member is the physics prior plus the network's correction for that member's noise.

## Large domains

Memory grows with the area. The command prints the number of tokens and a rough estimate of the activation memory
before it starts.

| Option | Effect |
|---|---|
| `--member-batch` | Members per forward (default 4). Lower it first. |
| `--conv-chunk-px 2048` | Decode the output in spatial chunks. The result is the same. |
| `--attn-fp32 false` | Keep attention in bf16 where the checkpoint uses fp32. |
| `--domain-max-pixels` | Refuse a region larger than this instead of running out of memory. |

On a GPU the forward runs in bf16.
