# roms-marbl-gpu: UCLA ROMS with MARBL on NVIDIA GPUs

roms-marbl-gpu is a GPU version of the [C]Worthy fork of the [UCLA ROMS](https://github.com/CWorthy-ocean/ucla-roms)
regional ocean model, coupled to the [MARBL](https://github.com/marbl-ecosys/MARBL)
ocean biogeochemistry library and to the CDR tracers that [C]Worthy uses to
model marine carbon dioxide removal, such as ocean alkalinity enhancement. It
is written in CUDA Fortran for NVIDIA GPUs. Each time step follows the CPU
model routine by routine, and the GPU model reads the same namelists and
input files as [C]Worthy UCLA ROMS fork (v0.11.0). It is suitable for any standard application
of the ROMS modeling system, as well as for the CDR applications.

> **Experimental.** This is a beta release (v0.1.3-beta, November 2026). It
> has been checked carefully against the CPU model (see Validation below),
> but it has had few users so far. It is not yet part of
> [C-Star](https://github.com/CWorthy-ocean/C-Star), so it cannot yet be
> set up from a C-Star blueprint or run from a C-Star workplan; it is built
> and run by hand, as described below. C-Star support is planned for late
> 2026.

## How this code was written

Nearly all of the code and documentation in this repository was written by
Claude Code, Anthropic's AI coding assistant, in October 2026, working under
the direction of Scott Bachman ([C]Worthy). Scott set the goals, the design
choices and the tests each stage had to pass, and checked the results
against CPU UCLA ROMS; he did not review every line of code. Confidence in
the code therefore rests on the validation below: the GPU model is compared
with the CPU model field by field and step by step, and in long runs against
the CPU model's own run-to-run variability. Please report anything that
looks wrong as an issue.

## What it covers

The GPU model runs the full ROMS time step (dynamics, vertical mixing,
tracer advection and mixing, tides, surface forcing, rivers and open
boundaries), MARBL, passive tracers, and the CDR_LITE alkalinity and DIC
tracers with all CDR release types, on one GPU or on many GPUs across
nodes, optionally with UCLA ROMS's BGC tracer subcycling (see "BGC
tracer subcycling"). It writes the same output files as the CPU model. A
namelist that switches on a CPU feature the GPU model does not have yet
stops the run at start-up and lists the switches.

## Getting started

### Requirements

- NVIDIA GPUs and the NVIDIA HPC SDK (`nvfortran`; developed with 25.9).
- MPI with Fortran bindings. A CUDA-aware MPI is optional: it lets halo
  exchanges go straight from GPU to GPU; otherwise they go through pinned
  host memory.
- NetCDF-C and NetCDF-Fortran, with netCDF-4 (HDF5) support to read
  netCDF-4 input files; parallel I/O is not needed (output is CDF5,
  written by the model's writer ranks). `nf-config` and `nc-config` on the
  `PATH`.
- Python 3 for `tools/gpu_layout.py` (standard library only); `numpy` and
  `netCDF4` for the comparison tools.

### Get the code

MARBL is a git submodule:

```
git clone --recurse-submodules https://github.com/CWorthy-ocean/gpu-ucla-roms.git roms-marbl-gpu
cd roms-marbl-gpu
# or, in an existing clone:  git submodule update --init
```

### Build

`make gpu` compiles MARBL's Fortran source from the submodule together with the
model and writes `build_gpu/roms_gpu_cuda`. The general form:

```
make gpu FC_GPU=nvfortran \
  FFLAGS_GPU="-O2 -g -cuda -gpu=cc80 -DUSE_CUDA -DPASSIVE_FP64 -Mpreprocess -Mfree -Mnofma -Isrc/shared $(nf-config --fflags)" \
  FFLAGS_MPI="-DUSE_MPI -I<MPI include directory>" \
  LIBS="$(nf-config --flibs) -lnetcdf <MPI Fortran libraries> <rpath flags>"
```

- `-gpu=ccXX` selects the GPU architecture: `cc80` for A100, `cc90` for
  H100 and H200, `cc100` for B200.
- `-DPASSIVE_FP64` stores the MARBL and passive tracers in double
  precision. This is the validated configuration for MARBL runs: with MARBL,
  single precision moves the carbonate saturation depths by far more than
  the CPU model's own run-to-run variability.
- Without the flag, the passive tracers are stored in float32. This suits
  CDR_LITE runs without MARBL:
  - it halves the tracer memory;
  - over 325 days on a Pacific domain, it changed the domain-integrated CDR DIC uptake
    by at most 2e-6 relative (MARBL_GPU_PORT.md);
  - the CDR_LITE output fields are then written as float; with the flag
    they are double, as on the CPU.
- `-Mnofma` turns off fused multiply-add, for reproducible rounding; it
  costs no measurable speed.
- Run one `make` at a time. `make gpu` recompiles the model every time; a
  change of compiler or flags also rebuilds the cached MARBL objects
  (`build_gpu/flags.txt` records the ones they were built with). The model
  prints its version (`git describe`) at start-up.

On NCAR's Derecho (Cray MPICH, which needs `libmpi_gtl_cuda` for GPU-to-GPU
halo exchange):

```
module --force purge
module load ncarenv nvhpc cuda cray-mpich netcdf-mpi
NFF=$(nf-config --fflags); NCP=$(nc-config --prefix)
GTL=/opt/cray/pe/mpich/8.1.32/gtl/lib
make gpu FC_GPU=nvfortran \
  FFLAGS_GPU="-O2 -g -cuda -gpu=cc80 -DUSE_CUDA -DPASSIVE_FP64 -Mpreprocess -Mfree -Mnofma -Isrc/shared ${NFF}" \
  FFLAGS_MPI="-DUSE_MPI -I${CRAY_MPICH_DIR}/include" \
  LIBS="$(nf-config --flibs) -L${NCP}/lib64 -lnetcdf -L${CRAY_MPICH_DIR}/lib -lmpifort -lmpi -L${GTL} -lmpi_gtl_cuda \
        -Wl,-rpath,$(nf-config --prefix)/lib -Wl,-rpath,${CRAY_MPICH_DIR}/lib -Wl,-rpath,${NCP}/lib64 -Wl,-rpath,${GTL}"
```

### Run

```
mpiexec -n <ranks> build_gpu/roms_gpu_cuda run namelist.nml
```

- **Ranks:** `np_xi x np_eta` compute ranks (from the namelist), each
  driving one GPU, plus writer ranks that write the output files. Two ways
  to lay them out:
  - `ROMS_GPU_NWRITERS=w` (writers per node): on every node the last `w`
    ranks are writers and the others compute ranks, so every node gets the
    same number of ranks (SLURM `--nodes=N --ntasks-per-node=g+w
    --gpus-per-node=g`, PBS `select=N:...:mpiprocs=g+w:ngpus=g`) and the
    writers are spread over the nodes. The writers are numbered
    round-robin over the nodes, so each output file's writer group spans
    all of them: the Pacific basin's records were written at 9-13 GB/s
    with 8 writers on each of 2 nodes, so a file written from more nodes
    is written faster. If the compute ranks do not number
    `np_xi x np_eta` the run stops and prints the layout it expected. This
    is the layout to use on more than one node.
  - `ROMS_GPU_NWRITERS` unset: the first `np_xi x np_eta` ranks compute and
    every extra rank is a writer, so the writers sit on the last node.
  - Writer groups: each file is written by one group of writers;
    `ROMS_GPU_IO_GROUP` sets the writers per group (default: all writers,
    at most 64).
  - Forcing reader (optional, `ROMS_GPU_FRC_READER=1`): the last rank of
    every node reads the surface forcing and boundary records ahead of the
    model, each record whole and in file order, so that the compute ranks'
    own reads come from the node's page cache instead of waiting on the
    file system at every new record. Results are unchanged (the compute
    ranks read as before). Launch one more rank on every node; the other
    ranks follow the two rules above. Without a spare rank on every node
    the run has no reader and says so.
  `python3 tools/gpu_layout.py namelist.nml [--per-node | --last-node]
  [--reader]` prints the suggested numbers (compute ranks, writers, total,
  a PBS select line, and for the per-node layout the writers per node). On
  more than one node it picks the per-node layout when `np_xi x np_eta`
  divides over the nodes, else the last-node one; on one node the two
  place the same ranks. `tools/submit_gpu.sh <job script> [PERNODE=0|1]
  [READER=0]` does the same and submits a PBS job with them, with the
  forcing reader unless `READER=0`; `PERNODE` forces a layout.
- **GPUs:** a compute rank uses GPU (its rank on the node mod the number of
  visible GPUs), so place ranks node by node and make all of a node's GPUs
  visible to every rank. `tools/numa_bind.sh` (launch with `mpiexec
  --cpu-bind none ... tools/numa_bind.sh <exe> run <namelist>`) pins each
  GPU rank to the CPU cores next to its GPU. It also shows each writer and
  forcing-reader rank a single GPU (its rank on the node mod the GPUs):
  with `MPICH_GPU_SUPPORT_ENABLED=1` every rank gets a CUDA context
  (about 0.4 GB) on its first visible GPU at `MPI_Init`, and with writers
  on every node these would all sit on GPU 0, next to compute rank 0. On
  the Pacific basin 9 such contexts pushed the largest tile into managed-
  memory paging (steps 9x slower). Launch with `numa_bind.sh`, or give
  those ranks one GPU each yourself.
- **Environment:** set `MPICH_GPU_SUPPORT_ENABLED=1` to use GPU-to-GPU halo
  exchange (CUDA-aware MPI required); leave it unset otherwise.
- **Start-up reads:** the grid and initial (restart) files are read by the
  compute ranks, whole variables spread over them, and each tile's window
  is sent to it. `ROMS_GPU_PAR_READ` picks the reader: `direct` (default)
  reads a classic-format file (CDF-1, CDF-2 or CDF-5) with `O_DIRECT`,
  bypassing the page cache, which on Lustre is several times faster.
  A netCDF-4 file is read through netCDF as before (`whole`; a start-up
  line says so), and so is a variable the direct reader cannot place (a
  type other than double, float, int, short or byte, or a file cut
  short). `whole` forces the netCDF reads. Results are the same bit for
  bit with either reader. `ROMS_GPU_PAR_READ_VERIFY=1` reads
  every variable a second time through netCDF and reports any difference
  (a check; slower). `ROMS_GPU_DIRECT_PIECE_MB` sets the size of each read
  (default 1024). The forcing files are read through netCDF, but their
  start-up bytes (headers, the time axes, the tide file, the first
  records: many small reads) are first read ahead into each node's page
  cache by `ROMS_GPU_FRC_WARM` threads per compute rank (default 8; `0`
  turns it off), in the background while the grid and restart files are
  read. The model's own reads and its results are the same either way.
- **Output format and writes:** output files are CDF5 (netCDF's 64-bit
  data format, `ncdump -k` says `cdf5`), written without fill values: a
  value the model never wrote reads as 0, not as the netCDF fill value
  (for example a restart's time-less IMEX fields before its second
  record, or a record cut short by a crash). netCDF-C, NCO, CDO,
  netCDF4-python and xarray (`engine="netcdf4"`) read them; HDF5-only
  tools (`h5py`, xarray's `engine="h5netcdf"`) and xarray's `scipy`
  engine (CDF-1 and CDF-2 only) cannot, and `nccopy -k nc4` converts a
  file for them. Compute rank 0 defines each file with netCDF under the scratch
  name `<file>.hdr` and copies its header into the file; the writer ranks
  then write the variables with `O_DIRECT` (one group of all writers,
  each writer its own variables, every 4-KiB page whole and once), and
  writer 0 updates the record count after each record. A shared file
  written this way needs a wide Lustre stripe: with a record of 4 GiB or
  more `tools/submit_gpu.sh` sets `lfs setstripe -c 48 -S 16M` on the
  output directory, and the model prints a WARNING when such a file lies
  on fewer than 16 OSTs or on stripes under 4 MiB (`ROMS_GPU_IO_WIDE_GB`
  sets the record size, default 4). Settings: `ROMS_GPU_IO_DIRECT=0`
  writes the same byte ranges through the page cache (taken by itself, with
  a line in the log, when the file system refuses `O_DIRECT`);
  `ROMS_GPU_IO_PIECE_MB` sets the size of one write (default 1024);
  `ROMS_GPU_IO_WATCHDOG` the seconds after which a write that has not
  returned is reported on stderr with its file, offset and node (default
  60, 0 off); `ROMS_GPU_IO_GROUP` the writers per group (default: all);
  `ROMS_GPU_IO_NSLOT` (1-8) fewer record slots per writer, for testing
  the overrun path only; `ROMS_GPU_IO_PROGRESS=0` makes the writers take in
  new records only between their writes (default: also during them). Files the compute ranks write themselves (no
  writer ranks, boundary extraction, upscaling, sponge tuning) are CDF5
  through serial netCDF with a 64-MiB buffer.
- **Namelist:** the same groups and keys as UCLA ROMS, plus `np_xi` and
  `np_eta` (GPU tiles), `nt_bgc` (32 with MARBL) and `nt_passive`. MARBL runs
  with `use_marbl = .true.` in `&marbl_biogeochemistry_settings`. Paths are
  relative to the namelist file. A group with a key the GPU model does not
  know stops the run at start-up, naming the group. Every namelist needs
  `&imex_igw_settings` with its switch `imex_igw` (no default):
  `imex_igw = .false.` for the stock step (`&imex_igw_settings imex_igw =
  .false. /` is enough), `.true.` for the IMEX internal-wave step. The
  start-up log states it (`IMEX_IGW: on (imex_igw = .true.)` or `IMEX_IGW:
  off (imex_igw = .false.)`).
- **Surface forcing:** bulk (COARE 3.0) when the forcing files hold
  `uwnd`, `vwnd`, `Tair` and `qair`, otherwise flux forcing (`sustr`,
  `svstr`, `shflux`, `swflux`, `swrad`). Each field is read either on the
  model grid in the UCLA ROMS layout (rho points `xi_rho x eta_rho`, u
  points `xi_u x eta_rho`, v points `xi_rho x eta_v`) or at half
  resolution, as the CPU model's `interp_bulk_frc` / `interp_flux_frc` /
  `interp_bgc_frc` inputs; the GPU model tells the two apart by the file
  shape and interpolates half-resolution fields as the CPU model does. Any
  other shape stops the run at start-up. Surface restoring (SSS, SST,
  MARBL DIC/ALK) is switched on with
  `&surf_frc_settings sflx_corr / qcorrection / cflx_corr` (see
  `NAMELIST_COMPAT`).
- **MARBL forcing:** `dust` and `iron` are always read, `xco2_air` and
  `xco2_air_alt`, `nox` and `nhy` with `&bgc_settings use_xco2air_forcing`,
  `use_nox_forcing` and `use_nhy_forcing` (default `.true.`); one that is in
  no file stops the run.
- **MARBL output** (`&bgc_settings`), in double as in UCLA ROMS: the tracers
  named in `marbl_tracers_to_write` in `_bgc` (`wrt_bgc_his`) and, averaged,
  in `_bgc_avg` (`wrt_bgc_avg`); the diagnostics named in
  `marbl_diagnostics_to_write` in `_bgc_dia` (`wrt_bgc_dia_his`) and
  `_bgc_dia_avg` (`wrt_bgc_dia_avg`). The GPU computes 13 of MARBL's
  diagnostics: PH, pCO2SURF, DpCO2, FG_CO2, FG_ALT_CO2, PH_ALT_CO2,
  pCO2SURF_ALT_CO2, zsatcalc, zsatarag, CO3, CO3_ALT_CO2, co3_sat_calc and
  co3_sat_arag. An empty list writes these; a name of another MARBL
  diagnostic stops a run that writes diagnostics.
- **Namelist versions:** `NAMELIST_COMPAT` gives the UCLA ROMS namelist
  each release reads (0.11.0 so far) and the later keys it does not.
- **Output files** are named as UCLA ROMS names them,
  `<output_root_name>_<stream>.<YYYYMMDDHHMMSS>.nc` (streams `his`, `rst`,
  `avg`, `bgc`, `bgc_avg`, `bgc_dia`, `bgc_dia_avg`, `cdr`, `cdrtrc`, `cdrgas`, `rnd`, `uscl`, `zsl`, and
  `<extract_root_name>_bry`), where the date is the model date at which the
  file is started, counted from `&reference_date_settings reference_date`
  (default 2000/1/1). `ocean_time` is in seconds, with `long_name = "Time
  since YYYY/MM/DD"`. Files are whole (not split by rank) CDF5 (see
  "Output format and writes").

`examples/minipac/` is a complete small case (namelist, MARBL settings, PBS
script): 3 days of MiniPac, a small coarse Pacific test domain, with MARBL on one 4-GPU node. The input data are
not included; its README lists the files.

## Changes in v0.1.3-beta (since v0.1.2-beta)

Ports of recent UCLA ROMS fixes and features, and fixes of GPU-only
defects. Runs that use none of the items below give the same results as
v0.1.2-beta, bit for bit.

- Boundary tides are evaluated at the middle of the step for the
  barotropic loop (tidal runs change).
- Rivers deliver exactly the volume of the river file in the split
  barotropic step (predictor transport from the current river volume,
  river faces carry the river transport in the fast loop).
- CDR volume releases conserve volume (S stays constant for a release at
  the ambient salinity) and no longer depend on the tiling.
- Surface restoring switches `sflx_corr`, `qcorrection` (new) and
  `cflx_corr` (new; DIC/ALK restoring applies from the first step, as in
  current UCLA ROMS).
- Flux forcing: the unit conversions of the forcing fields raced with the
  GPU kernels, so flux-forced runs were not reproducible; wind stress in
  the standard u/v layout was misread as half-resolution data; and
  half-resolution inputs were interpolated without the tile offset (wrong
  on more than one GPU) and not as the CPU model does. All fixed; a field
  of unknown shape now stops the run.
- The namelist values `zob` (`&bottom_drag_settings`), `akv_bak` and
  `akt_bak` (`&vertical_mixing_settings`) take effect; before, the GPU
  model used 0.01, 0 and 0 whatever the namelist said. Runs with other
  values change and now match UCLA ROMS.
- `tnu2` (`&tracer_diff2`) is used: each tracer's harmonic diffusivity is
  its `tnu2` entry plus the sponge ramp, per tracer as in UCLA ROMS (one
  value per tracer, in UCLA ROMS's tracer order). Before, the GPU model
  ignored `tnu2` and diffused with the sponge ramp only. Runs with
  non-zero `tnu2` change and now match UCLA ROMS.
- Open-boundary inflow: tracers entering through an open boundary carry
  the boundary data. The horizontal tracer flux of an inflow face on an
  open side gets the term 0.5*(t_boundary - t_interior)*inflow (before,
  only upscaling runs had it), which makes the corrector's flux
  first-order upwind from the boundary value; every tracer, predictor and
  corrector, never at a periodic seam or a wall. This matches the same
  change in UCLA ROMS (upwind-inflow-default). Answers change in every run
  with an open boundary (first next to the boundary); closed and periodic
  runs are unchanged.

## Changes after v0.1.3-beta

- Output: z-slice output, the UCLA ROMS `&zslice_settings` (`do_zslice`,
  `output_period_zslice`, `nrpf_zslice`, `ndep`, `vecdep`, `nt_zslice`,
  `trc2zsc`, `wrt_T_zslice`, `wrt_U_zslice`, `wrt_V_zslice`): tracers, u and
  v interpolated on the GPU to depths below the free surface, written by
  the writer ranks to `<root>_zsl.<date>.nc` (double), as UCLA ROMS
  `zslice_output` (same interpolation, land and below-bottom points 0).
  Instantaneous only: `zslice_avg = .true.` stops the run. Before, the
  feature guard stopped on `do_zslice = .true.`.
  GPU extension: `wrt_W_zslice` (default `.false.`) adds the true vertical
  velocity `w` (the history file's `w`) to the slices.
- Namelist: UCLA ROMS settings that the GPU model reads but cannot honour
  now stop the run at start-up, naming the key, instead of being ignored:
  `wrt_temp_dia`, `wrt_salt_dia`, `diag_uv`, `diag_trc` (before: a
  warning) and `wrt_swflx` set to `.true.`, `fs_selftest > 0` with the
  implicit free surface, and a `marbl_config_file` that does not exist (before, MARBL ran with its
  default settings; `marbl_config_file = ""` still does that).
- Namelist: the UCLA ROMS keys `v_sponge_trc` (`&v_sponge_settings`),
  `cdr_carbonate_sensitivity_time_interpolation` (`&cdr_lite_settings`),
  `wrt_avg_temp` and `wrt_avg_salt` (`&ts_output_settings`) are read and
  act as in UCLA ROMS, so its namelist template no longer stops at the
  read for them. `v_sponge_trc` gives the tracers a sponge of their own
  (negative or absent: `v_sponge`, so existing runs are unchanged; 0: the
  currents only), and the output files carry `v_sponge` and `v_sponge_trc`
  as global attributes. `cdr_carbonate_sensitivity_time_interpolation =
  .false.` holds each `ddic_dco2` / `ddic_dalk` record instead of
  interpolating in time. `&surf_frc_settings check_bulk_frc_units =
  .true.` checks the units of `qair` and `rain` at the first bulk forcing
  step (before, ignored). `wrt_avg_temp` / `wrt_avg_salt` write
  temperature / salinity to the `_avg` file, also without MARBL; with
  MARBL, `marbl_tracers_to_write` still selects them as before (an empty
  list averages every tracer), as in UCLA ROMS. Their default `.false.`
  leaves the output of existing namelists unchanged.
- MARBL forcing: `&bgc_settings use_xco2air_forcing`, `use_nox_forcing` and
  `use_nhy_forcing` (default `.true.`) switch the reading of atmospheric xCO2
  and of the NOx and NHy deposition, as in UCLA ROMS after 0.16.0. With
  `use_xco2air_forcing = .false.`, both carbonate systems see
  `xco2air_default` (default 284.7 ppm). A variable that is in no forcing
  file stops the run, also `dust` and `iron`; before, xCO2 fell back to
  284.7 ppm and the others to 0, and a file with `xco2_air` only gave the two
  carbonate systems different xCO2.
- Removed namelist keys (a namelist that sets them now stops at the read):
  `&param_settings nsub_x`, `nsub_e`, `ntrc_bio` and `&bgc_settings
  nbgc_flx`, all unused. The unused GPU-only groups `&flux_frc_settings`
  and `&bulk_frc_settings` are no longer read (ignored).
- CDR volume releases (`cdr_volume`), as in UCLA ROMS (CWorthy-ocean/ucla-roms#469):
  the output vertical velocity `w` (history and averages) now includes the
  released water, as `omega` already did, so `w` changes above the release
  cells; and the weight sum that normalizes each parameterized release now
  adds each cell's column first and then the cells in global (j, i) order,
  the CPU's new tiling-independent order (the GPU's sum was already
  tiling-independent; multi-cell releases change at the rounding level).
  The release volume is also set before the start-up diagnostics, as on
  the CPU, so the initial history record's `omega` and `w` include it.
  Runs without CDR releases are unchanged bit for bit.
- Results change: `omega` sizes the predictor's split of the vertical
  velocity into an explicit and an implicit part for the step the
  predictor takes, `(1 - AM3_crv) dt` = 5/6 `dt` (`lf_am3_weights`),
  instead of `0.6 dt`, as UCLA ROMS does since ucla-roms#467 (upstream
  CESR-lab/ucla-roms 9684929). Before, the explicit part's Courant number
  in the predictor could reach (5/6)/0.6 = 1.39 instead of `cu_max` = 1.
  Where the vertical Courant number `dt |W| / dz` stays below about 0.7
  the change is at rounding level; above it, over steep topography and in
  strong vertical flows, more of the predictor's vertical advection is
  implicit. On the Sargasso Sea (cold start, 2 x 2) the GPU's results
  move as the CPU's, variable for variable (IMEX at 1440 s, 10 steps: u
  by 2.7e-2 of its largest value; stock step at 480 s, 12 steps: 1.5e-5),
  and they stay within 2.6 (IMEX) and 3.1 (stock) times the CPU's own
  strict-build spread of the fixed CPU, as before the change (2.2 and
  3.1 against the CPU before it).
- New IMEX key `imex_bref_trigger` in `&imex_igw_settings` (default
  0.646; 0 off), the port of UCLA ROMS's key of the same name
  (CWorthy-ocean/ucla-roms#456): the reference stratification
  b_ref, the operator and its preconditioner are also rebuilt before the
  `imex_bref_hours` cadence when b_ref has gone stale. Between rebuilds
  the step carries the difference between the present stratification and
  b_ref's explicitly; under a deepening mixed layer it grows, and at long
  steps a grid-scale mode of the stiff internal waves can grow out of it.
  Every corrector measures each interior column's exposure E (that
  difference projected on the column's three fastest vertical modes of
  the operator's N2, weighted by how far the step leaves the mode
  unresolved, as a fraction of the stiff-mode limit of the time-step
  weights: x_inf = 0.3096 for the defaults, printed at start-up). When
  the domain maximum exceeds the key and b_ref is at least 1 h old, the
  next step rebuilds it; `imex_bref_hours` stays the longest age.
  Columns within two cells of an open edge are left out. The decision is
  one MPI max of one number per step, so the rebuild steps do not depend
  on the tiling, and the age of b_ref is in the restart file, so restarts
  stay exact (the restart file is unchanged). Runs without a demand are
  unchanged bit for bit (Sargasso Sea at 1440 s and the California
  Current nest at 600 s, 2 x 2); `imex_bref_trigger = 0` gives the
  earlier results in every run. E is printed in every run, as on the CPU:
  an `IMEX_BREF_DEMAND` line at each demand, `IMEX_BREF_E` lines at each
  rebuild (its reason, the age of b_ref, the largest E since the last
  rebuild with its column and mode), after each `IMEX` line
  (`imex_verbose >= 1`) and at the end of the run. On the Sargasso Sea
  at 2880 s (3 days from a developed state) the GPU rebuilds on demand at
  the CPU's steps (3 demands), with the default settings and in the
  strict-parity setting (FP64 solver storage, tolerances 1e-12), where E,
  its column and its mode are the CPU's at every step and the fields end
  within 0.99 times the CPU's strict spread; the same steps on 2 x 2 and
  4 x 1 tiles. Cost of the measure: +0.3 % per step on the Sargasso Sea
  (2 x 2, 1440 s) and +0.4 % on the California Current nest (2 x 2,
  600 s), step medians on 4 A100 (0.08-0.12 ms per step); a rebuild on
  demand costs what a rebuild at the cadence costs.
- Every namelist needs `&imex_igw_settings` with the new required key
  `imex_igw` (no default), as in UCLA ROMS (ucla-roms PR for the
  `imex_igw` key, branch imex-igw-key): `.true.` the IMEX internal-wave
  step, `.false.` the stock step. Before, the group's presence switched
  IMEX on, and a namelist without it ran the stock step without a word
  (a cost template without the group ran the stock step at three times its
  stable step and blew up). A namelist without the group or without the
  key now stops at start-up, naming the key and its two values. Add
  `&imex_igw_settings imex_igw = .false. /` to a namelist without IMEX,
  and `imex_igw = .true.` to the group of an IMEX run. With `.false.` the
  group's other keys are read and ignored, with a start-up note that lists
  them. The start-up log states the setting (`IMEX_IGW: on (imex_igw =
  .true.)` or `IMEX_IGW: off (imex_igw = .false.)`). Results are unchanged,
  bit for bit.
- The netCDF-4 output writer is gone: `ROMS_GPU_OUT_FORMAT` no longer
  exists (output is always CDF5; `nccopy -k nc4` converts a file for
  HDF5-only tools), and neither does `ROMS_GPU_PAR_READ=mpiio` (the
  collective window reads of netCDF-4 start-up files; `direct` and
  `whole` remain). netCDF-4 input files are read as before. The model no
  longer needs a netCDF built with parallel I/O. A run without history
  output no longer pins a history-sized staging buffer at start-up (about
  3 s on the Pacific basin).
- Shorter output stalls when a restart is written: history and restart
  records no longer share the compute ranks' staging buffers (a history
  record staged right after a restart record pinned a second buffer of
  several GB in the time loop), and the writer ranks take in new records
  while they write one (`ROMS_GPU_IO_PROGRESS`). Pacific basin (8 A100s
  on 2 nodes, 12 h with 6-hourly history and a 2-record restart): stalls
  in the loop 4.8-5.4 s instead of 6.9 s; the time from the end of the
  loop to exit is unchanged (23 s: the last records' writes). Output is
  unchanged.
- Open boundaries: the explicit Orlanski updates (3-D velocities, tracers
  including the passive and MARBL tracers, and the tangential barotropic
  velocity) cap their Courant numbers at 1, as in UCLA ROMS
  (CWorthy-ocean/ucla-roms#457, 3e1aaec2): the flow along the edge to
  [-1, 1], the flow across it and the inflow nudging weight to at most 1,
  so each new boundary value is an average with weights between 0 and 1.
  Above 1 the update overshot, and along the edge it grew a two-cell
  checkerboard (UCLA ROMS's Gulf of Mexico nest at 1350-1500 s steps). The
  normal velocities, already a convex average, cap only the inflow
  nudging weight. Results change only where a Courant number exceeded 1:
  the Sargasso Sea, the California Current nest, the small MARBL test
  domain and the Gulf of Mexico nest at 600 s are unchanged, bit for bit.
  On the Gulf of Mexico nest at 1350 s the clip acts from the first step
  (outflow on the east edge, Courant number up to 1.40; inflow on the
  south edge, 1.46), and the change it makes in the GPU's fields equals
  the change in UCLA ROMS's to within the CPU's own regular-against-strict
  spread, at each of the 8 steps compared.
- Faster cold start with many forcing files: while the grid and restart
  files are read, a few threads per compute rank read ahead the bytes of
  the forcing files that start-up reads next (their headers, every value
  of their time axes, the tide file, the first records), so these small
  reads come from the node's memory (`ROMS_GPU_FRC_WARM`, see Run). On
  Derecho the Pacific basin (8 A100s on 2 nodes, 30 forcing files with
  12 monthly 37-GB surface files, inputs not cached on the nodes) spent
  19-20 s in its forcing set-up and now 3 s; start-up fell from 32-33 s to
  17 s (three runs each). The N2 nest (1 node, 50 forcing files) starts in
  3.4 s instead of 8.8 s. Results are unchanged, bit for bit; netCDF-4
  forcing files are read as before.
- Output files are CDF5 instead of netCDF-4, and the writer ranks write
  them with `O_DIRECT`, each page by one writer, instead of through
  parallel HDF5 (see Run, "Output format and writes"). Names, variables,
  attributes and values are unchanged (compared by value with the
  netCDF-4 output). Values never written read as 0 instead of the fill
  value. HDF5-only readers (`h5py`, xarray's `h5netcdf` engine) cannot
  open CDF5; `ROMS_GPU_OUT_FORMAT=nc4` gave netCDF-4 output as before (removed since).
  Restarts written by the model are read at the next start with the
  `O_DIRECT` reader. `tools/submit_gpu.sh` puts the output directory of
  runs with records of 4 GiB or more on a wide Lustre stripe. Pacific
  basin, 8 A100s on 2 nodes, IMEX 1800 s, 12 h with 6-hourly history (31 GB
  per record) and a restart (2 records of 63 GB), 8 writers per node: history
  records written in 2.7-3.5 s instead of 15-17 s (28-30 s for the one
  staged with the restart), restart records in 4.8-6.4 s instead of
  32-43 s, the end of the run (loop end to exit) 21-22 s instead of
  98-100 s, wall time after start-up 45-46 s instead of 124-126 s.
  The next run reads such a restart (both records and the IMEX state,
  126 GB) in 15.5-16.7 s instead of 190 s. The output stalls during the
  run are unchanged (7-9 s, at the restart steps: the writers do not
  receive while they write).
- Output files are written through all the job's nodes. On more than one
  node `tools/gpu_layout.py` and `tools/submit_gpu.sh` now put writers on
  every node (`ROMS_GPU_NWRITERS`), and the model numbers the writers
  round-robin over the nodes, so each file's writer group spans all of
  them (before, the writers sat on the last node, and in the
  `ROMS_GPU_NWRITERS` mode each group still sat on one node). A node's
  Lustre client writes one shared file at about 1.3 GB/s however many
  writers it has, so the rule is now 4 writers per node per file for large
  records (1 for small ones), and `ROMS_GPU_IO_GROUP` defaults to 4 per
  node that holds writers. `tools/numa_bind.sh` shows each writer and
  forcing-reader rank one GPU, so that their CUDA contexts no longer pile
  up on GPU 0 (see Run, "GPUs"). Pacific basin, 8 A100s on 2 nodes, IMEX
  1800 s, 12 h with 6-hourly history (31 GB per record) and a restart
  (2 records of 63 GB): history records written in 16-18 s instead of
  21-24 s (1.7-1.9 against 1.3-1.5 GB/s per file), restart records in
  33-41 s instead of 47-69 s, output stalls during the run 9 s instead of
  20-26 s, wall time after start-up 124-126 s instead of 174-194 s. On 4
  nodes (16 A100s) the history file is written at 3.6-3.8 GB/s. Results are
  unchanged, bit for bit. One-node layouts are unchanged.
- Faster start-up from classic-format (CDF-1, CDF-2, CDF-5) restart and
  initial files: they are now read with `O_DIRECT` (`ROMS_GPU_PAR_READ`,
  default `direct`; see Run). On Derecho the Pacific basin's 118-GB CDF5
  restart (8 A100s on 2 nodes, input files not cached on the nodes) took
  44-51 s to read and distribute and now takes 8.5-9.5 s; start-up fell
  from 72-85 s to 38-40 s. netCDF-4 files are read as before. Results are
  unchanged, bit for bit, with every file format.
- `imex_pc = 'modes'` (the mode-split preconditioner of the IMEX stage
  solves) is now the default, as in UCLA ROMS (ucla-roms branch
  imex-pc-modes-default, 8c1d6909); it was `'jacobi'`. With the default
  `imex_pc_modes = 0` it builds no modes where the median mode-1 Courant
  number is below `imex_pc_cou_on` and runs the Jacobi path, so those runs
  are unchanged bit for bit (Sargasso Sea at 480 s, K 0: restart files
  and solver lines identical to `dev`; the CCS nest N2 at 600 s and the
  Pacific at 1440 s were K 0 in the port's measurements). Where it keeps
  modes, results change at the level of the solver tolerance and the
  solves are faster (bullet on the new keys below: -6 % per step at
  1440 s, -13 to -20 % at longer steps on the Sargasso Sea).
  `imex_pc = 'jacobi'` gives the earlier results bit for bit. 'modes' needs
  the default fused IMEX path: a namelist that asks for another path (for
  example `imex_pcg_start = 0`) stops at start-up and is told to set
  `imex_pc = 'jacobi'`; the start-up print names the Jacobi
  preconditioner when it is selected. Checked against UCLA ROMS 8c1d6909
  with both codes at their new defaults (Sargasso Sea 'modal', 1440 s,
  2 x 2, 20 steps, strict-parity setting; the automatic switch picks K 1
  on both, with equal IMEX_PCM lines): identical IMEX and free-surface
  iteration sequences, fields within 2.7 times the CPU's strict spread
  (prognostic fields 1.4; the Jacobi control 3.2 and 1.4).
- New IMEX key `imex_corr_adv_clip` in `&imex_igw_settings`, the port of
  UCLA ROMS's key of the same name (CWorthy-ocean/ucla-roms#451,
  0b7a1403), with its default 0.1, its check (a value < 0 stops the run)
  and its `IMEX_CLIP` line. With `imex_corr_adv = 1` the IMEX corrector
  adds X, the step's advective buoyancy change. Where the b_ref
  smoothing leaves a cell whose b_ref varies along its level far more
  than its N2 allows (near the bed and the surface of sloping columns at
  fronts), the implicit correction turned X into a velocity through that
  cell's faces on one level: 1-25 m/s and blow-ups at 810 and 840 s on
  UCLA ROMS's Bay of Bengal nest. The key caps |X| per cell so that the
  cell's own response to X moves its faces, through its along-level
  coupling, by at most that Courant number times dx/dt. The cap is set
  at each operator build from the operator's arrays, so restarts stay
  exact and the restart file is unchanged. 0 turns the clip off and
  gives the earlier results bit for bit; where no cell is clipped the
  default gives them too. `imex_verbose >= 1` prints
  `IMEX_CLIP <step> cell-steps with X clipped since the last line <n> of
  <active>` at each operator build and at the end of the run.
  Checked against UCLA ROMS 0b7a1403 on its Bay of Bengal nest (N5,
  780 s, 36 steps, 4 x 2 tiles, strict-parity setting): the same solver
  iteration counts, the same clipped cells at every step until the
  CPU's own regular and strict builds part (2127 clipped cell-steps on
  the GPU, 2128 and 2145 on the CPU), caps equal to 6e-10, fields within
  5.3 times the CPU's strict spread (5.3 also with `imex_corr_adv = 0`).
  At 840 s on that nest the corrector's largest velocity correction
  stays below 0.5 m/s, where `dev` exceeded 1 m/s at 100 of 300 steps
  (up to 8.4 m/s). The Sargasso Sea and California Current runs clip no
  cell. Cost: +0.2-0.3 % per step.
- BGC subcycling: the sub-pass criterion no longer counts the face across
  an open edge of the boundary row (the row is not advanced by the passes
  and takes inflow upwind at its value), as in UCLA ROMS (ucla-roms #449).
  An inflow of window Courant
  number C there asked for C/(1-C) sub-passes, and the window stopped from
  C of about 0.98. Results change only from the first window in which a
  boundary-row cell raised a level's count: on MiniPac at k = 4, one level
  in one of 24 windows of a day, in the same window as on the CPU, with
  the BGCSUB m and Courant numbers equal to the CPU's.
- `imex_verbose = 2` also prints an `IMEX_RH` line per IMEX stage solve,
  as UCLA ROMS does since ucla-roms #442 (4706b498):
  `IMEX_RH <step> <stage> <iterations> <r0> <r1> ... <r_n>`, the start
  residual and the residual after each iteration, relative to the
  right-hand side in the norm of the stopping test (the reduced diagonal's
  norm with `imex_pc = 'modes'`). The last value is the `IMEX_SOLVE`
  resid; a cold start has r0 = 1. It covers the fused solve in both
  storage kinds, with Jacobi or `'modes'`; `imex_pcg_start = 0` prints
  none, as on the CPU. The values are the sums the solve already brings to
  the host, stored per iteration and printed once per solve, so the
  results are unchanged. On sargasso 'modal' (FP64 solver storage,
  tolerances 1e-12, 2 x 2, 20 steps) the lines equal those of UCLA ROMS
  56ce923d character for character, with Jacobi and with `'modes'` (K 3).
  The lines cost nothing measurable: sargasso 2 x 2 at 1440 s runs
  27.7 ms per step at `imex_verbose = 2` with or without them (26.4 ms at
  1; the difference is the existing level-2 checks).
- New IMEX keys `imex_pc`, `imex_pc_modes`, `imex_pc_cou_on`,
  `imex_pc_cou_k`, `imex_pc_levels`, `imex_pc_ncoarse`, `imex_pc_smoother`
  and `imex_pc_dump` in `&imex_igw_settings`: the port of UCLA ROMS's
  mode-split preconditioner of the IMEX stage solves (ucla-roms PR for
  `imex_pc = 'modes'`, branch imex-pc-modes, bf897292), same keys and
  defaults. With `imex_pc = 'jacobi'` (the default until the change at the
  top of this list) results are unchanged bit for bit. With `'modes'` the K fastest vertical modes of each column are
  taken out of the Jacobi step: each mode's 2-D problem gets one multigrid
  V-cycle (2 or 3 levels, aggregates inside the tile, kernels over the K
  modes at once, the free surface's IPC rings for the halos, the V-cycle,
  the post pass and the z update replayed as a CUDA graph), and the solve
  stops on the norm of the reduced diagonal, so the tolerances keep their
  meaning. `imex_pc_modes = 0` (the default) builds no modes where the
  median mode-1 Courant number is below `imex_pc_cou_on` (the Jacobi path;
  an IMEX_PCM line says so) and otherwise takes K from the mode Courant
  numbers. The modes are rebuilt with the operator (`imex_bref_hours`) and
  at the restart replay; restarts stay exact. Results change at the level
  of the solver tolerance and depend on the tiling at that level. It needs
  the default fused IMEX path (as `imex_corr_adv`). Measured with the
  automatic K (A B B A A B in one job, step medians, 4 A100): Sargasso Sea
  2 x 2 at 1440 s (K 1) 25.7 -> 24.2 ms (-6 %), at 2160 s (K 2) 29.6 ->
  25.7 ms (-13 %), at 2880 s (K 3) 32.8 -> 26.4 ms (-20 %); the CCS nest
  N2 at 600 s and the Pacific at 1440 s (2 nodes) stay on Jacobi (K 0, the
  same cost).
- `imex_corr_adv` is now 1 by default, as in UCLA ROMS (ucla-roms branch
  imex-corr-adv-default, 0595719e), so every IMEX run that does not set
  the key gives different results; `imex_corr_adv = 0` gives the earlier
  results bit for bit. On the CPU the key raised the longest stable step
  by 20 % on the Sargasso Sea (from a developed state), 8-10 % on the
  Hawaii nest and 5-10 % on the Gulf of Mexico nest, and it reduced the
  change of the solution from dt to dt/2. On the GPU it costs 3-6 % per
  step (bullet below). The key still needs the default fused IMEX path: a
  namelist that asks for another path (for example `imex_gpu_stage = 0`)
  now stops at start-up with a message to set `imex_corr_adv = 0`.
- New IMEX key `imex_corr_adv` in `&imex_igw_settings` (added with
  default 0, results unchanged bit for bit; 1 since the bullet above):
  the port of UCLA ROMS's key of the same name (ucla-roms PR for
  `imex_corr_adv`, branch imex-advective-buoyancy, 746cb6f7 and
  6e675129), code-only on both codes. With 1 the corrector
  solve's rhs also gets the step's advective buoyancy change, X = n2c dt
  [A(b*; F) - A(b_ref; PF)] - NW, with A the tracer corrector's own
  advection (UP3 horizontal with its edge, land-curvature and open-edge
  rules, U3 vertical), F the transport of `set_HUV1`, PF its projection,
  and NW the predictor's non-wave change; X is 0 where the vertical
  Courant number exceeds 1. Without it, an internal wave carried by a
  current sees a pressure that lags its position, which limits the
  advective Courant number of IMEX runs (on the CPU the key raises the
  longest stable step by 5-20 % on the test domains). `imex_verbose = 2`
  prints the CPU's `IMEX_ADVB` lines. On the GPU the key needs the default
  fused IMEX path; other paths stop at start-up. Checked against UCLA ROMS
  6e675129 (strict build, FP64 solver storage, tolerances 1e-12, 10 steps,
  records every step): identical IMEX and free-surface iteration
  sequences; sargasso 'modal' within 2.95 times the CPU's regular-to-
  strict difference (2.91 with the key off); the California Current nest
  ('modal', q0 0.789) within 6.5 times at a boundary-layer depth column
  near its south-west open corner (11.3 there with the key off) and 4.8 in
  salt in the San Francisco Bay estuary (4.0 with the key off), within 3.2
  elsewhere (3.9 with the key off); the key's effect on each field (key on
  minus key off) matches the CPU's to two digits; the `IMEX_ADVB` values
  equal the CPU's in all printed digits, at the same cells. Exact restart
  with the key on. Median step (A B B A after a warm-up run, Derecho
  A100): sargasso 2x2 25.42 to 26.21 ms (+3.1 %), Pacific basin 8x1 on 2
  nodes 141.2 to 147.8 ms (+4.7 %).
- Forcing reader (`ROMS_GPU_FRC_READER=1`; `tools/submit_gpu.sh` adds the
  rank by default, `READER=0` leaves it out, and `tools/gpu_layout.py
  --reader` prints the layout with it): one more rank on every
  node reads each surface forcing and boundary record ahead of the model,
  whole and in file order, into the node's page cache. The compute ranks
  read as before, so results are unchanged, but their reads no longer wait
  on the file system at every new record. On Derecho (A100, forcing files
  not yet read by the node, as in any production run) this removed the
  whole cold-read cost: MiniPac physics-only 52.97 to 40.61 ms per step
  (40.67 with the files already cached), MiniPac with MARBL 74.79 to 68.59
  (68.85), Pac physics-only 109.71 to 102.48 (103.01); the first read of
  each monthly boundary file fell from 157-415 ms to 7 ms. No cost when the
  files are already cached. Without a spare rank on every node the run has
  no reader and says so.
- `tools/numa_bind.sh` binds every compute rank of a multi-node job with
  the forcing reader. Before, on N nodes in the default layout, the last
  N-1 compute ranks (world rank 8 of the 2-node 4 + reader | 4 + writer +
  reader layout) ran unbound: the readers shift the world ranks, and the
  script compared them with the compute rank count `submit_gpu.sh`
  passes. It now counts the readers out as the model does, from the node
  index (`PALS_NODEID` or `SLURM_NODEID`). Other layouts bind as before;
  results are unchanged, bit for bit (binding only).
- The 'wet' tile balance weights land by run: without MARBL a land cell
  counts 0.35 of a wet cell (was 0.10), with MARBL it stays 0.10
  (`&tile_settings tile_land_weight`; a value in the namelist is used as
  given, and a start-up line names the weight and where it came from).
  Kernels that also run over land weigh more without MARBL; MARBL's work
  is per wet column. Median step on Derecho A100s, 0.10 to 0.35: Pac
  physics-only split 106.0 to 102.6 ms (2 nodes, 8x1) and 72.5 to 69.7
  ms (4 nodes, 16x1); Pac with IMEX 156.7 to 153.4 and 110.0 to 107.2
  ms; the N2 nest with IMEX 18.9 to 17.9 ms (1 node, 2x2). MiniPac with
  MARBL would have been 0.4 % slower at 0.35, Pac with MARBL 3 % slower
  at 0.25, hence 0.10 there. Memory per GPU falls with 0.35 (Pac 8x1
  IMEX 29.6 to 26.3 GB on the fullest GPU). A multi-tile 'wet' run
  without MARBL that does not set the key gets new tile cuts. With the
  implicit free surface or IMEX its results change at round-off; with
  the split free surface they can too (Pac: 2e-10 relative after 6
  steps, around a new tile edge that crosses islands).
  `tile_land_weight = 0.10` keeps the old cuts. MARBL runs are
  unchanged, bit for bit.

- Averaged MARBL output as UCLA ROMS writes it from 0.13.0 (ucla-roms
  #400). `_bgc_avg` with `wrt_bgc_his = .false.`: the start-up state is
  no longer a sample of the first window, so each record averages the
  steps of the period that ends at its time. Before, the initial state
  was averaged in and each record was written one step early.
  `_cdr` averages (`wrt_cdr_avg`) with `marbl_timestep` > `dt`: the
  fields MARBL updates only on its steps (pH, CO3, the saturation fields
  and depths, FG_CO2, pCO2SURF and their ALT_CO2 twins) are added right
  after the MARBL step that computed them, for the steps since the
  previous MARBL step. Before, they were added for the steps after it,
  and the first record after a restart differed from an uninterrupted
  run's. `output_period_cdr` must now be a whole multiple of the MARBL
  timestep, or the run stops at start-up, as in UCLA ROMS. Runs without
  these outputs, `_bgc_avg` with `wrt_bgc_his = .true.`, and `_cdr` with
  `marbl_timestep` = `dt` are unchanged, bit for bit.
- IMEX step faster on the GPU, results unchanged bit for bit except for one
  rounding-level lever. On the default fused path the IMEX kernels skip
  deep land as the stock kernels do, the mixing split forms its velocity
  only where the stress kernels read it, each PCG iteration exchanges its
  FP32 search direction in one round through the solution's one-cell
  ring, the solution's halo is kept current inside the solve (no exchange
  at its end), and the deterministic reduction spreads its strided sums
  over 16 blocks on tiles of 65536 columns or more. Restart files hold
  zeros in `imex_pgu`, `imex_pgv` at deep land instead of
  history-dependent values (from the third step of a run, once the
  dry-column skip applies). With `fs_gpu_opt` bit 512 (in the default)
  the PCG's reductions of every fused IMEX solve also use the free
  surface's shared-memory sum when all compute ranks share one node: the
  same rounding-level change as for the free surface on four ranks
  (iteration counts unchanged), none on one or two ranks or several
  nodes. New GPU-only key `imex_gpu_timers` (default 0): 1 and 2 print
  `IMEX_WIN` lines with synchronised windows of the IMEX step (the stage
  windows on the fused path). Median step against the previous code
  (A B B A in one job after a warm-up run, Derecho A100; sargasso and the
  nest with equal tiles, Pac with the default 'wet' tiles and land weight
  0.35): sargasso 2x2 -4.4 %, the California Current nest 2x2 -3.1 %,
  Pac 8x1 on 2 nodes and 16x1 on 4 nodes -2.7 % each.
- Namelists written from UCLA ROMS's current template (after 0.14.0) run:
  `&bgc_settings` `bgc_physics_subcycle` and `bgc_physics_timestep` (and the
  testing keys `bgc_subcycle_pos`, `bgc_subcycle_diag`) and
  `&marbl_biogeochemistry_settings` `marbl_balance` are read. Before, any
  of them stopped the run at the namelist read. `marbl_balance = .true.`
  is ignored with a note (see `NAMELIST_COMPAT`).
- Extracted fields (`&extract_data_settings`, the child boundary files
  `<extract_root_name>_bry`): u, v and the tracers are taken at the time of
  the record's stamp (n+1), as zeta, ubar and vbar and the history file
  are (ucla-roms #435). Before, they were one parent step older
  than their stamp, as in UCLA ROMS before that fix. The model state and
  the other outputs are unchanged, bit for bit. Where the child's vertical
  grid equals the parent's, record k of u, v and the tracers now equals
  the old record k+1; with vertical remapping only nearly, since the remap
  now pairs the fields with Hz of the same time (the old record k+1 used
  Hz one step later).
- Periodic grids (a grid file of LLm x MMm points): history, average and
  restart files are written, and a restart from them is exact. Before,
  the first record stopped the run with "NetCDF: Start+count exceeds
  dimension bound" (rho-point slabs started one point too far in a
  periodic direction, `io_server.F90` `add_var`), and initial and
  restart files were read with u and v points one point off
  (`case_io.F90`). Non-periodic runs are unchanged, bit for bit.
- Periodic grids can be set in the namelist: the new optional group
  `&periodic_settings` with `ew_periodic` and `ns_periodic`, UCLA ROMS's
  `EW_PERIODIC` and `NS_PERIODIC` (a key left out is `.false.`; one
  direction may be periodic alone). The grid, initial and
  restart files may each use UCLA ROMS's layout (LLm+2 x MMm+2 whatever the
  periodicity; the interior is read) or roms_gpu's (no boundary points in a periodic direction), and
  a file that fits neither stops the run with the sizes expected. Forcing
  fields on a periodic grid are checked per direction and also accept
  roms_gpu's periodic u (v) faces (LLm, MMm). Before, the GPU model only
  inferred the periodicity from the grid file's size, so a UCLA ROMS
  periodic grid ran as a closed basin without a message. Output keeps roms_gpu's layout. Also fixed: `tile_balance =
  'wet'` (the default) stopped the run on a roms_gpu-layout periodic grid
  file with `mask_rho`.
- Surface forcing on a periodic grid: after each record the forcing
  fields' halo in a periodic direction is the periodic copy of the
  interior, as UCLA ROMS's exchange after each forcing read makes it.
  Before, the halo kept the file's boundary points (UCLA ROMS layout) or
  was never set (roms_gpu layout); either way the stress, heat and
  freshwater fluxes next to the periodic seam were wrong (on a doubly
  periodic seamount with flux forcing, 1e8 times the CPU's strict spread
  at the first step; now 1.8 times). Periodic runs with surface forcing
  change; all other runs are unchanged, bit for bit.
- 2x-coarse surface forcing (`interp_flux_frc`, `interp_bulk_frc`,
  `interp_bgc_frc`) on a grid with an odd LLm or MMm: the last fine rho
  column (row) at the east (north) edge and the u (v) end face take the
  last coarse value, as UCLA ROMS does since ucla-roms #439. Before, the
  GPU model reproduced UCLA ROMS's earlier result there, which mixed in a
  zero from beyond the file: 0.75 times the forcing on that boundary
  ring, 0.5625 times at the corner and half the stress on the u (v) end
  face. Grids with even LLm and MMm, periodic directions and forcing on
  the model grid are unchanged, bit for bit.
- 2x-coarse surface forcing on a periodic grid, and the CDR_LITE
  carbonate sensitivities (`ddic_dco2`, `ddic_dalk`) where one of their
  two records is missing: the forcing halo in a periodic direction is the
  periodic copy of the interior, and the 2x-coarse field is periodic too,
  as UCLA ROMS's exchanges make them. Before, the file's coarse boundary
  points were used in the halo and next to it (on a doubly periodic
  seamount whose coarse file does not hold periodic copies there, 4e13
  times the CPU's strict spread at the first step; now 1.7 times). A file
  whose coarse boundary points are periodic copies gives the same results
  as before, and closed grids are unchanged, bit for bit.
- Forcing on the model grid in the GPU-only interior shape (rho LLm x
  MMm, u (LLm+1) x MMm, v LLm x (MMm+1), no boundary points) on a grid
  with more than one tile: the halo between tiles is now filled from the
  neighbours after each record, as UCLA ROMS's exchange after each
  forcing read does (UCLA ROMS reads LLm+2 only). Before, it was never
  set, so the wind stress from bulk forcing and the tidal potential were
  wrong next to the tile seams and the result depended on the tiling (on
  the 39 x 19 closed basin, 1x1 against 2x2: bulk forcing 7e-4 m/s in u
  at the seam after one step, tidal potential 0.37 m in zeta). Tidal
  fields read in that shape get the same fill. Forcing in the LLm+2 or
  2x-coarse shape is unchanged, bit for bit.
- Rivers next to a tile seam: the split step no longer depends on the
  tiling. On a seam the fast loop forms the free surface on the first
  halo ring itself, from the transports one face beyond it, and sets the
  river transport on the river faces there. A river face whose river cell
  lies two cells beyond the seam (outside the tile's river scan) was not
  listed, so the ring took the transport from the extrapolated ubar
  instead. These faces now take the neighbour's river code at start-up.
  Before, moving a tile cut next to a river cell changed the results at
  round-off (Pac 8x1 with `tile_land_weight` 0.10 against 0.35: up to
  2e-10 relative after 6 steps, around a Kuril island with river cells
  next to the cut at xi 527); now they are bit-identical. Runs without
  rivers, and seams with no such face, are unchanged, bit for bit.
- `rho0` (`&rho0_settings`) is read at run time, as UCLA ROMS reads it:
  one binary runs any reference density. Before, it was a build constant
  (`-DROMS_RHO0`, default 1000), and a namelist with another value
  stopped the run with a request to rebuild; `-DROMS_RHO0` is now
  ignored. A namelist without `&rho0_settings` stops the run, as in UCLA
  ROMS. Runs at rho0 = 1000 are unchanged, bit for bit.
- Cyclic river forcing: a `cycle_length` attribute on `river_time` makes
  the river records a climatology, bracketed across the end of the cycle
  as UCLA ROMS does (and as the GPU model already did for the other
  forcing fields). Before, the GPU model ignored the attribute and
  stopped once the model time left the records. Runs whose river file has
  no `cycle_length` are unchanged, bit for bit.
- The `diag: uv2 couple1 IC-jet` line of `step3d_uv2` prints on probe
  steps only (none with `ROMS_GPU_PROBES=0`). Before, it printed on every
  step on every rank whose initial u is non-zero, and each print
  synchronised the device and read a managed array on the host (5 % of
  the step on the N2 nest with IMEX 'modal'). Results are unchanged, bit
  for bit.
- Diagnostic probes are opt-in: they print only when `ROMS_GPU_PROBES` is
  set to a non-zero value, and a start-up line says so. Before, they were
  on unless `ROMS_GPU_PROBES=0`. The fixed probe points are now global
  indices: each rank prints a point only if the point lies inside the
  grid and inside the rank's own tile, and rank 0 names each point
  outside the grid once at start-up. Before, the points were used as
  local tile indices, so with probes on several probes read outside their
  arrays and the sargasso and N2 cases stopped at the first step with a
  segmentation fault. The probes' single-purpose points (the coastal
  `huv`/`flux` cell and the `rim` sites) follow the same rule, and probes
  that print fixed levels (50, 99) print 0 for a level above `nz` instead
  of reading past the array. Runs with `ROMS_GPU_PROBES=0` are unchanged, bit for
  bit, and so are runs with probes on (except for the probe lines). A run
  that left the variable unset now uses the faster kernels of non-probe
  steps in its first 24 steps too; on the closed basin with rivers and
  CDR that changes results at round-off (1e-13 in `DU_avg1`), on sargasso
  and the N2 nest not at all.
- BGC tracer subcycling (`&bgc_settings bgc_physics_subcycle`,
  `bgc_physics_timestep`; the port of UCLA ROMS #428 and #430): the BGC
  tracers are transported, mixed and forced once per window from the
  transports summed over the window, as UCLA ROMS does it, with its checks,
  restart rule, messages and `BGCSUB` window diagnostics. Rivers, CDR
  releases, CDR_LITE, CFLX_CORR and passive tracers are supported;
  `bgc_subcycle_pos` and `bgc_subcycle_diag >= 2` stop the run at
  start-up. Measured: Pac (8 A100) 1.37x faster at k = 4 (window
  of 4 steps with MARBL every 4) and 1.20x at k = 2, MiniPac 1.28x and
  1.18x. Off by default; runs without it are unchanged, bit for bit. See
  "BGC tracer subcycling" below.
- BGC tracer subcycling together with the IMEX internal-wave step
  (`&imex_igw_settings`): the start-up refusal is gone, as UCLA ROMS dev
  809aa24a runs the combination. The window sums IMEX's corrector
  transports, its 'modal' open faces included. The IMEX tracer predictor
  no longer updates the subcycled tracers, as the stock predictor already
  did not; it would have overwritten one of the time levels that hold the
  BGC state between windows. Runs without subcycling are unchanged, bit
  for bit.
- Pressure fluxes for nesting (`&calc_pflx_settings calc_pflx`): the
  depth-integrated internal-tide energy flux `up`/`vp` of the parent,
  written to the child boundary file (`up_<side>`, `vp_<side>`) as UCLA ROMS
  writes it, with the running means `u_slow`, `v_slow`, `p_slow` in the
  restart. The pressure is the internal-tide pressure of Kelly, Nash and
  Kunze (2010) (ucla-roms eae883ee), and the boundary values are taken by
  index (ucla-roms 4b07d30e).
- Sponge tuning for nested children (`&sponge_tune_settings apply_sponge_tune`): the inflow nudging of the 3-D open boundary
  conditions (velocity and every tracer) is tuned every step so that the
  child's internal-tide energy flux next to each side follows the parent's
  `up`/`vp` from the boundary files; needs `calc_pflx`. The coefficients
  `ub_west`, `ub_east`, `ub_south`, `ub_north` are kept in the restart,
  and `wrt_sponge` writes the fluxes and coefficients of every open side to
  the `_spn` file.
- CDR_LITE: where one of two bracketing carbonate-sensitivity records is
  missing (0), the gas flux now ramps linearly to zero instead of spiking.
- Implicit free surface (`&implicit_fs fs_mode = 'implicit'`, the port of
  ucla-roms' implicit free surface with its defaults): one generalized-alpha
  barotropic step per baroclinic step (two sub-steps of dt/2 by default),
  reduced to a symmetric positive-definite Helmholtz problem for the
  sea-level change and solved by multigrid-preconditioned conjugate
  gradients, replaces the split-explicit fast loop. Without the group, or
  with `fs_mode = 'split'`, the model is unchanged. The settings are those
  of UCLA ROMS's namelist template: `fs_mode`, `fs_nsub` (2), `fs_rho_inf`
  (0.5, in [0, 1)), `fs_tol` (1e-8) and `fs_verbose` (0). UCLA ROMS's
  solver and development settings are read too, and the GPU adds tuning
  settings (`fs_gpu_gather`, `fs_gpu_coarse`, `fs_gpu_graph`, `fs_gpu_opt`,
  `fs_gpu_timers`); see `NAMELIST_COMPAT`. A solve that does not converge
  stops the run. The restart file holds the scheme's state, so a restart
  is exact, and the output files record the scheme (`fs_mode`,
  `fs_rho_inf`, `fs_nsub`) as global attributes.
  - Cost (Derecho, A100, default settings, no output; measured with this
    branch's implicit free surface before its optimization, 64e3bd2, whose
    results this version reproduces bit for bit): mean time per step,
    implicit against split, sargasso 2x2 (4 GPUs on 1 node, dt 480 s)
    16.5 against 36-39 ms (0.44), Iceland0 2x2 (dt 120 s) 26.0 against
    34-36 ms (0.75), Pac 8x1 (8 GPUs on 2 nodes, dt 900 s, tides, rivers)
    115.6 against 121-135 ms (median 118-119; 0.86-0.96). The free-surface
    window is 5.0 ms per step on the 1-node cases and 16.3 ms on Pac: two
    solves of 4.6-6 iterations each, bound by latency (halo exchanges,
    reductions, V-cycles), so the second sub-step adds a fixed 2.4 ms
    (1 node) to 5.5 ms (Pac) per step. With this branch's latency levers
    (`fs_gpu_opt = 65495`, below; measured at 212c26f, this branch before
    its rebase onto the ucla-roms review fixes, same settings): window 3.4,
    3.6 and 14.8 ms, step 15.0, 24.7 and 114.3 ms (median 14.8, 24.5,
    112.0), 0.41, 0.75 and 0.94 of the split step's median. In 2-day runs
    of the same binary (median of three runs per configuration) the
    implicit step takes 0.42 (sargasso), 0.45 (hawaii), 0.44 (warmpool),
    0.74 (Iceland0, 1 node), 0.91 (MiniPac with MARBL, 1 node) and 0.95
    (Pac, 2 nodes) of the split step.
  - Tiling: the implicit step is not bitwise independent of the tiling.
    Its results differ between tilings at about the level of `fs_tol`:
    sargasso, 20 steps, the rms differences between 1x1, 2x2 and 4x1 GPU
    tilings are 0.3-1.3 times the CPU model's own 2x2 against 4x1
    difference (hbbl 1.8 times), and the GPU against the CPU at the same
    tiling 0.6-1.05 times (hbbl 1.8).
  - Not tested on the GPU: periodic domains, `fs_drag_implicit`, sponge tuning
    (`apply_sponge_tune`) together with the implicit free surface, more than two
    nodes. A closed basin and river and CDR volume sources were checked
    during the port's development, not on this branch's gate cases, of
    which only Pac has rivers. Pipe sources and MPI_MASKING are not
    available in the GPU model.
  `fs_gpu_opt` is a bit mask of latency levers (documented in
  `src/device/implicit_fs_data.F90`); the default 65495 turns on all that
  were faster. All but one leave the result bit-identical to
  `fs_gpu_opt = 0`; bit 512 (the solver's sums over the four ranks of one
  node through shared memory) adds them in a different order than
  `MPI_Allreduce`, a rounding-level difference (iteration counts unchanged;
  fields in rms at most 2.1 times the CPU's regular-to-strict build spread,
  at single points up to 3.6 times). A
  solve that meets a NaN or Inf stops the run with a message (the same
  test and message as the implicit free surface of UCLA ROMS).
- IMEX internal-wave step (`&imex_igw_settings` with `imex_igw =
  .true.`; with `.false.` the model is unchanged): the port of UCLA ROMS's IMEX_IGW (ucla-roms
  #433, with the 'modal' open boundary of #434), which treats the
  internal-wave terms of the
  LF-AM3 baroclinic step implicitly (an elliptic solve per stage, PCG
  with FP32 storage, preconditioned by the mode-split preconditioner
  `imex_pc = 'modes'`, which is Jacobi where it builds no modes) so that the baroclinic step can be several times
  longer than the internal-wave limit. It runs on the implicit free
  surface with its defaults. The open boundary is the CPU's 'modal' one
  (the characteristic, per-mode Flather condition of the internal modes,
  implicit in the stage solves), which the default `imex_obc_mode =
  'auto'` selects on a domain whose open sides have 3-D boundary data, as
  on the CPU; 'fixed' keeps the boundary condition's explicit values. Its
  mode build runs on the device at every b_ref rebuild (one thread per
  face column), and the boundary density is the model's EOS. Lateral mixing is a split step from the
  corrected state (`imex_mix_split = 1`). The reference stratification,
  and with it the operator, is rebuilt every 24 model hours
  (`imex_bref_hours`) and earlier where it goes stale
  (`imex_bref_trigger`). Restarts are exact (`imex_rst_state = 1`). The
  settings are those of UCLA ROMS's namelist template (`imex_verbose`,
  `imex_bref_hours`, `imex_rst_state`, `imex_obc_mode`,
  `imex_obc_tref`); keys removed from UCLA ROMS on
  2026-11-13 stop the run with a message, and `NAMELIST_COMPAT` gives
  the sed line that deletes them.
  - Checked against UCLA ROMS #433 and #434 (strict build, FP64 solver
    storage, tolerances 1e-12) on sargasso (dt 1440 s, sponge, 20
    steps; 'fixed' and 'modal'), a closed basin with walls and lateral
    viscosity ('fixed', 20 steps) and a California Current nest
    ('modal', 36 steps of 600 s, three boundary settings): identical
    IMEX and free-surface iteration counts. With 'fixed', prognostic
    fields are within 2.1 times the CPU's own regular-to-strict build
    difference and every restart variable within 5.3 times (the
    largest: the surface boundary-layer depth, at a mixing threshold).
    With 'modal', prognostic fields are within 2.9 times on sargasso
    (the stored surface water flux, `fs_qd`, reaches 19 times at one
    step at four interior points around one column whose boundary-layer
    depth sits at a mixing threshold; 2.7 with `fs_gpu_opt` bit 512 off)
    and every restart variable
    within 4.1 times on the nest, except in its last steps with all
    boundary settings at non-defaults: up to 9.5 times, and 36 times at
    single points next to the San Francisco Bay estuary, where the
    CPU's own build difference is largest.
  - Cost (Derecho, A100, no output, from the mean step after the first
    10, reference stratification rebuilt every 24 hours, every scheme
    from the same commit; sargasso and the nest with equal tiles,
    `tile_balance = 'uniform'`; the Pacific basin with the default
    `tile_balance = 'wet'` and land weight 0.35): sargasso 2x2 (1 node)
    1.51 s per simulated day at dt 1440 s against 6.42 for the split
    step at 480 s (0.23) and 2.65 for the implicit free surface alone at
    480 s; the California Current nest (2x2, 1 node, tides, rivers) 2.38
    at 600 s against 11.16 (split, 150 s; 0.21) and 6.61 (implicit,
    150 s); Pac 8x1 (2 nodes, tides, rivers) 7.18 at 1800 s against 10.05
    (split, 900 s; 0.71) and 9.64 (implicit, 900 s). 'modal' adds 0.1 %
    per step to 'fixed' on Pac and about 2 % on the nest.
- Tides (`&tidal_frc_settings`) cost less per step. The per-constituent
  cos/sin of each call go to the device by one asynchronous copy instead
  of through managed arrays that the host wrote and the first tide kernel
  then faulted back (on the California Current nest that kernel took
  0.26-0.29 ms; it now takes 0.01 ms). The second call of a step keeps
  the tidal potential of the first, evaluated at the same time.
  California Current nest with
  IMEX (2x2, 1 node, 15 constituents, potential only): 17.72 to 16.68 ms
  per step (-5.9 %); Pac (8x1, 2 nodes, boundary and potential tides):
  156.4 to 155.9 ms (-0.3 %, within the run-to-run spread). Results are
  unchanged, bit for bit.
- Results change where the lateral viscosity is nonzero (`visc2`, the
  sponge `v_sponge`), as in UCLA ROMS (CWorthy-ocean/ucla-roms#473): the
  depth integral of the 3-D viscous tendency enters the barotropic forcing
  `rufrc`/`rvfrc` times the u- and v-point areas `dm_u dn_u` and
  `dm_v dn_v`. Before, it entered divided by the cell area (per unit area
  in a sum that is area-integrated everywhere else), so the barotropic
  mode got almost no lateral viscosity and the 3-D coupling then removed
  the depth mean of the viscous increment: the sponge did not damp
  `ubar`, `vbar` and `zeta`. Runs without lateral viscosity are unchanged
  bit for bit.
- Namelist: `parallel_io` (`&pio_settings`, default `.true.`), as in UCLA
  ROMS after 0.16.0: the GPU reads and writes joined files only, so
  `parallel_io = .false.` (UCLA ROMS's per-rank files) stops the run.
  `pio_stride` and `pio_direct_read` are read and ignored.
- Namelist: `use_marbl` (`&marbl_biogeochemistry_settings`, default
  `.false.`) switches MARBL on, as in UCLA ROMS after 0.16.0; before,
  `nt_bgc > 0` did. `nt_bgc` must be 0 without it and MARBL's tracer count
  with it, or the run stops. A MARBL case must add `use_marbl = .true.`.
- Namelist: `salinity` and `mpi_masking` (`&param_settings`), as in UCLA
  ROMS after 0.16.0. `salinity = .false.` (a temperature-only run) stops
  the run; `mpi_masking` is read and ignored (it only sets how UCLA ROMS
  splits the domain).
- Namelist: `sponge_profile` (`&v_sponge_settings`: `'linear'`, the
  default, or `'cosine'`) and `linear_drag` (`&bottom_drag_settings`,
  default `.false.`), as in UCLA ROMS after 0.16.0. `ana_grid`,
  `ana_initial` and `ana_vmix` are read and stop the run when `.true.`.
- Namelist: `surf_frc_type` (`&surf_frc_settings`: `'bulk'`, the default,
  `'flux'` or `'none'`) chooses the surface forcing, as in UCLA ROMS after
  0.16.0. Before, the forcing files' variables chose it. Every variable of
  the chosen type must be in the files (before, some were 0 when missing);
  a flux-forced case must set `'flux'`, one without surface forcing
  `'none'`.
- Namelist: `&periodic_settings` (`ew_periodic`, `ns_periodic`, default
  `.false.`) sets the periodic directions, as in UCLA ROMS after 0.16.0.
  The size of the grid file no longer does: a grid file of LLm x MMm points
  (doubly periodic) needs both keys, and stops the run without them.
- Namelist: `&open_boundary_settings` (`obc_west`, `obc_east`, `obc_south`,
  `obc_north`, default `.true.`) sets the open sides, as in UCLA ROMS after
  0.16.0. Before, the sides with `zeta` or barotropic velocity data in the
  boundary files were open; a domain whose files hold only some sides must
  now set the others to `.false.`. Boundary data missing on an open side stop
  the run (before, missing `u`, `v`, `temp`, `salt` and MARBL tracers were
  0), and so do the schemes the GPU does not have.
- Namelist: `use_boundary_sponge` (`&v_sponge_settings`, default `.true.`)
  switches the sponge along the open boundaries, as in UCLA ROMS after
  0.16.0, where it replaces the `SPONGE` cpp key. Runs without the key are
  unchanged. A negative `v_sponge` stops the run (before, its momentum part
  was ignored).
- Namelist: a surface restoring switch (`sflx_corr`, `qcorrection`,
  `cflx_corr`) that is on stops the run if its coefficient group
  (`&sss_correction`, `&sst_correction`, `&dic_alk_correction`) is missing,
  as in UCLA ROMS; before, 7.777 cm/day was used.
- Namelist: `ub_tune` (`&sponge_tune_settings`) is renamed
  `apply_sponge_tune`, as in UCLA ROMS after 0.16.0; a namelist with the old
  name stops at the read. `sponge_avg` defaults to `.true.`, as in UCLA
  ROMS (before, `.false.`), and the `_spn` period is checked against the
  restart period only when the tuning is on.
- Upscaling (`do_upscale`) works without MARBL in runs with CDR_LITE
  tracers: the `_uscl` files then hold the fluxes of those tracers only, as
  in UCLA ROMS after 0.16.0.
- Upscaling output follows current UCLA ROMS (it followed versions before
  0.13.0), so `_uscl` files change. The fluxes include the horizontal mixing
  across the open boundaries (sponge, `tnu2`); before, advection only. Each
  record averages one window, with `avg_begin_time` and `avg_end_time`; there
  is no extra record at the first step, the last step is counted once, and a
  partial last window is written. A file is named after the start of its
  first window. `uscl_to_cdr.py` of UCLA ROMS 0.13.0 and later reads them.
- BGC output follows UCLA ROMS: the MARBL tracers and diagnostics are in the
  `_bgc`, `_bgc_avg`, `_bgc_dia` and `_bgc_dia_avg` files (double), each with
  its `&bgc_settings` switch, period and records per file, and no longer in
  `_his`. A program that reads them from `_his` must read `_bgc` and
  `_bgc_dia`, and the namelist must set `wrt_bgc_his` and `wrt_bgc_dia_his`.
  A stream that is on needs its period and `nrpf_*` above 0 (before, 100 s and
  20 for `_bgc_avg`), and `output_period_bgc_avg_dia` must be a multiple of
  the MARBL timestep. A list that names no tracer, or no diagnostic, writes
  all, as in UCLA ROMS.
- Averages follow UCLA ROMS 0.16.0. `_avg` and `_bgc_avg` average `u`, `v`
  and the tracers at the end of each step (before, one step earlier, at the
  start), and both carry `avg_begin_time` and `avg_end_time`. The vertical velocity `w` in `_his`
  and `_avg` uses `u` and `v` of the record's time.
- `wrt_passive` in `&ts_output_settings` (default `.true.`), as in UCLA ROMS
  after 0.16.0, puts the generic passive and CDR_LITE tracers in `_his`. It
  replaces the GPU-only `&passive_tracers write_passive`; a namelist that
  still has that key stops at the read.
- History files name the salinity diffusivity `AKs`, as UCLA ROMS (before,
  `Aks`).
- Child boundary data (`do_extract`): the parent velocities are rotated
  into the child frame by the right angle where the parent grid angle
  crosses +-pi near a child boundary (parent grids whose xi axis points
  close to due west, polar grids). The parent angle at each boundary point
  was a linear average of the four parent angles around it, which across
  the wrap gives an angle up to 180 degrees off; the four are now made
  consistent first, as in UCLA ROMS. Results where the angle does not wrap
  do not change.
- A grid file marked Cartesian (its variable `spherical = 'F'`) stops the
  run at start-up, as in UCLA ROMS (CWorthy-ocean/ucla-roms#545), where it
  now stops with `spherical = .true.` (the default): the GPU's grids are
  spherical. Before, the GPU ran on such a file (with `f` from its
  `lat_rho` when it has one). As in UCLA ROMS, a grid file without the
  variable, or with one that cannot be read as a character (e.g. a
  netCDF-4 string), stops too; before, the GPU did not read it.
- `parallel_io` (`&pio_settings`) defaults to the build's value in UCLA
  ROMS, so its template leaves the key out. The GPU's default stays
  `.true.` (joined files, as a `make PIO=yes` build); the stop message for
  `parallel_io = .false.` now says the key can be left out. No change in
  behaviour.
- Child boundary data (`do_extract`): a nesting-file point that would be
  interpolated only from parent land stops the run at start-up, as in
  UCLA ROMS (CWorthy-ocean/ucla-roms#548), with a message naming the
  object, the stencil, the number of such points and the first of them
  (its index and parent position in the nesting file). Before, the
  normalization of the land-masked weights divided 0 by 0 and the child's
  boundary data were NaN. Only the stencils a point uses count: the rho
  points around it always, the rho points west (south) of a `u` (`v`)
  point only when the child's vertical grid differs from the parent's,
  and the u and v points around it for any velocity. Valid points are
  unchanged bit for bit.

## Numerics

The GPU model implements one configuration of UCLA ROMS, the one in common
use with MARBL; other CPU options are not available. In ROMS terms:

- Spherical curvilinear grids (`&grid_settings spherical`, `curvgrid` at their default `.true.`)
- Momentum advection and Coriolis (`&numerics_settings uv_adv`, `uv_cor` at their default `.true.`)
- SM09 s-coordinate, Shchepetkin pressure-gradient scheme
- Split nonlinear equation of state (`&numerics_settings eos = 'nonlinear'`, the default)
- LF-AM3 predictor / corrector time stepping
- Split-explicit barotropic mode (FB AB3-AM4) with the `weight(1:2,1:nfast)` filter, or the implicit free surface (`&implicit_fs`)
- Thickness-aware C4 predictor / U3 corrector vertical advection
- UPSTREAM_TS horizontal tracer advection; `&numerics_settings upstream_ts_land_curv` (default `.false.`, as UCLA ROMS) drops the curvature term at faces next to land
- LMD94 interior mixing and KPP surface and bottom boundary layers (SMOOTH_RIG, INT_AT_RHO_POINTS, SMOOTH_HBL, Jwt=1): `&vertical_mixing_settings` `lmd_mixing`, `lmd_kpp`, `lmd_bkpp`, `lmd_nonlocal`, `lmd_rimix` at their default `.true.`
- Not available (the run stops): NHMG, isoneutral advection (`adv_isoneutral`), parabolic splines (`parabolic_splines`), the linear equation of state (`eos = 'linear'`), any LMD setting turned off, convective mixing (`lmd_convec`), `spherical`, `curvgrid`, `uv_adv` or `uv_cor` turned off

## BGC tracer subcycling

`&bgc_settings bgc_physics_subcycle = .true.` transports, mixes and forces
the BGC tracers (every tracer after temperature and salinity: MARBL, the
CDR tracers, passive tracers) once per window of `bgc_physics_timestep`
instead of every time step, as UCLA ROMS does since #428 and #430. The
physics still steps every `dt`; the window uses the corrector transports
and the vertical diffusivity summed over the window, so it conserves each
tracer's content and keeps a uniform tracer uniform. MARBL runs at the end
of a window, at its own `marbl_timestep`. Physics results are unchanged,
bit for bit.

- **Settings.** `bgc_physics_timestep` is the window length in seconds, a
  whole multiple of `dt` that divides `marbl_timestep` (0, the default:
  `marbl_timestep`; without MARBL it must be set). The run stops at
  start-up, naming the nearest valid lengths, if it is not. With MARBL every
  4 steps, a window of 4 steps (k = 4) is the fastest setting, and a window
  of 2 steps (k = 2) is in between; UCLA ROMS's documentation of the feature
  discusses the accuracy of each. Restarts must fall on window boundaries
  (`output_period_rst` a multiple of the window; the run starts on a window
  boundary).
- **Speed** (Derecho A100, 130 steps, no output, forcing reader on,
  against today's setting: MARBL every 4 steps, BGC tracers transported
  every step):

  | case (ms per step, steady mean) | today | k = 2 | k = 4 | speed-up k = 2 / k = 4 |
  |---|---:|---:|---:|---:|
  | MiniPac, 4 A100 (1 node) | 67.89 | 57.36 | 53.04 | 1.18x / 1.28x |
  | MiniPac, implicit free surface | 61.61 | 51.08 | 46.82 | 1.21x / 1.32x |
  | Pac, 8 A100 (2 nodes) | 182.31 | 152.18 | 133.42 | 1.20x / 1.37x |
  | Pac, implicit free surface | 178.12 | | 129.29 | - / 1.38x |
  | Pac with rivers (51 729) | 184.31 | | 135.39 | - / 1.36x |

  The gain is smaller than UCLA ROMS's (1.6-1.9x at k = 4) because the
  BGC transport is a smaller part of a GPU step (about 40 %, against 60 %
  on the CPU). Without the forcing reader the gains are the same (MiniPac
  k = 4: 1.28x).
- **Supported:** rivers, CDR releases in all four modes, the CDR_LITE and
  CFLX_CORR surface fluxes, any number of passive tracers with or without
  MARBL, split and implicit free surface, the IMEX internal-wave step
  (`&imex_igw_settings`, 'modal' or 'fixed' open boundary), any tiling.
- **Not on the GPU yet** (the run stops at start-up): the positivity
  limiter `bgc_subcycle_pos` and its test `bgc_subcycle_diag >= 2`.
  Upscaling output and `apply_sponge_tune` are refused, as in UCLA ROMS.
- **Diagnostics:** `bgc_subcycle_diag = 1` prints UCLA ROMS's `BGCSUB` and
  `BGCSUBNEG` lines for every window (Courant numbers, sub-passes,
  continuity, the shadow uniform tracer, the worst per-tracer budget
  residual, new negatives). The run timers report the window's parts.
- **Differences from UCLA ROMS:** the window is ported routine by routine
  with the CPU's operand order, so the results differ from the CPU's only by
  rounding, as the stock tracer step does: the per-window sub-pass counts
  and Courant numbers equal the CPU's to the printed digits, and GPU minus
  CPU is of the size of the CPU's own strict-minus-regular rounding spread
  (next item). Two GPU-only details: the budget residual is summed in a
  fixed order over columns, so it prints about 10 times smaller than the
  CPU's (both are rounding); and river faces in a tile's outer halo row are
  summed by the rank that needs them, where the CPU exchanges the sums (the
  same values). `marbl_balance` has no effect on the GPU.
- **Validation:** against UCLA ROMS dev 5c8034bf on its `bgc_real_marbl`
  test domain, a closed basin with a river and CDR releases, MiniPac and
  Pac: the per-window sub-pass counts and Courant numbers equal the CPU's to
  the printed digits (on MiniPac over the first 20 hours, after which the
  two models' physics drift apart chaotically; the sub-pass counts stay
  equal over 3 days), GPU minus CPU of the BGC tracers stays within 5 times
  the CPU's strict-minus-regular spread at the maximum and 4 times in rms
  over the first 16 steps (MiniPac: outside the rounding-sensitive spot
  described in AGENTS.md), and the subcycling effect after 1 and 3 days of
  MiniPac (k = 4 minus stock) matches the CPU's: ratio 0.985-1.000,
  correlation 0.977-0.9999 at day 1, relative rms within 0.2 % of the CPU's
  at day 3. Restarts on window boundaries are exact, and results do not
  depend on the tiling (split free surface).
- **With the IMEX internal-wave step:** against UCLA ROMS dev 809aa24a
  (mbg, k = 2, 4, k = 2 with MARBL every 4, implicit free surface,
  'fixed' boundary, forced sub-passes; MiniPac k = 4, 'modal' boundary):
  physics bit-identical with subcycling on and off, the sub-pass counts
  and Courant numbers equal to the CPU's in every window, the effect of
  subcycling equal to the CPU's (ratio 1.0000, correlation 1.000000), and
  an exact restart inside an IMEX operator-rebuild period. The GPU's IMEX
  step at its default settings differs from the CPU's by more than the
  CPU's strict-minus-regular spread, with or without subcycling;
  subcycling does not widen that difference. Like the IMEX step itself,
  the combination is not bitwise tiling-independent (rounding-level
  differences).
- **Testing:** `tools/bgcsub_gates.py` runs the fast gate set on a small
  MARBL case (AGENTS.md, "Testing").

## Validation

A GPU model and a CPU model cannot produce bit-for-bit identical results: the
compilers round arithmetic differently (the CPU build, for example, fuses
multiplies and adds into one rounding step), so the two models differ in the
last digit from the first time step. The question is whether the differences
are only rounding, or whether the GPU model solves slightly different
equations. All the tests below were run on the California Current System
(CCS) at 4 km resolution, 672 x 1344 x 100 grid cells, with rivers, a closed
boundary and coastal alkalinity releases, against UCLA ROMS 0.11.0.
Detailed results of the comparisons are available on request.

**After one time step the differences are rounding.** As a yardstick, we
built the CPU model twice, once with its usual fast floating-point settings
and once with strict ones; the two CPU builds differ only by rounding. GPU
minus CPU is the same size as that difference, everywhere in the domain
(maps below). It stays within a factor of 3 of the yardstick over the first eight
steps, and at every stage inside the time step (checked on a smaller
Iceland domain), in physics, MARBL and
the CDR tracers, including near river mouths and the alkalinity releases. A
line-by-line comparison of the two source codes found the same discrete
equations; the few small differences it found were fixed in v0.1.1-beta.

![Two maps of the CCS domain coloured by the size of the surface-temperature difference after one 450-second time step: GPU minus CPU (left) and CPU strict minus CPU standard floating point (right). Both show the same speckle at 1e-15 to 1e-12 degC.](docs/validation_roundoff.png)

**Over months, the GPU model gives the same CDR outcomes as the CPU model.**
Ocean eddies are chaotic: a rounding-sized difference grows within weeks
into a visibly different eddy field, so after a few weeks any two runs
differ in detail, whichever model made them. We therefore ran each model 20
times, each run starting from the same 1 January 2013 ocean state plus its
own random 1e-6 degC temperature noise, and asked whether the 20 GPU runs
and the 20 CPU runs are drawn from the same distribution of outcomes. Each
run released alkalinity at ten coastal sites from Sitka, Alaska, to Baja California
from 1 February to 1 May.

- The fraction of released alkalinity that becomes CO2 uptake (the uptake
  efficiency a CDR study reports) agrees: for all ten sites together, the
  GPU and CPU means differ by 0.15% on 1 May. At single sites the means
  were shown to be within 1% of each other in 31 of 33 site and date
  combinations; at the other two, the run-to-run spread at those sites is
  too large for 20 runs to settle a 1% question either way. Splitting the
  40 runs into two random groups of 20 gives such cases about as often.
- On 264 measures of uptake, plume size, position and depth, and physics,
  the GPU runs fall among the CPU runs the way further CPU runs would, with
  no sign of a bias or of a different amount of variability.
- Maps of the plumes, sea-surface temperature and sea level show no region
  where the GPU runs depart from the CPU runs.

![Depth-integrated alkalinity plumes on 30 April from four of the ten release sites. Rows: a CPU run and a GPU run from the same initial state, and a CPU run started 1e-6 degC away. At each site the three plumes share their large eddies and differ in detail.](docs/validation_plumes.png)

The plumes on 30 April, 88 days into the release, at four of the ten sites.
The top two rows are a CPU run and a GPU run from exactly the same initial
state; the bottom row is a CPU run started 1e-6 degC away. The GPU run
differs from the CPU run by no more than the second CPU run does.

## Performance

The CCS 4 km runs above, 120 days each, on NCAR's Derecho. The CPU model
ran on 512 AMD EPYC cores (4 CPU nodes); the GPU model on 8 NVIDIA A100
GPUs (40 GB) on 2 GPU nodes. "MARBL" is the full biogeochemistry with the CDR
tracers; "CDR_LITE" is the CDR tracers alone, without MARBL. Times are for
the whole job, including start-up and all output.

| | CPU, MARBL | GPU, MARBL | CPU, CDR_LITE | GPU, CDR_LITE |
|---|---:|---:|---:|---:|
| Hardware | 512 cores | 8 A100 | 512 cores | 8 A100 |
| Nodes | 4 | 2 | 4 | 2 |
| Seconds per time step | 1.010 | 0.177 | 0.355 | 0.078 |
| Wall-clock time for 120 days | 6.49 h | 1.14 h | 2.28 h | 0.51 h |
| Node-hours for 120 days | 26.0 | 2.3 | 9.1 | 1.0 |
| Simulated years per day | 1.2 | 6.9 | 3.5 | 15.6 |
| GPU memory used | | 14-18 of 40 GB | | 6-8 of 40 GB |

Per time step the GPU model is 5.7 times faster with MARBL and 4.6 times
faster without, on half as many nodes; per node, 11 and 9 times. The run
uses each GPU's memory less than half, so it would also fit on fewer GPUs.

## Acknowledgements

roms-marbl-gpu is derived from the ROMS model developed by the CESR-lab group at
UCLA ([CESR-lab/ucla-roms](https://github.com/CESR-lab/ucla-roms)). We thank
them for their collaboration and their contributions to this work.

## License

roms-marbl-gpu is derived from UCLA ROMS (https://github.com/CWorthy-ocean/ucla-roms)
and is distributed under the GNU General Public License, version 3 (see
`LICENSE`). MARBL is distributed under its own license
(`MARBL/LICENSE.txt`).

## Contact

For questions or help, contact scott@cworthy.org.
