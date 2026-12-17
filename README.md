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
nodes. It writes the same output files as the CPU model. A namelist that
switches on a CPU feature the GPU model does not have yet stops the run at
start-up and lists the switches.

## Getting started

### Requirements

- NVIDIA GPUs and the NVIDIA HPC SDK (`nvfortran`; developed with 25.9).
- MPI with Fortran bindings. A CUDA-aware MPI is optional: it lets halo
  exchanges go straight from GPU to GPU; otherwise they go through pinned
  host memory.
- NetCDF-C and NetCDF-Fortran built with parallel I/O (parallel HDF5);
  `nf-config` and `nc-config` on the `PATH`.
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
    writers are spread over the nodes. If the compute ranks do not number
    `np_xi x np_eta` the run stops and prints the layout it expected.
  - `ROMS_GPU_NWRITERS` unset: the first `np_xi x np_eta` ranks compute and
    every extra rank is a writer, so the writers sit on the last node.
  `python3 tools/gpu_layout.py namelist.nml [--per-node]` prints the
  suggested numbers (compute ranks, writers, total, a PBS select line, and
  with `--per-node` the writers per node); `tools/submit_gpu.sh <job script>
  [PERNODE=1]` does the same and submits a PBS job with them.
- **GPUs:** a compute rank uses GPU (its rank on the node mod the number of
  visible GPUs), so place ranks node by node and make all of a node's GPUs
  visible to every rank. `tools/numa_bind.sh` (launch with `mpiexec
  --cpu-bind none ... tools/numa_bind.sh <exe> run <namelist>`) pins each
  GPU rank to the CPU cores next to its GPU.
- **Environment:** set `MPICH_GPU_SUPPORT_ENABLED=1` to use GPU-to-GPU halo
  exchange (CUDA-aware MPI required); leave it unset otherwise.
- **Namelist:** the UCLA ROMS 0.17 namelist: the same groups, keys,
  defaults and required groups, and the same stops on retired and unknown
  names, so one namelist runs on both models. `src/namelist.nml` is the
  template: UCLA ROMS's template unchanged, then a GPU-only section
  (`&tile_settings`, `&passive_tracers`). Set `np_xi` and `np_eta` (GPU
  tiles), `nt_bgc` (32 with MARBL) and `nt_passive` in `&param_settings`,
  and `rho0` in `&eos_settings` (required; a run-time value). MARBL runs with
  `use_marbl = .true.` in `&marbl_biogeochemistry_settings`. Paths are
  relative to the namelist file. A setting the GPU model does not implement
  (for example `eos = 'linear'`, `vmix_scheme = 'background'`, a CPU-only
  group switched on) stops the run at start-up, naming the key; so does a
  retired or unknown group or key (`src/host/namelist_scan.F90`), and a
  group with a key the GPU model does not know stops naming the group.
  `NAMELIST_COMPAT` lists what each release reads and what stops. Convert a
  0.16 namelist with UCLA ROMS's `Tools-Roms/convert_cppdefs.py
  --namelist-only`.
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
  `&surface_restoring_settings restore_sss / restore_sst / restore_dic_alk`,
  each with its rate (see `NAMELIST_COMPAT`).
- **MARBL forcing:** `dust` and `iron` are always read, `xco2_air` and
  `xco2_air_alt`, `nox` and `nhy` with `&marbl_biogeochemistry_settings use_xco2air_forcing`,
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
  each release reads (0.11.0 up to v0.1.3-beta, 0.17.0 next) and the later
  keys it does not.
- **Output files** are named as UCLA ROMS names them,
  `<output_root_name>_<stream>.<YYYYMMDDHHMMSS>.nc` (streams `his`, `rst`,
  `avg`, `bgc`, `bgc_avg`, `bgc_dia`, `bgc_dia_avg`, `cdr`, `cdrtrc`, `cdrgas`, `rnd`, `uscl`, and
  `<extract_root_name>_bry`), where the date is the model date at which the
  file is started, counted from `&time_stepping reference_date`
  (default 2000/1/1). `ocean_time` is in seconds, with `long_name = "Time
  since YYYY/MM/DD"`. Files are whole (not split by rank) NetCDF-4.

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
- `tnu2` (`&horizontal_mixing_settings`) is used: each tracer's harmonic diffusivity is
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

- `tools/cmp_nc.py` compares values as stored, bit for bit, as its header
  says: `0.0` and `-0.0`, NaNs with different payloads, and different
  storage types (float32 against float64, packed against unpacked) now
  differ instead of reading as bit-identical. A NaN in one file only is
  counted instead of showing as `max diff 0.000e+00`, and files without an
  `ocean_time` or `time` dimension, or with different record dimension
  names, are compared instead of stopping with a `KeyError`.
  Integer difference magnitudes are computed before conversion to
  floating point, avoiding false zero differences for large integers.
  Character arrays report differences without numerical conversion.
- Namelist (breaking): the GPU model reads UCLA ROMS's 0.17 namelist, with
  its defaults, required groups and keys, and its stops on retired and
  unknown names (`NAMELIST_COMPAT`; template `src/namelist.nml`, kept equal
  to UCLA ROMS's by `tools/check_namelist_template.py`). A 0.16-era
  namelist stops at start-up with the new name; convert it with UCLA ROMS's
  `Tools-Roms/convert_cppdefs.py --namelist-only`, then change by hand the
  GPU-only names `n` (now `nz`), `ininame` (`inifile`), `nrrec` (gone),
  `frcfile` (`frcfiles`), `&tides_settings` (`&tidal_frc_settings`) and
  `&passive_tracers n_passive` (`nt_passive`). Moves and renames:
  `&periodic_settings`, `&open_boundary_settings` and `&ubind_settings` into
  `&boundary_settings`; `sflx_corr`, `qcorrection`, `cflx_corr` and their
  rate groups into `&surface_restoring_settings` (`restore_sss`,
  `restore_sst`, `restore_dic_alk`, `dSSSdt`, `dSSTdt`, `dCdt`); `eos` and
  `&rho0_settings` into `&eos_settings`; the MARBL forcing keys from
  `&bgc_settings` into `&marbl_biogeochemistry_settings`;
  `lmd_mixing` and `ana_vmix` into `vmix_scheme`; the three CDR forcing
  logicals into `cdr_forcing_type`; `output_period_uscl` and `nrpf_uscl`
  into `output_period_upscale` and `nrpf_upscale`; the BGC diagnostics
  period keys into `output_period_bgc_dia_his`, `nrpf_bgc_dia_his`,
  `output_period_bgc_dia_avg` and `nrpf_bgc_dia_avg`. `parallel_io` and
  `use_boundary_sponge` are gone (the build decides the file layout; no
  sponge is `v_sponge = 0`). `rho0` is a required run-time value in
  `&eos_settings` (it was a build constant, 1000), so `-DROMS_RHO0` is gone.
  The required groups and keys are UCLA ROMS's. Defaults now as UCLA ROMS:
  `wrt_W` `.true.` (was `.false.`), `output_period_rst` 100 (2000), `ubind` 0 (0.1), and no default
  restoring rate (7.777 cm/day); a case that relied on the old defaults
  must set them. Groups and keys of CPU-only features are read with the
  CPU's key lists, so a misspelled key stops the run (`feature_guard.F90` is
  gone; its checks are in the readers).
- Namelist (breaking): the GPU reads ucla-roms 0.17's folded groups. Five
  groups are retired and stop at start-up with the new place:
  `&reference_date_settings` (`reference_date`) and `&stdout_diag_settings`
  (`code_check_mode`) are keys of `&time_stepping` now, and
  `&lateral_visc_settings` (`visc2`), `&tracer_diff2` (`tnu2`) and
  `&gamma2_settings` (`gamma2`) are keys of the optional
  `&horizontal_mixing_settings`. `Tools-Roms/convert_cppdefs.py
  --namelist-only` converts a namelist. `code_check_mode` is used only for
  the extra report lines of `marbl_tendency_limit = 'cell'`.
- Namelist: `wrt_avg_temp` and `wrt_avg_salt` default to `.true.`, and
  `wrt_temp` and `wrt_salt` stay `.true.` as in v0.1.3-beta (ucla-roms 0.17's
  defaults): temperature and salinity are in the history and the averages
  files unless a namelist turns them off.
- Namelist: UCLA ROMS settings that the GPU model reads but cannot honour
  now stop the run at start-up, naming the key, instead of being ignored:
  `diag_uv`, `diag_trc` (before: a warning) and `wrt_swflx` set to
  `.true.`, `fs_selftest > 0` with the implicit free surface, and a `marbl_config_file` that does not exist (before, MARBL ran with its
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
  list averages every tracer), as in UCLA ROMS. Their default is `.true.`
  (see "Changes after v0.1.3-beta").
- MARBL forcing: `&marbl_biogeochemistry_settings use_xco2air_forcing`,
  `use_nox_forcing` and `use_nhy_forcing` (default `.true.`) switch the reading of atmospheric xCO2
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
  - Not tested on the GPU: `fs_drag_implicit`, sponge tuning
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
- CDR volume releases (`cdr_volume`), as in UCLA ROMS (CWorthy-ocean/ucla-roms#470):
  the output vertical velocity `w` (history and averages) now includes the
  released water, as `omega` already did, so `w` changes above the release
  cells; and the weight sum that normalizes each parameterized release now
  adds each cell's column first and then the cells in global (j, i) order,
  the CPU's new tiling-independent order (the GPU's sum was already
  tiling-independent; multi-cell releases change at the rounding level).
  The release volume is also set before the start-up diagnostics, as on
  the CPU, so the initial history record's `omega` and `w` include it.
  Runs without CDR releases are unchanged bit for bit.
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
- Namelist: the GPU reads and writes joined files only, as a UCLA ROMS
  `make PIO=yes` build; the file layout is not a namelist setting
  (`parallel_io` is retired and stops the run). `pio_stride` and
  `pio_direct_read` (`&pio_settings`) are checked as UCLA ROMS does and
  otherwise ignored.
- Namelist: start-up checks of UCLA ROMS the GPU now has (`NAMELIST_COMPAT`):
  with `wrt_file_rst`, every output stream that is on needs `nrpf_*` times
  its period to divide `output_period_rst`; `dt` must divide the `his`, `avg`
  and BGC output periods; the MARBL step must not exceed 10800 s; `pio_stride`
  and `pio_direct_read` are validated; `ana_tides` and the `wrt_*_dia` keys
  stop only where UCLA ROMS uses them. The minipac example's `nrpf_his` and
  `nrpf_bgc_*` are now 12 (they were 100, which UCLA ROMS refuses with
  `output_period_rst = 259200`).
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
  default `.false.`), as in UCLA ROMS after 0.16.0. `ana_grid`
  and `ana_initial` are read and stop the run when `.true.`
  (`vmix_scheme = 'analytical'` stops too).
- Namelist: `surf_frc_type` (`&surf_frc_settings`: `'bulk'`, the default,
  `'flux'` or `'none'`) chooses the surface forcing, as in UCLA ROMS after
  0.16.0; without the group it is `'none'`. Before, the forcing files'
  variables chose it. Every variable of
  the chosen type must be in the files (before, some were 0 when missing);
  a flux-forced case must set `'flux'`, one without surface forcing
  `'none'`.
- Namelist: `&boundary_settings` `ew_periodic` and `ns_periodic` (default
  `.false.`) set the periodic directions, as in UCLA ROMS.
  The size of the grid file no longer does: a grid file of LLm x MMm points
  (doubly periodic) needs both keys, and stops the run without them. The
  grid, initial and restart files may use UCLA ROMS's layout (LLm+2 x MMm+2;
  the interior is read) or the GPU's (no boundary points in a periodic
  direction).
- Periodic grids (ported from dev): history, average and restart files are
  written, and a restart from them is exact. Before, the first record
  stopped the run ("NetCDF: Start+count exceeds dimension bound"), and `u`
  and `v` were read one point off in a periodic direction. The forcing halo
  in a periodic direction, on the grid and 2x coarse, is the periodic copy
  of the interior, as UCLA ROMS's exchanges make it; before, the fluxes
  next to the seam were wrong. Non-periodic runs are unchanged, bit for bit.
- Namelist: `&boundary_settings` `obc_west`, `obc_east`, `obc_south` and
  `obc_north` (default `.true.`) set the open sides, as in UCLA ROMS. Before, the sides with `zeta` or barotropic velocity data in the
  boundary files were open; a domain whose files hold only some sides must
  now set the others to `.false.`. Boundary data missing on an open side stop
  the run (before, missing `u`, `v`, `temp`, `salt` and MARBL tracers were
  0), and so do the schemes the GPU does not have.
- Namelist: the sponge along the open boundaries is on unless `v_sponge = 0`
  and `v_sponge_trc` is 0 or negative, as in UCLA ROMS (where `v_sponge = 0`
  replaces the `SPONGE` cpp key; `use_boundary_sponge` is retired). A
  negative `v_sponge` stops the run (before, its momentum part was ignored).
- Namelist: a surface restoring switch (`restore_sss`, `restore_sst`,
  `restore_dic_alk` in `&surface_restoring_settings`) that is on stops the
  run if its rate (`dSSSdt`, `dSSTdt`, `dCdt`) is not set, as in UCLA ROMS;
  before, 7.777 cm/day was used.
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
  its `&bgc_settings` switch, period and records per file (the 0.17 names:
  `output_period_bgc_dia_his`, `nrpf_bgc_dia_his`, ...), and no longer in
  `_his`. A program that reads them from `_his` must read `_bgc` and
  `_bgc_dia`, and the namelist must set `wrt_bgc_his` and `wrt_bgc_dia_his`.
  A stream that is on needs its period and `nrpf_*` above 0 (before, 100 s and
  20 for `_bgc_avg`), and `output_period_bgc_dia_avg` must be a multiple of
  the MARBL timestep. A list that names no tracer, or no diagnostic, writes
  all, as in UCLA ROMS.
- Averages follow UCLA ROMS 0.16.0. `_avg` and `_bgc_avg` average `u`, `v`
  and the tracers at the end of each step (before, one step earlier, at the
  start), `_bgc_avg` no longer includes the start-up state, and both carry
  `avg_begin_time` and `avg_end_time`. The vertical velocity `w` in `_his`
  and `_avg` uses `u` and `v` of the record's time.
- Child boundary files (`do_extract_data`) hold `u`, `v` and the tracers at
  the record's time, as UCLA ROMS since its #435; before, one parent step
  earlier. Averaged CDR output (`_cdr`) with a MARBL timestep longer than
  `dt` adds MARBL's fields right after each MARBL step, and
  `output_period_cdr` must be a multiple of that timestep, as in UCLA ROMS.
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
  run at start-up, as in UCLA ROMS (CWorthy-ocean/ucla-roms#544), where it
  now stops with `spherical = .true.` (the default): the GPU's grids are
  spherical. Before, the GPU ran on such a file (with `f` from its
  `lat_rho` when it has one). As in UCLA ROMS, a grid file without the
  variable, or with one that cannot be read as a character (e.g. a
  netCDF-4 string), stops too; before, the GPU did not read it.
- Child boundary data (`do_extract`): a nesting-file point that would be
  interpolated only from parent land stops the run at start-up, as in
  UCLA ROMS (CWorthy-ocean/ucla-roms#534), with a message naming the
  object, the stencil, the number of such points and the first of them
  (its index and parent position in the nesting file). Before, the
  normalization of the land-masked weights divided 0 by 0 and the child's
  boundary data were NaN. Only the stencils a point uses count: the rho
  points around it always, the rho points west (south) of a `u` (`v`)
  point only when the child's vertical grid differs from the parent's,
  and the u and v points around it for any velocity. Valid points are
  unchanged bit for bit.
- CDR_LITE averages (`wrt_cdr_lite_avg`) are weighted in double precision,
  as in UCLA ROMS (CWorthy-ocean/ucla-roms#565). The single-precision
  weight 1/n made an average differ from the mean of its steps by 1e-8 to
  a few 1e-7 relative; averaged CDR_LITE values change in about their
  seventh or eighth significant digit.
- Child boundary data (`do_extract`): a nesting-file prefix (child name)
  longer than 20 characters, C-Star's cap, stops the run at start-up with
  a message naming it, as in UCLA ROMS (CWorthy-ocean/ucla-roms#567),
  where, without PIO, a longer prefix was cut and could mix up children.
  roms_gpu ran such a file correctly (it keeps one child and does not use
  the cut name); the stop keeps the two models accepting the same files.
- The optional group `&tracer_advection_settings` of UCLA ROMS
  (CWorthy-ocean/ucla-roms#568) is read, with its 8 keys, defaults and
  start-up checks, so one namelist runs on both models. `passive_posdef_limit`
  or `passive_horizontal` `'mpdata'` with CDR_LITE tracers (`nt_cdr_oae`,
  `nt_cdr_dor`) stops at start-up, as on the CPU. The defaults, `'u3'` and
  `'default'` run as before. `active_vertical` / `passive_vertical` `'c4'`
  runs: thickness-aware C4 in the corrector as well as the predictor, with no
  upwind diffusion. `active_horizontal` / `passive_horizontal` `'hsimt'` runs: the
  HSIMT scheme advects horizontally and vertically from the concentration at
  time n (the implicit vertical solve still runs). `passive_posdef_limit`
  runs: the positivity-only flux limiter scales the advection and lateral
  diffusion fluxes of every passive tracer so that they cannot take a cell
  below zero (conservative; an already-negative cell keeps its value;
  sources and river faces are not limited; T and S are never limited), and
  `posdef_report` prints its daily report. The face fluxes are stored once
  per face, in three tracer-sized double arrays (24 bytes x tracers x
  levels x the tile's wet columns plus its halo columns: about 4 GB per
  GPU on MiniPac 2x2, allocated only without MPDATA; the start-up print
  gives the largest over the ranks), and the limiter's factor R needs one
  more tracer-sized double array; this memory is what makes the limiter
  cheap (see the step costs below), and like MPDATA's it is managed memory
  (more than the device holds pages and slows the run, it does not fail).
  Like the CPU's, the limiter exchanges its factor R by halo exchange once per
  advection and once more with lateral diffusion each step; the GPU sends all
  passive tracers in one exchange, so the number of exchanges does not grow
  with the tracers. The river faces are added after the limited update.
  Lateral diffusion forms its faces from both of their cells in two kernels
  (about 5 ms of the step on MiniPac). `passive_horizontal` `'mpdata'` runs
  MPDATA for the passive tracers (`mpdata_iters`, `mpdata_plain`; also with
  the limiter, which then uses the stored total face fluxes of MPDATA): the
  fluxes are stored once per face and shared by the update and the limiter,
  the river input is added to the
  intermediate concentration separately (rounding-level differences) and
  after the update to the result. It needs 7, 9, 11 or 13 tracer-sized
  double arrays per GPU (plain or not; `mpdata_iters` 1 or more), up to
  about 1.4 GB each on MiniPac (512x432x100, 32 MARBL tracers) on 2x2 GPUs
  (the wettest tile), so up to 9.6, 12.3, 15.1 or 17.8 GB, plus the
  limiter's array with `passive_posdef_limit`. They are managed memory: more than
  the device holds pages and slows the run, it does not fail. The largest
  figure over the ranks is printed at start-up. MPDATA adds width-2 halo
  exchanges inside the step (one per pass, four per extra pass); its step
  cost on more than one node is unverified at scale. Step cost on MiniPac
  (2x2 GPUs, 1 node, 32 MARBL tracers, median steady step; A B B A): the
  defaults 66.5 ms, as before the group was added (rivers included);
  `passive_horizontal` `'hsimt'` 111.5 ms, `'hsimt'` for both blocks (active
  and passive) 115.1 ms, `passive_posdef_limit` 125.3 ms, `'mpdata'`
  164.8 ms, with the limiter 178.2 ms, with `mpdata_iters` 2 258.4 ms. GPU
  memory used per GPU: 7.2 GB with the defaults, 12.1 GB with
  `passive_posdef_limit` (start-up print 3.9 GB for the stored face fluxes);
  18.4,
  19.5 and 23.2 GB with the three MPDATA settings (start-up print 11.6, 11.6
  and 16.8 GB).
  `'spline'` stops because the GPU has no parabolic splines.
- The optional key `lmd_vsmooth` of UCLA ROMS (CWorthy-ocean/ucla-roms#571)
  in `&vertical_mixing_settings` (default `.true.`) is read. `.false.`
  switches off the vertical 1-2-1 smoothing of the interior viscosity and
  diffusivities: the background `akv_bak` and `akt_bak` is added once and
  the levels are not mixed with their neighbours. The horizontal smoothing of
  the Richardson number is unchanged. The default is bit for bit the
  previous results.
- Results change: `omega` sizes the predictor's split of the vertical
  velocity into an explicit and an implicit part for the step the
  predictor takes, `(1 - AM3_crv) dt` = 5/6 `dt` (`lf_am3_weights`),
  instead of `0.6 dt`, as UCLA ROMS `main` does since ucla-roms#468
  (87c8583c; upstream CESR-lab/ucla-roms 9684929). Before, the explicit
  part's Courant number in the predictor could reach (5/6)/0.6 = 1.39
  instead of `cu_max` = 1. Where the vertical Courant number
  `dt |W| / dz` stays below about 0.7 the change is at rounding level;
  above it, over steep topography and in strong vertical flows, more of
  the predictor's vertical advection is implicit. At long time steps the
  old split could make the predictor unstable in strong-`w` columns: on
  MiniPac at `dt` = 900 s the GPU differed from UCLA ROMS `main` by
  0.13 degC in temperature after one step, and with the change it
  agrees with it to rounding.
- Bulk-forcing heights (`&surf_frc_settings bulk_tair_height`,
  `bulk_qair_height`), as in UCLA ROMS (CWorthy-ocean/ucla-roms#570): the
  height in m of the input air temperature and humidity in the COARE bulk
  formulae. The default is 2 for both (ERA5 and CONUS404 forcing from
  roms-tools); set 10 for forcing at 10 m, which reproduces the earlier
  results bit for bit. Each must be between 0.5 and 100, else the run stops.
  `uwnd` and `vwnd` are 10 m winds.
- MARBL tendency limit (`&marbl_biogeochemistry_settings
  marbl_tendency_limit`, CWorthy-ocean/ucla-roms#569): `'none'` (default)
  applies MARBL's interior tendencies as before, bit for bit. `'count'` also
  logs, once a model day and after the run's last MARBL call, the cells where
  they would make a tracer negative; `'cell'` scales each cell by its own
  factor and takes the export a scaled cell no longer makes out of the
  remineralization below it (each cell above the bottom takes out the share
  `remin*dz/(flux_in + max(0, prod)*dz/2)` of the arriving flux, with the
  pool's own production; for P_iron it is `remin*dz/flux_in` times POC's ratio
  of the two estimates), conserving the column's C, N, P, Si, Fe and
  alkalinity. With `code_check_mode` in `&time_stepping`, `'cell'` also logs
  the export taken out, the tracer-cells negative after the MARBL update, the
  bottom-cell remineralization kept unscaled, the POC no longer buried with the
  corrections passed down, and the POC taken out above the bottom cell. The
  other modes keep the column's tendencies (and 'cell' the particle fluxes,
  remineralization and production) in extra device
  arrays until the column is limited: 8 bytes per wet column, level and MARBL
  tracer, and for 'cell' 26 doubles more per wet column and level.
  On MiniPac at 2x2 (32 MARBL tracers, 77 % of the columns wet, the default
  wet-balanced tiles) that is about 1.1 GB per GPU, 2.1 GB with 'cell';
  `'none'` allocates nothing.
- A MARBL settings file in cgs units stops the run at start-up, as in UCLA ROMS
  (CWorthy-ocean/ucla-roms#572): after MARBL's init, any of `parm_POC_diss`,
  `parm_SiO2_diss`, `parm_CaCO3_diss`, `particulate_flux_ref_depth`,
  `caco3_bury_thres_depth`, `parm_scalelen_z(1)` and `parm_scalelen_z(4)` far
  above its mks value (limits 2000, 13000, 10000, 6000, 60000, 2000 and 20000 m)
  stops the run with a message naming each setting over its limit and saying to
  regenerate the file with `MARBL_generate_settings_file.py -u mks`. The GPU
  starts MARBL in mks and MARBL uses the file's values as given, so a cgs file,
  such as the one `MARBL_generate_settings_file.py` writes by default or
  C-Star's Forge template before it is converted, gave lengths 100 times too
  long (and Fe scavenging and desorption rates 100 times too small). Runs with
  `marbl_config_file = ""` are unchanged. The GPU does not compute MARBL's
  reference-depth flux diagnostics, so UCLA ROMS's rename of `*_FLUX_10000m` to
  `*_FLUX_100m` does not apply.

## Numerics

The GPU model implements one configuration of UCLA ROMS, the one in common
use with MARBL; other CPU options are not available. In ROMS terms:

- Spherical curvilinear grids (`&grid_settings spherical`, `curvgrid` at their default `.true.`)
- Momentum advection and Coriolis (`&numerics_settings uv_adv`, `uv_cor` at their default `.true.`)
- SM09 s-coordinate, Shchepetkin pressure-gradient scheme
- Split nonlinear equation of state (`&eos_settings eos = 'nonlinear'`, the default; `rho0` is set there)
- LF-AM3 predictor / corrector time stepping
- Split-explicit barotropic mode (FB AB3-AM4) with the `weight(1:2,1:nfast)` filter, or the implicit free surface (`&implicit_fs`)
- Thickness-aware C4 predictor / U3 corrector vertical advection
- UPSTREAM_TS horizontal tracer advection; `&numerics_settings upstream_ts_land_curv` (default `.false.`, as UCLA ROMS) drops the curvature term at faces next to land
- LMD94 interior mixing and KPP surface and bottom boundary layers (SMOOTH_RIG, INT_AT_RHO_POINTS, SMOOTH_HBL, Jwt=1): `&vertical_mixing_settings` `vmix_scheme = 'lmd'`, `lmd_kpp`, `lmd_bkpp`, `lmd_nonlocal`, `lmd_rimix` at their default `.true.`; `lmd_vsmooth` (default `.true.`) may be `.false.`
- Not available (the run stops): NHMG, isoneutral advection (`adv_isoneutral`), parabolic splines (`parabolic_splines`), the linear equation of state (`eos = 'linear'`), `lmd_kpp`, `lmd_bkpp`, `lmd_nonlocal` or `lmd_rimix` turned off, convective mixing (`lmd_convec`), `spherical`, `curvgrid`, `uv_adv` or `uv_cor` turned off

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
