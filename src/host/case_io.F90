module case_io
  ! Namelist + grid/init NetCDF. Host-side; one rank reads the whole tile.
  use kinds
  use decomp_mod
  use gpu_state
  use time_state
  use geom, only: setup_metrics, set_depth, dump_vic, set_HUV, omega
  use rho_eos_mod, only: rho_eos
  use nc_io
  use host_buf, only: host_read_2d, host_read_3d
  use par_read, only: pr_begin, pr_flush, pr_take, pr_end, pr_taking, pr_store_2d, pr_store_3d, pr_store_3d_pt
  use frc_io, only: read_forcing_namelist, init_forcing, set_forces, close_frc_cache, init_cflx_corr, &
                    frc_warm_start, frc_warm_flush, frc_warm_end
  use bry_io, only: init_bry, set_bry_all, read_open_boundary_namelist
  use tide_io, only: read_tide_namelist, init_tides, set_tides
  use river_io, only: read_river_namelist, init_rivers, set_rivers
  use cdr_io, only: read_cdr_namelist, init_cdr, set_cdr_pred
  use cdr_lite_io, only: read_cdr_lite_namelist, init_cdr_lite
  use cdr_lite_out, only: read_cdr_lite_output_namelist, set_cdr_lite_output_root, init_cdr_lite_output
  use random_out, only: read_random_namelist, set_random_output_root, init_random_output
  use zslice_out, only: read_zslice_namelist, set_zslice_output_root, init_zslice_output
  use cdr_gas_out, only: read_cdr_gas_output_namelist, set_cdr_gas_output_root, init_cdr_gas_output
  use cdr_out, only: read_cdr_output_namelist, set_cdr_output_root, init_cdr_output
  use upscale_out, only: read_upscale_namelist, set_upscale_root, init_upscale_output
  use imex_igw, only: imex_read_namelist
  use implicit_fs_gpu, only: fs_read_namelist
  use his_io, only: read_output_namelist, read_refdate_namelist, set_output_root, init_output
  use avg_out, only: read_avg_namelist, set_avg_root, init_avg_output
  use bgc_out, only: read_bgc_namelist, set_bgc_root, init_bgc_output
  use extract_out, only: read_extract_namelist, init_extract
  use comm_mod, only: comm_rank, comm_size, comm_min_real
  use arch_mod, only: sync_arch
  use tile_balance, only: balance_cuts, uniform_cuts
  use halo_mod, only: halo_fill_2d, halo_fill_2d_s, halo_fill_3d_s, halo_fill_3d_t, halo_fill_3d_tp
  use formulas, only: rho0_eos => rho0
  use pflx_mod, only: calc_pflx, pflx_timescale, init_pflx, pflx_fill_slow_halos, u_slow, v_slow, p_slow
  use pflx_mod, only: apply_sponge_tune, sponge_timescale, nrpf_sponge, output_period_sponge, wrt_sponge, sponge_avg, &
                      init_sponge_tune
  use sponge_io, only: load_rst_ub, init_spn_arrays, set_sponge_global_atts
  use sponge_out, only: set_spn_root, init_spn_output
  use passive_mod, only: ntp, tp, read_passive_namelist, alloc_passive, init_passive, passive_name, &
       passive_hold, set_cdr_lite, passive_finish_list, ncdr, tnu2_tp, n_marbl, cdr0, passive_mirror
  use marbl_gpu, only: marbl_gpu_init_diagnostics
  use bgc_subcycle_mod, only: bgcsub_init, bgc_physics_subcycle
  use marbl_gpu, only: marbl_on, read_marbl_namelist, marbl_gpu_setup_tracers, marbl_gpu_init_forcing, &
                       marbl_gpu_load_state
  use fs_data, only: fs_alloc_rates, udu, udv, gru, grv, qd, xx, mg_se0, mg_scu, mg_scv, fs_nsc, fs_pot_phase
  use implicit_fs_gpu, only: fs_rst_loaded, fs_on, fs_rst_scal_in, fs_mg_loaded
  use imex_igw, only: imex_rst_has, imex_rst_accept, imex_rst_loaded, imex_nsc, imex_stage_on, imex_obm_rst_may, &
                      im_obcm => obcm3, &
                      im_pgu => pgu, im_pgv => pgv, ipg_nm1, im_dpw => dpw, im_hs1 => hs1, im_hs2 => hs2, &
                      im_hsol => hsol, im_mq => pf_mq, im_bref => bref_sav, im_n2raw => ad_n2raw, &
                      im_hzop => hz_op, im_dza => dza, im_n2o => ad_n2o
  implicit none
  private
  logical :: passive_loaded = .false.
  ! file start indices of this tile's local point 0 (rho) / 1 (u,v): the same
  ! pair for every stagger; 1 for a single tile
  integer :: tile_fi0 = 1, tile_fj0 = 1
  ! file start of this tile's first u (v) point: tile_fi0 (tile_fj0), except
  ! in a periodic direction of a file in the UCLA ROMS layout, whose rho points
  ! start one later than its u (v) points (set_file_layout)
  integer :: tile_fu0, tile_fv0
  integer :: ld_phase = 0        ! 1 = queue reads, 2 = take them (par_read)

  character(len=512), public :: case_nml = ''
  character(len=512), public :: case_grdname = ''
  character(len=512), public :: case_inifile = ''
  character(len=256), public :: case_title = 'roms_gpu'
  character(len=512), public :: case_output_root = './output'
  integer(ip), public :: case_llm = 0
  integer(ip), public :: case_mmm = 0
  integer(ip), public :: case_nz = 0
  integer(ip), public :: case_npx = 1
  integer(ip), public :: case_npy = 1
  ! Tile balance: 'wet' (default) places the tile cuts from the land mask
  ! so every tile carries about the same cost (wet columns plus the land
  ! weight per land cell), 'uniform' uses equal widths, 'explicit' takes
  ! case_tile_xcut / case_tile_ycut from the namelist. The land weight is
  ! &tile_settings tile_land_weight when set (>= 0), otherwise the rule in
  ! tile_land_weight_rule (tile_cuts).
  character(len=16), public :: case_tile_balance = 'wet'
  real(rp), public :: case_tile_land_weight = -1.0_rp   ! < 0: not set in the namelist (read_tile_settings)
  ! Largest tile area allowed, as a multiple of the mean (memory scales with
  ! cells, not wet cells): the land weight is raised until the cuts comply.
  real(rp), public :: case_tile_max_cells = 0.0_rp   ! area cap (x mean), 0 = off
  ! Memory cap of the 'wet' balance (2026-10-08): estimated tile memory
  ! cells * mem_cell + wet * mem_wet must stay below max_mem (GB). 0 = auto:
  ! 92% of the smallest device memory; 0.532*nz kB per cell (the fields of
  ! the full tile, measured on Pac); 3*ntp*nz*bytes per wet column (the
  ! passive tracers, stored over wet columns only).
  real(rp), public :: case_tile_max_mem_gb = 0.0_rp
  real(rp), public :: case_tile_mem_cell_kb = 0.0_rp, case_tile_mem_wet_kb = 0.0_rp
  integer(ip), public :: case_ntp_est = 0
  integer(ip), public :: case_tile_xcut(64) = 0, case_tile_ycut(64) = 0
  integer(ip), public :: case_record = 1
  integer(ip), public :: case_nrrec = -1
  character(len=8) :: case_sponge_profile = 'linear'   ! &v_sponge_settings sponge_profile
  logical,     public :: case_exact_restart = .false.
  logical :: ncid_has_uslow = .false., ncid_has_vslow = .false.   ! calc_pflx restart fields present
  logical :: case_have_prev = .false.
  logical,     public :: case_periodic_x = .false.
  logical,     public :: case_periodic_y = .false.
  ! Local index of the first u (v) point of a file window, relative to the
  ! window's first rho point i0 (j0): the file's u point 1 is the tile's
  ! u point i0 + 1 next to a boundary rho column (i0 = 0), and i0 itself in
  ! a periodic direction, which has no boundary column (set_grid_layout).
  integer :: case_du = 1, case_dv = 1
  real(rp),    public :: case_v_sponge = 0.0_rp
  real(rp),    public :: case_v_sponge_trc = 0.0_rp   ! resolved: v_sponge when negative
  ! UCLA ROMS reads akt_bak and tnu2 with one value per tracer (NT long), in
  ! its tracer order (T, S, nt_passive generic, CDR_LITE, MARBL; tracers.F90),
  ! and C-Star writes them so. A fixed, generous length accepts any such list
  ! however the tracers are counted. Entries not given are 0, as on the CPU.
  integer, parameter :: nml_ntrc_max = 512
  real(rp) :: case_tnu2(nml_ntrc_max) = 0.0_rp   ! &tracer_diff2 tnu2 (background)
  integer(ip) :: case_nt_passive = 0             ! param_settings nt_passive (the CPU's count)

  public :: read_namelist
  public :: load_case
  public :: report_loaded_case
  public :: write_toy_case
  public :: sanitize_land

contains

  subroutine read_namelist(path)
    character(len=*), intent(in) :: path
    integer :: unit, ios
    character(len=512) :: msg, nml_dir

    integer(ip) :: llm, mmm, nz, n, np_xi, np_eta, nt_passive, nt_bgc, nt_cdr_oae, nt_cdr_dor
    integer(ip) :: ndtfast_in, ntimes_in, ninfo, nrrec
    real(rp) :: dt_in, theta_s_in, theta_b_in, hc_in
    real(rp) :: zob_in, rdrg_in, rdrg2_in, visc2_in, akv_bak_in, rho0_in
    real(rp) :: akt_bak_in(2)
    character(len=512) :: grdname, inifile, ininame, title, output_root_name

    logical :: salinity, mpi_masking
    ! &pio_settings (UCLA ROMS): parallel_io says the files are joined, the
    ! only layout the GPU reads and writes; as in UCLA ROMS its default is the
    ! build's (.true. here, as in a make PIO=yes build), so it can be left
    ! out; pio_stride and pio_direct_read tune UCLA ROMS's PIO and are read
    ! and ignored
    logical :: parallel_io
    integer :: pio_stride
    character(len=16) :: pio_direct_read
    namelist /pio_settings/ parallel_io, pio_stride, pio_direct_read
    namelist /param_settings/ np_xi, np_eta, llm, mmm, nz, n, &
                              nt_passive, nt_bgc, nt_cdr_oae, nt_cdr_dor, salinity, mpi_masking
    logical :: ana_grid, ana_initial, spherical, curvgrid
    namelist /grid_settings/ grdname, ana_grid, spherical, curvgrid
    namelist /initial_conditions/ inifile, ininame, nrrec, ana_initial
    namelist /simulation_name_settings/ output_root_name, title
    namelist /ubind_settings/ ubind
    logical  :: use_boundary_sponge
    real(rp) :: v_sponge, v_sponge_trc
    character(len=8) :: sponge_profile
    namelist /v_sponge_settings/ use_boundary_sponge, v_sponge, v_sponge_trc, sponge_profile
    namelist /calc_pflx_settings/ calc_pflx, pflx_timescale
    namelist /sponge_tune_settings/ sponge_timescale, nrpf_sponge, output_period_sponge, apply_sponge_tune, wrt_sponge, &
                                    sponge_avg

    llm = 32; mmm = 32; nz = 0; n = 0
    np_xi = 1; np_eta = 1
    nt_passive = 0; nt_bgc = 0; nt_cdr_oae = 0; nt_cdr_dor = 0; nrrec = -1
    salinity = .true.; mpi_masking = .false.
    ininame = ''
    dt_in = 100.0_rp; ndtfast_in = 60; ntimes_in = 1; ninfo = 1
    theta_s_in = 6.0_rp; theta_b_in = 6.0_rp; hc_in = 250.0_rp
    zob_in = 0.01_rp; rdrg_in = 0.0_rp; rdrg2_in = 0.0_rp; visc2_in = 0.0_rp
    akv_bak_in = 0.0_rp; akt_bak_in = 0.0_rp; rho0_in = 1025.0_rp
    grdname = ''; inifile = ''
    ana_grid = .false.; ana_initial = .false.
    spherical = .true.; curvgrid = .true.   ! UCLA ROMS's defaults (its former cpp keys SPHERICAL, CURVGRID)
    title = 'roms_gpu'; output_root_name = './output'

    case_nml = trim(path)
    nml_dir = dirname(path)

    open(newunit=unit, file=trim(path), status='old', action='read', iostat=ios, iomsg=msg)
    if (ios /= 0) then
      write(*,*) 'cannot open namelist ', trim(path), ': ', trim(iomsg_text(msg))
      error stop 'read_namelist'
    endif

    rewind(unit); read(unit, nml=param_settings, iostat=ios, iomsg=msg)
    if (ios /= 0) then
      write(*,*) 'PARAM_SETTINGS: ', trim(iomsg_text(msg))
      error stop 'read_namelist'
    endif
    if (.not. salinity) then   ! UCLA ROMS: temperature-only runs
      write(*,'(a)') 'ERROR: PARAM_SETTINGS salinity = .false.: temperature-only runs are UCLA ROMS only;'// &
                     ' the GPU always carries salinity'
      error stop 'read_namelist: salinity'
    endif
    ! mpi_masking (UCLA ROMS: drop all-land tiles and choose its tiling) is
    ! read and ignored: it only sets how UCLA ROMS splits the domain
    parallel_io = .true.; pio_stride = 1; pio_direct_read = 'on'
    rewind(unit); read(unit, nml=pio_settings, iostat=ios, iomsg=msg)
    call nml_stop(ios, msg, 'PIO_SETTINGS')
    if (.not. parallel_io) then   ! UCLA ROMS: per-rank files (a build without make PIO=yes)
      write(*,'(a)') 'ERROR: PIO_SETTINGS parallel_io = .false.: per-rank (partitioned) files are UCLA ROMS only;'// &
                     ' the GPU reads and writes joined files: set parallel_io = .true. (or leave it out)'
      error stop 'read_namelist: parallel_io'
    endif
    call read_periodic_settings(unit)
    call read_numerics_settings(unit)
    call set_cdr_lite(nt_cdr_oae, nt_cdr_dor)
    case_nt_passive = max(nt_passive, 0_ip)

    rewind(unit); read(unit, nml=grid_settings, iostat=ios, iomsg=msg)
    if (ios /= 0) then
      write(*,*) 'GRID_SETTINGS: ', trim(iomsg_text(msg))
      error stop 'read_namelist'
    endif
    if (ana_grid) then   ! UCLA ROMS: the case's ana_grid.h
      write(*,'(a)') 'ERROR: GRID_SETTINGS ana_grid = .true.: analytical grids (ana_grid.h) are UCLA ROMS only;'// &
                     ' the GPU reads the grid from grdname'
      error stop 'read_namelist: ana_grid'
    endif
    if (.not. (spherical .and. curvgrid)) then   ! the GPU's grid is spherical and curvilinear
      write(*,'(a,2l2)') 'ERROR: GRID_SETTINGS spherical, curvgrid =', spherical, curvgrid
      write(*,'(a)') '  the GPU has spherical, curvilinear grids (both .true., the default); .false. is UCLA ROMS only'
      error stop 'read_namelist: spherical, curvgrid'
    endif

    rewind(unit); read(unit, nml=initial_conditions, iostat=ios, iomsg=msg)
    if (ios /= 0) then
      write(*,*) 'INITIAL_CONDITIONS: ', trim(iomsg_text(msg))
      error stop 'read_namelist'
    endif
    if (ana_initial) then   ! UCLA ROMS: the case's ana_init.h
      write(*,'(a)') 'ERROR: INITIAL_CONDITIONS ana_initial = .true.: analytical initial states (ana_init.h) are'// &
                     ' UCLA ROMS only; the GPU reads the initial state from inifile'
      error stop 'read_namelist: ana_initial'
    endif

    call read_s_coord(unit, theta_s_in, theta_b_in, hc_in)
    call read_time_stepping(unit, dt_in, ndtfast_in, ntimes_in, ninfo)
    ninfo_steps = max(ninfo, 1)
    call read_optional_scalars(unit, zob_in, rdrg_in, rdrg2_in, visc2_in, &
                               akv_bak_in, akt_bak_in, rho0_in)
    rewind(unit); read(unit, nml=ubind_settings, iostat=ios, iomsg=msg)
    call nml_stop(ios, msg, 'UBIND_SETTINGS')
    call read_open_boundary_namelist(unit)
    use_boundary_sponge = .true.
    v_sponge = 0.0_rp
    v_sponge_trc = -1.0_rp     ! the CPU's default: negative (or absent) = v_sponge
    sponge_profile = 'linear'
    rewind(unit); read(unit, nml=v_sponge_settings, iostat=ios, iomsg=msg)
    call nml_stop(ios, msg, 'V_SPONGE_SETTINGS')
    if (ios /= 0) v_sponge = 0.0_rp
    if (v_sponge_trc < 0.0_rp) v_sponge_trc = v_sponge   ! as the CPU (scalars.F90)
    if (v_sponge < 0.0_rp) error stop 'v_sponge_settings: v_sponge must not be negative'
    if (sponge_profile /= 'linear' .and. sponge_profile /= 'cosine') then
      write(*,'(3a)') "ERROR: V_SPONGE_SETTINGS sponge_profile = '", trim(sponge_profile), &
                      "' is not a choice: use 'linear' or 'cosine'"
      error stop 'read_namelist: sponge_profile'
    endif
    case_sponge_profile = sponge_profile
    call set_sponge_global_atts(use_boundary_sponge, v_sponge, v_sponge_trc)
    if (.not. use_boundary_sponge) then   ! apply_sponge then adds nothing
      v_sponge = 0.0_rp; v_sponge_trc = 0.0_rp
    endif
    case_v_sponge = v_sponge
    case_v_sponge_trc = v_sponge_trc
    ! pressure fluxes for nesting (optional group; absent: off)
    calc_pflx = .false.; pflx_timescale = 0.0_rp
    rewind(unit); read(unit, nml=calc_pflx_settings, iostat=ios, iomsg=msg)
    call nml_stop(ios, msg, 'CALC_PFLX_SETTINGS')
    if (ios /= 0) calc_pflx = .false.
    ! child side: sponge tuning (optional group; absent: off)
    apply_sponge_tune = .false.; wrt_sponge = .false.; sponge_avg = .true.   ! the CPU's defaults
    rewind(unit); read(unit, nml=sponge_tune_settings, iostat=ios, iomsg=msg)
    call nml_stop(ios, msg, 'SPONGE_TUNE_SETTINGS')
    if (ios /= 0) apply_sponge_tune = .false.
    call read_forcing_namelist(unit, nml_dir)
    call read_tide_namelist(unit)
    call read_refdate_namelist(unit)
    call read_output_namelist(unit)
    call read_avg_namelist(unit)
    call read_bgc_namelist(unit)
    call read_extract_namelist(unit)
    call read_passive_namelist(unit, nt_passive)
    call read_marbl_namelist(unit, nml_dir, nt_bgc)
    call read_river_namelist(unit)
    call read_cdr_namelist(unit)
    call read_cdr_lite_namelist(unit)
    call read_cdr_lite_output_namelist(unit)
    call read_random_namelist(unit)
    call read_zslice_namelist(unit)
    call read_cdr_gas_output_namelist(unit)
    call read_cdr_output_namelist(unit)
    call read_upscale_namelist(unit)
    call imex_read_namelist(unit)         ! &imex_igw_settings (required): IMEX_IGW on when imex_igw = .true.
    call fs_read_namelist(unit)           ! &implicit_fs: implicit free surface when fs_mode = 'implicit'
    case_ntp_est = nt_bgc + ntp + ncdr        ! MARBL + generic + CDR_LITE (ntp = nt_passive here)

    rewind(unit); read(unit, nml=simulation_name_settings, iostat=ios, iomsg=msg)
    call nml_stop(ios, msg, 'SIMULATION_NAME_SETTINGS')
    call read_tile_settings(unit)   ! optional group; before the unit is closed
    close(unit)

    if (nz <= 0) nz = n
    if (nz <= 0) nz = 16
    if (len_trim(inifile) == 0) inifile = ininame
    case_llm = llm
    case_mmm = mmm
    case_nz = nz
    case_npx = np_xi
    case_npy = np_eta
    case_grdname = resolve_path(nml_dir, grdname)
    case_inifile = resolve_path(nml_dir, inifile)
    case_nrrec = nrrec
    call set_rho0(rho0_in)
    case_title = trim(title)
    case_output_root = resolve_path(nml_dir, output_root_name)
    call set_cdr_lite_output_root(case_output_root)
    call set_random_output_root(case_output_root)
    call set_zslice_output_root(case_output_root)
    call set_cdr_gas_output_root(case_output_root)
    call set_cdr_output_root(case_output_root)
    call set_upscale_root(case_output_root)
    theta_s = theta_s_in
    theta_b = theta_b_in
    hc = hc_in
    zob = zob_in
    rdrg = rdrg_in
    rdrg2 = rdrg2_in
    visc2 = visc2_in
    akv_bak = akv_bak_in
    akt_bak = akt_bak_in

    call apply_decomp(case_periodic_x, case_periodic_y)
    call init_time_state(nz, ndtfast_in, dt_in, ntimes_in, 2_ip)
  end subroutine read_namelist

  subroutine read_periodic_settings(unit)
    ! Optional group &periodic_settings (ew_periodic, ns_periodic, default
    ! .false.), as the CPU (open_boundary_mod.F90). Each file's layout is
    ! checked against it (set_file_layout).
    integer, intent(in) :: unit
    integer :: ios
    character(len=512) :: msg
    logical :: ew_periodic, ns_periodic
    namelist /periodic_settings/ ew_periodic, ns_periodic
    ew_periodic = .false.; ns_periodic = .false.
    rewind(unit)
    read(unit, nml=periodic_settings, iostat=ios, iomsg=msg)
    call nml_stop(ios, msg, 'PERIODIC_SETTINGS')
    case_periodic_x = ew_periodic
    case_periodic_y = ns_periodic
  end subroutine read_periodic_settings

  subroutine read_numerics_settings(unit)
    ! Optional group &numerics_settings, as the CPU (UCLA ROMS steps 10a and
    ! 10b; logical defaults .false., eos 'nonlinear'). upstream_ts_land_curv
    ! drops the third-order curvature of the horizontal UP3 tracer flux at
    ! faces whose stencil touches land. adv_isoneutral, parabolic_splines and
    ! eos = 'linear' are UCLA ROMS only and stop the run; the GPU has the
    ! split nonlinear equation of state (UCLA ROMS's eos = 'nonlinear').
    ! uv_adv and uv_cor (step 10d; default .true.): the GPU always has
    ! momentum advection and Coriolis, and .false. stops the run.
    integer, intent(in) :: unit
    integer :: ios
    character(len=512) :: msg
    logical :: adv_isoneutral, upstream_ts_land_curv, parabolic_splines, uv_adv, uv_cor
    character(len=16) :: eos
    namelist /numerics_settings/ adv_isoneutral, upstream_ts_land_curv, parabolic_splines, eos, uv_adv, uv_cor
    adv_isoneutral = .false.; upstream_ts_land_curv = .false.; parabolic_splines = .false.
    eos = 'nonlinear'
    uv_adv = .true.; uv_cor = .true.
    rewind(unit)
    read(unit, nml=numerics_settings, iostat=ios, iomsg=msg)
    call nml_stop(ios, msg, 'NUMERICS_SETTINGS')
    if (adv_isoneutral) then
      write(*,'(a)') 'ERROR: NUMERICS_SETTINGS adv_isoneutral = .true.: isoneutral advection and diffusion'// &
                     ' are UCLA ROMS only'
      error stop 'read_namelist: adv_isoneutral'
    endif
    if (parabolic_splines) then
      write(*,'(a)') 'ERROR: NUMERICS_SETTINGS parabolic_splines = .true.: spline vertical tracer advection'// &
                     ' is UCLA ROMS only; the GPU has thickness-aware C4 / U3'
      error stop 'read_namelist: parabolic_splines'
    endif
    select case (trim(eos))
    case ('nonlinear')
    case ('linear')
      write(*,'(a)') "ERROR: NUMERICS_SETTINGS eos = 'linear': the linear equation of state is UCLA ROMS only;"// &
                     " the GPU has the nonlinear one (eos = 'nonlinear', the default)"
      error stop 'read_namelist: eos'
    case default
      write(*,'(a)') "ERROR: NUMERICS_SETTINGS eos = '"//trim(eos)//"': not a known equation of state"// &
                     " ('nonlinear' or 'linear'; the GPU runs 'nonlinear')"
      error stop 'read_namelist: eos'
    end select
    if (.not. (uv_adv .and. uv_cor)) then
      write(*,'(a,2l2)') 'ERROR: NUMERICS_SETTINGS uv_adv, uv_cor =', uv_adv, uv_cor
      write(*,'(a)') '  the GPU always has momentum advection and Coriolis (both .true., the default);'// &
                     ' .false. is UCLA ROMS only'
      error stop 'read_namelist: uv_adv, uv_cor'
    endif
    land_curv_on = upstream_ts_land_curv
  end subroutine read_numerics_settings

  subroutine read_tile_settings(unit)
    ! Optional &tile_settings group (absent = 'wet' balance, land weight from
    ! tile_land_weight_rule). tile_land_weight < 0 or absent: the rule.
    integer, intent(in) :: unit
    integer :: ios
    character(len=512) :: msg
    character(len=16) :: tile_balance
    real(rp) :: tile_land_weight, tile_max_cells_ratio, tile_max_mem_gb, tile_mem_cell_kb, tile_mem_wet_kb
    integer(ip) :: tile_xcut(64), tile_ycut(64)
    namelist /tile_settings/ tile_balance, tile_land_weight, tile_xcut, tile_ycut, tile_max_cells_ratio, &
         tile_max_mem_gb, tile_mem_cell_kb, tile_mem_wet_kb
    case_tile_land_weight = -1.0_rp
    tile_balance = case_tile_balance; tile_land_weight = case_tile_land_weight
    tile_max_cells_ratio = case_tile_max_cells
    tile_max_mem_gb = case_tile_max_mem_gb
    tile_mem_cell_kb = case_tile_mem_cell_kb; tile_mem_wet_kb = case_tile_mem_wet_kb
    tile_xcut = 0; tile_ycut = 0
    rewind(unit)
    read(unit, nml=tile_settings, iostat=ios, iomsg=msg)
    call nml_stop(ios, msg, 'TILE_SETTINGS')
    if (ios == 0) then
      case_tile_balance = tile_balance
      case_tile_land_weight = tile_land_weight
      case_tile_max_cells = tile_max_cells_ratio
      if (case_tile_max_cells > 0.0_rp) case_tile_max_cells = max(case_tile_max_cells, 1.0_rp)
      case_tile_max_mem_gb = tile_max_mem_gb
      case_tile_mem_cell_kb = tile_mem_cell_kb; case_tile_mem_wet_kb = tile_mem_wet_kb
      case_tile_xcut = tile_xcut; case_tile_ycut = tile_ycut
    endif
  end subroutine read_tile_settings

  subroutine set_tnu2()
    ! Background diffusivity, CPU init_arrays_mixing: diff2 =
    ! tnu2(itrc) for every tracer; apply_sponge then adds the sponge ramp
    ! (CPU set_nudgcof). T and S: diff2(:, :, itrc). Passives: tnu2_tp(itp),
    ! the entry of the CPU tracer each one is (passive.F90 tp layout). The
    ! generic passives beyond param_settings' nt_passive (the GPU-only
    ! &passive_tracers n_passive) are not CPU tracers and take salinity's
    ! tnu2, as does tracer 1 of passive_init = 'mirror_salt', which mirrors
    ! salinity.
    integer(ip) :: itrc, itp, k, m
    do itrc = 1, int(size(diff2, 3), ip)
      diff2(:, :, itrc) = case_tnu2(itrc)
    enddo
    do itp = 1, ntp
      if (itp > cdr0) then                     ! CDR_LITE
        k = 2 + case_nt_passive + (itp - cdr0)
      elseif (itp > n_marbl) then              ! generic
        m = itp - n_marbl
        if (m <= case_nt_passive .and. .not. (passive_mirror .and. m == 1)) then
          k = 2 + m
        else
          k = isalt
        endif
      else                                     ! MARBL
        k = 2 + case_nt_passive + ncdr + itp
      endif
      if (k <= nml_ntrc_max) tnu2_tp(itp) = case_tnu2(k)
    enddo
    if (comm_rank() == 0 .and. (any(case_tnu2 /= 0.0_rp))) then
      write(*,'(a,2es12.4)') 'tnu2 (T, S) =', case_tnu2(1:2)
      do itp = 1, ntp
        write(*,'(a,i0,a,a,a,es12.4)') 'tnu2 passive ', itp, ' (', trim(passive_name(itp)), ') =', tnu2_tp(itp)
      enddo
    endif
  end subroutine set_tnu2

  subroutine apply_sponge()
    ! CPU set_nudgcof (use_boundary_sponge): a linear ramp, or with
    ! sponge_profile = 'cosine' a cosine one, over isp = sponge_size+1
    ! points from every open edge (the CPU's
    ! OBC_WEST/EAST/SOUTH/NORTH; here obc_*, set by init_bry).
    ! A closed edge gets no sponge.
    integer(ip), parameter :: sponge_size = 15_ip
    integer(ip) :: i, j, ig, jg, isp, ibnd, itrc, i_lo, i_hi, j_lo, j_hi
    real(rp), allocatable :: wrk(:,:)
    real(rp), parameter :: pi_sp = 3.14159265358979323_rp   ! the CPU's pi (scalars.F90)
    logical :: cosine

    ! The CPU adds both terms whatever the values (0 adds nothing): with
    ! v_sponge = 0 and v_sponge_trc > 0 the tracers alone get a sponge.
    if (case_v_sponge <= 0.0_rp .and. case_v_sponge_trc <= 0.0_rp) return
    isp = sponge_size + 1_ip
    cosine = case_sponge_profile == 'cosine'
    i_lo = lbound(visc2_r, 1); i_hi = ubound(visc2_r, 1)
    j_lo = lbound(visc2_r, 2); j_hi = ubound(visc2_r, 2)
    allocate(wrk(i_lo:i_hi, j_lo:j_hi))
    do j = j_lo, j_hi
      jg = decomp%j0 + j - 1_ip
      do i = i_lo, i_hi
        ig = decomp%i0 + i - 1_ip
        ibnd = isp
        if (obc_west)  ibnd = min(ibnd, ig)
        if (obc_east)  ibnd = min(ibnd, decomp%gnx + 1_ip - ig)
        if (obc_south) ibnd = min(ibnd, jg)
        if (obc_north) ibnd = min(ibnd, decomp%gny + 1_ip - jg)
        if (cosine) then
          wrk(i, j) = 0.5_rp + 0.5_rp * cos(pi_sp * real(ibnd, rp) / real(isp, rp))
        else
          wrk(i, j) = real(isp - ibnd, rp) / real(isp, rp)
        endif
      enddo
    enddo

    if (case_v_sponge > 0.0_rp) then        ! momentum
      visc2_r = visc2_r + case_v_sponge * wrk
      do j = j_lo + 1, j_hi
        do i = i_lo + 1, i_hi
          visc2_p(i, j) = visc2_p(i, j) + 0.25_rp * case_v_sponge * &
               (wrk(i, j) + wrk(i - 1, j) + wrk(i, j - 1) + wrk(i - 1, j - 1))
        enddo
      enddo
    endif
    ! tracers: v_sponge_trc
    do itrc = 1, size(diff2, 3)
      diff2(:, :, itrc) = diff2(:, :, itrc) + case_v_sponge_trc * wrk
    enddo
    diff2_sp = case_v_sponge_trc * wrk    ! the passives add it to their tnu2
    deallocate(wrk)
    if (comm_rank() == 0) write(*,'(a,i3,a,es12.4,a,es12.4)') 'Sponge layer = ', sponge_size, &
         ' interior grid points, v_sponge =', case_v_sponge, ', v_sponge_trc =', case_v_sponge_trc
  end subroutine apply_sponge

  subroutine apply_decomp(periodic_x, periodic_y)
    logical, intent(in) :: periodic_x, periodic_y
    integer(ip) :: npx, npy, nproc
    integer(ip) :: xcut(0:64), ycut(0:64)
    nproc = comm_size()
    npx = case_npx
    npy = case_npy
    if (nproc == 1) then
      if (npx * npy > 1 .and. comm_rank() == 0) then
        write(*,'(a,2i4,a)') 'note: namelist np_xi,np_eta =', npx, npy, &
             ' but 1 MPI rank; using 1 x 1'
      endif
      npx = 1_ip
      npy = 1_ip
    elseif (nproc /= npx * npy) then
      write(*,*) 'MPI size', nproc, '/= np_xi*np_eta', npx * npy
      error stop 'apply_decomp'
    endif
    if (npx * npy == 1) then
      call init_decomp(case_llm, case_mmm, case_nz, 2_ip, npx, npy, comm_rank(), &
                       periodic_x, periodic_y)
    else
      call tile_cuts(npx, npy, xcut, ycut)
      call init_decomp(case_llm, case_mmm, case_nz, 2_ip, npx, npy, comm_rank(), &
                       periodic_x, periodic_y, xcut(0:npx), ycut(0:npy))
    endif
    tile_fi0 = int(decomp%i0); tile_fj0 = int(decomp%j0)
    tile_fu0 = tile_fi0; tile_fv0 = tile_fj0
  end subroutine apply_decomp

  subroutine tile_cuts(npx, npy, xcut, ycut)
    ! Tile cut positions (global interior indices) for npx x npy tiles from
    ! the land mask of the grid file, equal widths, or the namelist.
    integer(ip), intent(in)  :: npx, npy
    integer(ip), intent(out) :: xcut(0:64), ycut(0:64)
    integer(ip), parameter :: minw = 2_ip * 2_ip + 2_ip   ! 2*halo + 2
    integer(ip) :: gnx, gny, i, j, k, l, ncells, nwet
    integer :: ncid
    real(rp), allocatable :: mask(:,:), cost(:,:)
    real(rp) :: wland, w0, tcost, cmax, cmean
    character(len=64) :: wsrc
    real(rp) :: ratio, memlim, mcell, mwet, memmax, mem
    integer :: cellmax, mx, my
    character(len=16) :: mode
    gnx = case_llm; gny = case_mmm
    mode = case_tile_balance
    xcut = 0; ycut = 0
    allocate(mask(gnx + 2, gny + 2), cost(gnx, gny))
    mask = 1.0_rp
    call nc_open_read(case_grdname, ncid)
    if (nc_has_var(ncid, 'mask_rho')) then
      ! a periodic direction in the roms_gpu layout (LLm or MMm points) has no
      ! boundary points: the file is the interior of mask
      mx = merge(1, 0, nc_dim_len(ncid, 'xi_rho') == gnx)
      my = merge(1, 0, nc_dim_len(ncid, 'eta_rho') == gny)
      call nc_read_2d(ncid, 'mask_rho', mask(1 + mx:gnx + 2 - mx, 1 + my:gny + 2 - my), &
                      int(gnx) + 2 - 2 * mx, int(gny) + 2 - 2 * my)
    elseif (mode == 'wet') then
      mode = 'uniform'
    endif
    call nc_close(ncid)
    call tile_land_weight_rule(wland, wsrc)
    w0 = wland
    select case (trim(mode))
    case ('explicit')
      xcut(0) = 0; xcut(npx) = gnx; ycut(0) = 0; ycut(npy) = gny
      xcut(1:npx - 1) = case_tile_xcut(1:npx - 1)
      ycut(1:npy - 1) = case_tile_ycut(1:npy - 1)
      do k = 1, npx
        if (xcut(k) - xcut(k - 1) < minw) error stop 'tile_settings: tile_xcut gives a tile narrower than 2*halo+2'
      enddo
      do k = 1, npy
        if (ycut(k) - ycut(k - 1) < minw) error stop 'tile_settings: tile_ycut gives a tile lower than 2*halo+2'
      enddo
    case ('uniform')
      call uniform_cuts(gnx, npx, xcut(0:npx))
      call uniform_cuts(gny, npy, ycut(0:npy))
    case default   ! 'wet'
      ! Balance the wet-weighted cost, but keep every tile's estimated GPU
      ! memory below the limit (and, when case_tile_max_cells is set, its
      ! area within that multiple of the mean): raise the land weight
      ! until both hold.
      call tile_mem_model(memlim, mcell, mwet)
      if (comm_rank() == 0) write(*,'(a,f6.3,a,a)') 'tiles: land weight ', w0, ' from ', trim(wsrc)
      do
        do j = 1, gny
          do i = 1, gnx
            if (mask(i + 1, j + 1) > 0.5_rp) then
              cost(i, j) = 1.0_rp
            else
              cost(i, j) = wland
            endif
          enddo
        enddo
        call balance_cuts(cost, gnx, gny, npx, npy, minw, xcut(0:npx), ycut(0:npy))
        cellmax = 0
        memmax = 0.0_rp
        do l = 1, npy
          do k = 1, npx
            ncells = (xcut(k) - xcut(k - 1)) * (ycut(l) - ycut(l - 1))
            cellmax = max(cellmax, int(ncells))
            nwet = 0
            do j = ycut(l - 1) + 1, ycut(l)
              do i = xcut(k - 1) + 1, xcut(k)
                if (mask(i + 1, j + 1) > 0.5_rp) nwet = nwet + 1
              enddo
            enddo
            mem = (mcell * real(ncells, rp) + mwet * real(nwet, rp)) * 1.0e-6_rp   ! GB
            memmax = max(memmax, mem)
          enddo
        enddo
        ratio = real(cellmax, rp) * real(npx * npy, rp) / real(gnx * gny, rp)
        if ((case_tile_max_cells <= 0.0_rp .or. ratio <= case_tile_max_cells) .and. &
            (memlim <= 0.0_rp .or. memmax <= memlim)) exit
        if (wland >= 1.0_rp) exit
        wland = min(1.0_rp, wland * 1.5_rp)
      enddo
      if (comm_rank() == 0) then
        write(*,'(a,f7.2,a,f7.2,a,f7.2,a,f7.2,a)') 'tiles: memory model ', mcell, ' kB per cell + ', mwet, &
             ' kB per wet cell; largest tile ', memmax, ' GB (limit ', memlim, ' GB)'
        if (wland /= w0) &
             write(*,'(a,f6.3,a,f6.3,a)') 'tiles: land weight raised to ', wland, &
             ' to fit the memory / area limits (largest tile area ', ratio, ' x mean)'
        if (memlim > 0.0_rp .and. memmax > memlim) &
             write(*,'(a)') 'tiles: WARNING the estimated memory of the largest tile exceeds the limit'
      endif
    end select
    if (comm_rank() == 0) then
      write(*,'(a,a,a,f6.3)') 'tiles: balance = ', trim(mode), '  land weight = ', wland
      write(*,'(a,64i6)') 'tiles: x cuts =', xcut(0:npx)
      write(*,'(a,64i6)') 'tiles: y cuts =', ycut(0:npy)
      cmax = 0.0_rp; cmean = 0.0_rp
      do l = 1, npy
        do k = 1, npx
          ncells = (xcut(k) - xcut(k - 1)) * (ycut(l) - ycut(l - 1))
          nwet = 0
          do j = ycut(l - 1) + 1, ycut(l)
            do i = xcut(k - 1) + 1, xcut(k)
              if (mask(i + 1, j + 1) > 0.5_rp) nwet = nwet + 1
            enddo
          enddo
          tcost = real(nwet, rp) + wland * real(ncells - nwet, rp)
          cmax = max(cmax, tcost); cmean = cmean + tcost / real(npx * npy, rp)
          write(*,'(a,i3,a,i4,a,i4,a,i8,a,i8,a,f10.1)') 'tiles: rank', (l - 1) * npx + k - 1, &
               '  nx =', xcut(k) - xcut(k - 1), '  ny =', ycut(l) - ycut(l - 1), &
               '  cells =', ncells, '  wet =', nwet, '  cost =', tcost
        enddo
      enddo
      write(*,'(a,f8.4)') 'tiles: max/mean cost =', cmax / max(cmean, 1.0e-30_rp)
    endif
    deallocate(mask, cost)
  end subroutine tile_cuts

  subroutine tile_land_weight_rule(w, src)
    ! Land weight of the 'wet' balance: the namelist's tile_land_weight when
    ! set, otherwise 0.10 with MARBL and 0.35 without (measured on A100s,
    ! 2026-11-14). MARBL's work is per wet column, so its runs
    ! balance wet columns (MiniPac 2x2 +0.4 % per step at 0.35, Pac 8x1 +3 %
    ! at 0.25 on 2026-10-08); without MARBL, kernels that also run over land
    ! weigh more (Pac 8x1 / 16x1 -3 to -4 % split, -2 to -3 % IMEX, N2 -5 %
    ! at 0.35). Passive tracers without MARBL (generic, CDR_LITE) take 0.35:
    ! their transport is the same kind of work as T and S. Their storage
    ! (wet columns only) enters the memory guard below like MARBL's.
    real(rp), intent(out) :: w
    character(len=*), intent(out) :: src
    if (case_tile_land_weight >= 0.0_rp) then
      w = case_tile_land_weight
      src = 'the namelist (&tile_settings tile_land_weight)'
    elseif (marbl_on) then
      w = 0.10_rp
      src = 'the default for MARBL runs'
    else
      w = 0.35_rp
      src = 'the default for runs without MARBL'
    endif
  end subroutine tile_land_weight_rule

  subroutine tile_mem_model(memlim, mcell, mwet)
    ! Memory limit (GB) and model (kB per tile cell, kB per wet cell) of the
    ! 'wet' balance; namelist values when set, otherwise the defaults above.
    ! The limit is the same on every rank (minimum over the ranks).
#ifdef USE_CUDA
    use cudafor
    integer(kind=cuda_count_kind) :: freeb, totalb
    integer :: ierr
#endif
    real(rp), intent(out) :: memlim, mcell, mwet
    real(rp) :: dev
    mcell = case_tile_mem_cell_kb
    if (mcell <= 0.0_rp) mcell = 0.532_rp * real(case_nz, rp)
    mwet = case_tile_mem_wet_kb
    if (mwet <= 0.0_rp) mwet = 3.0_rp * real(case_ntp_est, rp) * real(case_nz, rp) * &
         real(storage_size(1.0_pp) / 8, rp) / 1000.0_rp
    memlim = case_tile_max_mem_gb
    if (memlim <= 0.0_rp) then
      dev = 0.0_rp
#ifdef USE_CUDA
      ierr = cudaMemGetInfo(freeb, totalb)
      if (ierr == 0) dev = real(totalb, rp) * 1.0e-9_rp
#endif
      memlim = 0.92_rp * dev
    endif
    memlim = comm_min_real(memlim)
  end subroutine tile_mem_model

  subroutine read_s_coord(unit, theta_s_in, theta_b_in, hc_in)
    integer, intent(in) :: unit
    real(rp), intent(inout) :: theta_s_in, theta_b_in, hc_in
    integer :: ios
    character(len=512) :: msg
    real(rp) :: theta_s, theta_b, hc
    namelist /s_coord/ theta_s, theta_b, hc
    theta_s = theta_s_in; theta_b = theta_b_in; hc = hc_in
    rewind(unit)
    read(unit, nml=s_coord, iostat=ios, iomsg=msg)
    call nml_stop(ios, msg, 'S_COORD')
    if (ios == 0) then
      theta_s_in = theta_s
      theta_b_in = theta_b
      hc_in = hc
    endif
  end subroutine read_s_coord

  subroutine read_time_stepping(unit, dt_in, ndtfast_in, ntimes_in, ninfo)
    integer, intent(in) :: unit
    real(rp), intent(inout) :: dt_in
    integer(ip), intent(inout) :: ndtfast_in, ntimes_in, ninfo
    integer :: ios
    character(len=512) :: msg
    real(rp) :: dt
    integer(ip) :: ndtfast, ntimes
    namelist /time_stepping/ dt, ndtfast, ntimes, ninfo
    dt = dt_in; ndtfast = ndtfast_in; ntimes = ntimes_in
    rewind(unit)
    read(unit, nml=time_stepping, iostat=ios, iomsg=msg)
    if (ios /= 0) then
      write(*,*) 'TIME_STEPPING missing or invalid: ', trim(iomsg_text(msg))
      error stop 'read_namelist'
    endif
    dt_in = dt
    ndtfast_in = ndtfast
    ntimes_in = ntimes
  end subroutine read_time_stepping

  subroutine set_rho0(r)
    ! The run's rho0: formulas' rho0 (managed; the EOS and pressure functions
    ! read it in kernels) and gpu_state's rho0_case (host copy for host code).
    real(rp), intent(in) :: r
    rho0_eos = r
    rho0_case = r
  end subroutine set_rho0

  subroutine read_optional_scalars(unit, zob_in, rdrg_in, rdrg2_in, visc2_in, &
                                   akv_bak_in, akt_bak_in, rho0_in)
    integer, intent(in) :: unit
    real(rp), intent(inout) :: zob_in, rdrg_in, rdrg2_in, visc2_in, akv_bak_in
    real(rp), intent(inout) :: akt_bak_in(2), rho0_in
    ! akt_bak and tnu2: one value per tracer (see case_tnu2). Only
    ! akt_bak(1:2) (T, S) is kept: entries beyond T and S are ignored, as on
    ! the CPU, where Akt is allocated to isalt and the other tracers mix
    ! with salinity's diffusivity. tnu2 goes to case_tnu2 (set_tnu2).
    integer :: ios
    character(len=512) :: msg
    real(rp) :: rdrg, rdrg2, zob, visc2, akv_bak, rho0
    real(rp) :: akt_bak(nml_ntrc_max), tnu2(nml_ntrc_max)
    logical :: linear_drag, ana_vmix
    logical :: lmd_mixing, lmd_kpp, lmd_bkpp, lmd_nonlocal, lmd_rimix, lmd_convec
    namelist /bottom_drag_settings/ rdrg, rdrg2, zob, linear_drag
    namelist /vertical_mixing_settings/ akv_bak, akt_bak, ana_vmix, &
                                        lmd_mixing, lmd_kpp, lmd_bkpp, lmd_nonlocal, lmd_rimix, lmd_convec
    namelist /lateral_visc_settings/ visc2
    namelist /tracer_diff2/ tnu2
    namelist /rho0_settings/ rho0
    rdrg = rdrg_in; rdrg2 = rdrg2_in; zob = zob_in
    visc2 = visc2_in; akv_bak = akv_bak_in
    akt_bak = 0.0_rp; akt_bak(1:2) = akt_bak_in
    tnu2 = 0.0_rp; rho0 = rho0_in
    linear_drag = .false.; ana_vmix = .false.
    ! The LMD settings of UCLA ROMS after 0.16.0 (there they replace the cpp
    ! keys LMD_*), with its defaults: the GPU has LMD94 interior mixing with
    ! KPP surface and bottom boundary layers, the nonlocal flux and Ri mixing
    ! (lmd.F90), and no convective mixing.
    lmd_mixing = .true.; lmd_kpp = .true.; lmd_bkpp = .true.
    lmd_nonlocal = .true.; lmd_rimix = .true.; lmd_convec = .false.
    rewind(unit); read(unit, nml=bottom_drag_settings, iostat=ios, iomsg=msg)
    call nml_stop(ios, msg, 'BOTTOM_DRAG_SETTINGS')
    rewind(unit); read(unit, nml=vertical_mixing_settings, iostat=ios, iomsg=msg)
    call nml_stop(ios, msg, 'VERTICAL_MIXING_SETTINGS')
    if (ana_vmix) then   ! UCLA ROMS: the case's ana_vmix.h
      write(*,'(a)') 'ERROR: VERTICAL_MIXING_SETTINGS ana_vmix = .true.: analytical vertical mixing (ana_vmix.h)'// &
                     ' is UCLA ROMS only'
      error stop 'read_namelist: ana_vmix'
    endif
    if (.not. (lmd_mixing .and. lmd_kpp .and. lmd_bkpp .and. lmd_nonlocal .and. lmd_rimix)) then
      write(*,'(a,5l2)') 'ERROR: VERTICAL_MIXING_SETTINGS lmd_mixing, lmd_kpp, lmd_bkpp, lmd_nonlocal, lmd_rimix =', &
                         lmd_mixing, lmd_kpp, lmd_bkpp, lmd_nonlocal, lmd_rimix
      write(*,'(a)') '  the GPU has LMD mixing with all five (the default); turning one off is UCLA ROMS only'
      error stop 'read_namelist: lmd'
    endif
    if (lmd_convec) then
      write(*,'(a)') 'ERROR: VERTICAL_MIXING_SETTINGS lmd_convec = .true.: convective mixing is UCLA ROMS only'
      error stop 'read_namelist: lmd_convec'
    endif
    rewind(unit); read(unit, nml=lateral_visc_settings, iostat=ios, iomsg=msg)
    call nml_stop(ios, msg, 'LATERAL_VISC_SETTINGS')
    rewind(unit); read(unit, nml=tracer_diff2, iostat=ios, iomsg=msg)
    call nml_stop(ios, msg, 'TRACER_DIFF2')
    rewind(unit); read(unit, nml=rho0_settings, iostat=ios, iomsg=msg)
    call nml_stop(ios, msg, 'RHO0_SETTINGS')
    ! UCLA ROMS has no default rho0 and stops without the group.
    if (ios < 0) error stop 'read_namelist: the namelist has no &rho0_settings (rho0), which UCLA ROMS requires too'
    zob_in = zob; rdrg_in = rdrg; rdrg2_in = rdrg2; visc2_in = visc2
    linear_drag_on = linear_drag
    akv_bak_in = akv_bak; akt_bak_in = akt_bak(1:2)
    case_tnu2 = tnu2
    rho0_in = rho0
  end subroutine read_optional_scalars

  subroutine load_case(nml_path)
    character(len=*), intent(in) :: nml_path
    integer :: ncid, xi_rho, eta_rho, xi_u, eta_v, s_rho
    integer :: i0, j0, nxi, neta
    integer(ip) :: k
    logical :: had_f, had_lat, passive_bg
    real(rp), parameter :: deg2rad = 3.14159265358979323846_rp / 180.0_rp
    real(rp), parameter :: omega_earth = 4.0_rp * 3.14159265358979323846_rp / (23.9344699_rp * 3600.0_rp)

    call read_namelist(nml_path)
    call alloc_state(nt)
    call init_pflx()                    ! calc_pflx: running means (restart fields) and fluxes
    call init_sponge_tune()             ! apply_sponge_tune: boundary tuning coefficients (0 until read)
    call init_spn_arrays()              ! apply_sponge_tune: fluxes and averages for the _spn output
    if (marbl_on) call marbl_gpu_setup_tracers()
    call passive_finish_list()          ! without MARBL: generic + CDR_LITE tracers
    ! the forcing files' start-up bytes, read ahead by threads in the
    ! background during the grid and initial-state reads (frc_io)
    call frc_warm_start()

    call nc_open_read(case_grdname, ncid)
    call check_grid_type(ncid)          ! a Cartesian grid file, or one without spherical, stops
    xi_rho = nc_dim_len(ncid, 'xi_rho')
    eta_rho = nc_dim_len(ncid, 'eta_rho')
    call set_grid_layout(ncid, i0, j0, nxi, neta)
    write(*,'(a,a)') 'grid file: ', trim(case_grdname)
    write(*,'(a,2i6,a,2i4)') '  xi_rho, eta_rho =', xi_rho, eta_rho, '  mapped i0,j0 =', i0, j0

    ! The static fields through the collective reader (whole-variable reads
    ! spread over the ranks, windows redistributed): phase 1 queues, phase 2 stores.
    do ld_phase = 1, 2
      if (ld_phase == 1) then
        call pr_begin()
      else
        call pr_take()
      endif
      call pr_store_2d(ncid, 'h', h(decomp%is, decomp%js), i0, j0, nxi, neta, i0f=tile_fi0, j0f=tile_fj0)
      call pr_store_2d(ncid, 'pm', pm(decomp%is, decomp%js), i0, j0, nxi, neta, i0f=tile_fi0, j0f=tile_fj0)
      call pr_store_2d(ncid, 'pn', pn(decomp%is, decomp%js), i0, j0, nxi, neta, i0f=tile_fi0, j0f=tile_fj0)
      if (nc_has_var(ncid, 'mask_rho')) then
        call pr_store_2d(ncid, 'mask_rho', rmask(decomp%is, decomp%js), i0, j0, nxi, neta, i0f=tile_fi0, j0f=tile_fj0)
      else
        rmask = 1.0_rp
      endif
      ! As roms_bugfix with SPHERICAL: f comes from lat_rho and the sidereal
      ! day, not from the grid file (whose f may use a 24 h day).
      had_lat = nc_has_var(ncid, 'lat_rho')
      if (had_lat) then
        call pr_store_2d(ncid, 'lat_rho', latr(decomp%is, decomp%js), i0, j0, nxi, neta, i0f=tile_fi0, j0f=tile_fj0)
      endif
      had_f = nc_has_var(ncid, 'f') .and. .not. had_lat
      if (had_f) then
        call pr_store_2d(ncid, 'f', f(decomp%is, decomp%js), i0, j0, nxi, neta, i0f=tile_fi0, j0f=tile_fj0)
      endif
      if (nc_has_var(ncid, 'lon_rho')) then
        call pr_store_2d(ncid, 'lon_rho', lonr(decomp%is, decomp%js), i0, j0, nxi, neta, i0f=tile_fi0, j0f=tile_fj0)
      endif
      if (nc_has_var(ncid, 'angle')) then
        call pr_store_2d(ncid, 'angle', angler(decomp%is, decomp%js), i0, j0, nxi, neta, i0f=tile_fi0, j0f=tile_fj0)
      endif
      if (ld_phase == 1) call pr_flush(ncid)
    enddo
    call pr_end()
    call nc_close(ncid)
    call wall_stamp('grid read')
    if (.not. had_f) then
      f(i0:i0+nxi-1, j0:j0+neta-1) = omega_earth * &
           sin(deg2rad * latr(i0:i0+nxi-1, j0:j0+neta-1))
    endif

    call sanitize_land()
    call pad_physical_halo()
    call fill_static_halos()
    ! setup_metrics, the mask builders and build_tp_columns are host loops
    ! over pm/pn/h/rmask: wait for the sanitize/pad kernels (on one tile
    ! without neighbours no halo exchange synchronizes them).
    call sync_arch()
    call setup_metrics()
    call fill_metric_halos()
    call build_wet_list()
    call build_dry_map()
    ! The passives are stored over wet columns (and the boundary rows) only,
    ! so they are allocated once the mask is final.
    call build_tp_columns()
    call alloc_passive()
    if (ntp > 0) write(*,'(a,i0,a,i0,a,i0,a)') 'passive storage: rank ', comm_rank(), '  columns ', ntpcol, &
         ' of ', (decomp%ie - decomp%is + 1) * (decomp%je - decomp%js + 1), ' (wet + boundary rows)'
    write(*,'(a,i0,a,i0,a,i0,a,i0)') 'dry skip: rank ', comm_rank(), '  wet ', nwet, &
         '  deep-land ', ndeep, '  radius ', dry_radius
    visc2_r = visc2
    visc2_p = visc2
    call set_tnu2()

    call nc_open_read(case_inifile, ncid)
    write(*,'(a,a)') 'init file: ', trim(case_inifile)
    ! the initial or restart file may have the other periodic layout
    call set_file_layout(ncid, 'initial', case_inifile)
    ! tile extents of the staggered fields (the file dims are global)
    xi_u = merge(nxi, nxi - 1, case_periodic_x)
    eta_v = merge(neta, neta - 1, case_periodic_y)
    s_rho = nc_dim_len(ncid, 's_rho')
    if (s_rho /= decomp%nz) then
      write(*,*) 's_rho', s_rho, '/= namelist nz', decomp%nz
      error stop 'load_case'
    endif
    call load_init_records(ncid, i0, j0, nxi, neta, xi_u, eta_v)
    call load_rst_ub(ncid, int(case_record))   ! apply_sponge_tune: the CPU's get_init_ub
    call nc_close(ncid)
    call mask_loaded_velocities()
    call fill_masked_velocity_halos()
    if (calc_pflx) call init_pflx_slow(ncid_has_uslow, ncid_has_vslow)
    call wall_stamp('initial state read')

    call sanitize_land()
    call pad_physical_halo()
    call fill_static_halos()
    ! Slot 3 is the nnew workspace. CPU leaves it at 0 after get_init;
    ! Orlanski vin on the first step is that zero, not a copy of nstp.
    ! Slot 2 is n-1 only when both records were restored; otherwise copy
    ! the current state into the AB/AM slots.
    call copy_initial_slots(.not. case_have_prev)
    if (.not. case_exact_restart) call init_barotropic_fluxes()
    knew = 1
    nstp = 1
    nrhs = 1
    tdays = start_time * sec2day
    call dump_vic('after load')
    if (.not. passive_loaded) call init_passive()
    if (marbl_on .and. .not. passive_loaded) error stop 'MARBL: initial file lacks the MARBL tracers'
    call passive_hold(0_ip)   ! use_constant_Fe (no-op otherwise): Fe at its value from the start
    call init_forcing()
    call wall_stamp('forcing init')
    if (marbl_on) call marbl_gpu_init_forcing()
    call wall_stamp('marbl forcing init')
    call init_bry()
    call frc_warm_flush()              ! read the first records' bytes ahead (frc_io)
    call wall_stamp('boundary init')
    call init_tides()
    call wall_stamp('tide init')
    ! the closed sides are known from here on (obc_*)
    call zero_closed_wall_velocities()
    ! the sponge follows the open sides (obc_*), known from here on
    call apply_sponge()
    passive_bg = .false.
    if (ntp > 0) passive_bg = any(tnu2_tp /= 0.0_rp)
    call build_mix_map(passive_bg)
    write(*,'(a,i0,a,i0,a,i0)') 'mixing skip: rank ', comm_rank(), '  active wet cells ', nmix, ' of ', nwet
    ! after the initial state: the river faces add to riv_umask/riv_vmask
    ! as read from the initial file (CPU: get_init, then calc_river_flux);
    ! before close_frc_cache: it scans the forcing files' open handles
    call init_rivers(case_grdname, bgc_physics_subcycle)   ! subcycling: also the window's halo faces
    call wall_stamp('river init')
    call init_cdr(case_grdname)       ! CDR releases (passive list and columns final)
    call wall_stamp('cdr init')
    call init_cdr_lite()              ! CDR_LITE surface forcing (binds forcing series)
    call init_cflx_corr()             ! CFLX_CORR tracers (after init_cdr_lite sizes cdrl_psf)
    call wall_stamp('cdr_lite init')
    call close_frc_cache()
    frc_slot = 0
    call set_forces()
    call wall_stamp('first forcing records')
    call set_rivers(0)                ! river volume at time n for set_HUV (CPU: set_forces)
    call set_cdr_pred()               ! CDR volume at time n for the initial omega and w (CPU: set_forces)
    call wall_stamp('first river records')
    call set_bry_all()
    call wall_stamp('first boundary records')
    call set_tides(pot_phase=fs_pot_phase)   ! the implicit free surface's potential time (0.5 otherwise)
    call wall_stamp('first tides')
    ! The CPU's start-up diagnostics before its initial history record
    ! (main.F90 after this set_forces: set_depth, set_HUV, omega,
    ! rho_eos): the initial record's rho, omega and w, and the depths the
    ! initial MARBL diagnostics need. Every step recomputes them first.
    iic = 0
    call set_depth()
    call set_HUV()
    call omega()
    call rho_eos(nstp)
    ! BGC subcycling (no-op unless bgc_physics_subcycle): checks, window
    ! sums, the BGC state copied to every slot
    call bgcsub_init()
    ! the CPU's initial MARBL diagnostics (its first wrt_bgc)
    if (marbl_on) call marbl_gpu_init_diagnostics()
    call wall_stamp('initial diagnostics')
    call frc_warm_end()
    call set_output_root(case_output_root, case_title)
    call init_output()
    call wall_stamp('history/restart output init')
    call init_zslice_output()         ! z-slices (zslice_settings); its double capacity before any double record
    call set_avg_root(case_output_root)
    call init_avg_output()            ! before the outputs that write a double record at start-up
    call set_bgc_root(case_output_root)
    call init_bgc_output()            ! writes its start-up records
    call init_cdr_lite_output()       ! after the history/restart staging is sized
    call init_random_output()         ! surface passive tracers (random_output_settings)
    call init_cdr_gas_output()        ! writes its start (bracket) record
    call init_cdr_output()
    call init_upscale_output()        ! after init_bry (open sides)
    call init_extract()               ! child-grid boundary extraction
    call set_spn_root(case_output_root)
    call init_spn_output()            ! apply_sponge_tune + wrt_sponge: the _spn file (after init_bry: open sides)
    call wall_stamp('output init')
  end subroutine load_case

  subroutine check_grid_type(ncid)
    ! The grid file's variable spherical ('T' or 'F') must agree with
    ! &grid_settings spherical, as UCLA ROMS's check_grid_type: the GPU's grids
    ! are spherical (read_namelist stops on spherical = .false.), so a
    ! Cartesian file ('F') stops here instead of running with f from lat_rho.
    ! As in UCLA ROMS, a file without the variable, or with one that cannot be
    ! read as a character (e.g. a netCDF-4 string), stops too.
    integer, intent(in) :: ncid
    character(len=1) :: c
    logical :: found
    if (.not. nc_has_var(ncid, 'spherical')) then
      if (comm_rank() == 0) write(*,'(3a)') "ERROR: Cannot find variable 'spherical' within netCDF file '", &
                                            trim(case_grdname), "'."
      error stop 'load_case: grid file spherical'
    endif
    call nc_get_char_var(ncid, 'spherical', c, found)
    if (.not. found) then
      if (comm_rank() == 0) write(*,'(3a)') "ERROR: Cannot read variable 'spherical' from netCDF file ", &
                                            trim(case_grdname), " (it must be a character, 'T' or 'F')."
      error stop 'load_case: grid file spherical'
    endif
    if (c == 'F' .or. c == 'f') then
      if (comm_rank() == 0) then
        write(*,'(3a)') 'ERROR: the grid file ', trim(case_grdname), " is Cartesian (spherical = 'F'), but"
        write(*,'(a)') '  GRID_SETTINGS spherical = .true. (the default): the GPU has spherical grids only;'// &
                       ' Cartesian grids (spherical = .false.) are UCLA ROMS only'
      endif
      error stop 'load_case: grid file spherical'
    endif
  end subroutine check_grid_type

  subroutine load_init_records(ncid, i0, j0, nxi, neta, xi_u, eta_v)
    ! UCLA EXACT_RESTART soft policy: if two consecutive records exist
    ! (ocean_time differs by dt, time_step consecutive when present) then
    ! restore 3-D u/v/t into slots 2 then 1. Coupling DU/DV_avg* from the
    ! last record are required to keep the exact (non-forward) first step.
    integer, intent(in) :: ncid, i0, j0, nxi, neta, xi_u, eta_v
    integer :: nrecs, rec, ibuf(8)
    real(rp) :: tbuf(1), time_bak, tscale
    logical :: times_ok, steps_ok, have_coup, has_tstep, fs_rates_read
    logical :: have_sc, take_rates, take_mg, take_imex, imex_n2r, imex_om
    integer :: nsf
    real(8) :: fsc(fs_nsc), isc(imex_nsc)
    character(len=64) :: units

    case_exact_restart = .false.
    case_have_prev = .false.
    forw_start = 1
    ntstart = 1
    rec = 1
    nrecs = 1
    tscale = 1.0_rp
    have_coup = .false.
    fs_rates_read = .false.
    has_tstep = .false.

    if (nc_has_var(ncid, 'ocean_time')) then
      nrecs = nc_var_nrecs(ncid, 'ocean_time')
      if (case_nrrec > 0) then
        rec = case_nrrec
        if (rec > nrecs) then
          write(*,*) 'requested restart record', rec, 'exceeds nrecs', nrecs
          error stop 'load_case'
        endif
      else
        rec = nrecs
      endif
      units = ''
      call nc_get_att_text(ncid, 'ocean_time', 'units', units)
      if (units(1:3) == 'day' .or. units(1:3) == 'Day') tscale = 86400.0_rp
      call nc_get_1d(ncid, 'ocean_time', tbuf, rec)
      start_time = tbuf(1) * tscale
      time = start_time

      times_ok = .false.
      steps_ok = .true.
      if (rec >= 2) then
        call nc_get_1d(ncid, 'ocean_time', tbuf, rec - 1)
        time_bak = tbuf(1) * tscale
        times_ok = (abs(start_time - time_bak - dt) < 0.01_rp * dt)
        if (.not. times_ok) then
          write(*,'(a,2i4,a)') 'WARNING: Exact restart is requested, but ', &
               rec - 1, rec, ' are not consecutive time steps; using forward start.'
        endif
      else
        write(*,'(a)') 'WARNING: Exact restart is requested, but the initial file ' // &
             'does not contain sufficient records.'
      endif

      has_tstep = nc_has_var(ncid, 'time_step')
      if (has_tstep) then
        call nc_get_ints(ncid, 'time_step', ibuf, rec)
        ntstart = ibuf(1) + 1
        if (times_ok) then
          ! CPU get_init: ntstart = time_step(n-1)+1, then require
          ! time_step(n) == ntstart, i.e. the two records differ by 1.
          call nc_get_ints(ncid, 'time_step', ibuf, rec - 1)
          steps_ok = (ibuf(1) + 1 == ntstart - 1)
          if (.not. steps_ok) then
            write(*,'(a,2i4,a)') 'WARNING: Exact restart is requested, but ', &
                 rec - 1, rec, ' are not consecutive time_step values; using forward start.'
          endif
        endif
      endif

      have_coup = has_coupling_fields(ncid)
      if (times_ok .and. steps_ok) then
        write(*,'(a,i0,a)') 'exact-restart: reading previous 3-D record ', rec - 1, ' into slot 2'
        case_have_prev = .true.
      endif
      if (times_ok .and. steps_ok .and. have_coup .and. has_tstep) then
        case_exact_restart = .true.
        forw_start = 1
      else
        forw_start = ntstart
        if (times_ok .and. steps_ok .and. .not. have_coup) then
          write(*,'(a)') 'WARNING: Exact restart cancelled: DU/DV_avg coupling fields missing.'
        endif
      endif
    else
      rec = 1
    endif
    case_record = rec

    write(*,'(a,i0,a,i0)') 'exact-restart: reading current record ', rec, ' into slot 1; nrecs=', nrecs
    ! implicit free surface scalars (the CPU's fs_rst_get): the format version of the stored state
    ! (another version gives a cold start of the memory), the fs_mg_lag > 1 phase and stored fine operator
    take_rates = .true.; take_mg = .false.
    if (fs_on) then
      have_sc = nc_has_var(ncid, 'fs_rst_scal')
      fsc = 0.0d0
      if (have_sc) call nc_get_vec_rec_d(ncid, 'fs_rst_scal', fsc, rec)
      call fs_rst_scal_in(have_sc, fsc, take_rates, take_mg)
    endif
    ! IMEX_IGW exact restart (CPU 22c05bc1 imex_rst_get): the IMEX state of the record when
    ! the restart is exact and the record has a complete state for this run's settings
    take_imex = .false.; imex_n2r = .false.; imex_om = .false.
    if (imex_rst_has('imex_rst_scal')) then
      have_sc = nc_has_var(ncid, 'imex_rst_scal')
      isc = 0.0d0
      if (have_sc) then                   ! (files with 16 scalars, written before the 17th was added)
        nsf = max(1, min(nc_dim_len(ncid, 'imex_nscal'), imex_nsc))
        call nc_get_vec_rec_d(ncid, 'imex_rst_scal', isc(1:nsf), rec)
      endif
      take_imex = imex_rst_accept(case_exact_restart, have_sc, isc)
      ! imex_n2raw: read when in the file (every file with a taper since CPU 72539140; no setup lag or
      ! a file of e8fca7b-aeceaec before), else recomputed
      imex_n2r = take_imex .and. nc_has_var(ncid, 'imex_n2raw')
      ! 'modal' reference (CPU imex_rst_get): read when the run may be 'modal' (decided at the first step)
      imex_om = take_imex .and. imex_obm_rst_may('imex_obcm') .and. nc_has_var(ncid, 'imex_obcm')
    endif
    ! All records through the collective reader: phase 1 queues every window,
    ! pr_flush reads whole variables in parallel and redistributes, phase 2
    ! stores the windows (same call sequence both times).
    do ld_phase = 1, 2
      if (ld_phase == 1) then
        call pr_begin()
      else
        call pr_take()
      endif
      if (case_have_prev) then
        call load_3d_record(ncid, rec - 1, 2, i0, j0, nxi, neta, xi_u, eta_v)
        call load_rufrc_slot(ncid, rec - 1, 2, i0, j0, nxi, neta, xi_u, eta_v)
      endif
      call load_2d_record(ncid, rec, i0, j0, nxi, neta, xi_u, eta_v)
      call load_3d_record(ncid, rec, 1, i0, j0, nxi, neta, xi_u, eta_v)
      call load_rufrc_slot(ncid, rec, 1, i0, j0, nxi, neta, xi_u, eta_v)
      if (have_coup .or. has_coupling_fields(ncid)) then
        call load_coupling_fields(ncid, rec, i0, j0, nxi, neta, xi_u, eta_v)
        ! implicit free surface: the generalized-alpha rates and delta (CPU a0e9e2be fs_rst_get)
        if (fs_on .and. take_rates .and. nc_has_var(ncid, 'fs_delta')) then
          fs_rates_read = .true.
          call fs_alloc_rates()
          call pr_store_2d(ncid, 'fs_udu', udu(decomp%is, decomp%js), i0+case_du, j0, xi_u, neta, rec, i0f=tile_fu0, j0f=tile_fj0)
          call pr_store_2d(ncid, 'fs_gru', gru(decomp%is, decomp%js), i0+case_du, j0, xi_u, neta, rec, i0f=tile_fu0, j0f=tile_fj0)
          call pr_store_2d(ncid, 'fs_udv', udv(decomp%is, decomp%js), i0, j0+case_dv, nxi, eta_v, rec, i0f=tile_fi0, j0f=tile_fv0)
          call pr_store_2d(ncid, 'fs_grv', grv(decomp%is, decomp%js), i0, j0+case_dv, nxi, eta_v, rec, i0f=tile_fi0, j0f=tile_fv0)
          call pr_store_2d(ncid, 'fs_qd', qd(decomp%is, decomp%js), i0, j0, nxi, neta, rec, i0f=tile_fi0, j0f=tile_fj0)
          call pr_store_2d(ncid, 'fs_delta', xx(decomp%is, decomp%js), i0, j0, nxi, neta, rec, i0f=tile_fi0, j0f=tile_fj0)
          if (take_mg) then
            call pr_store_2d(ncid, 'fs_mge0', mg_se0(decomp%is, decomp%js), i0, j0, nxi, neta, rec, i0f=tile_fi0, j0f=tile_fj0)
            call pr_store_2d(ncid, 'fs_mgcu', mg_scu(decomp%is, decomp%js), i0+case_du, j0, xi_u, neta, rec, i0f=tile_fu0, j0f=tile_fj0)
            call pr_store_2d(ncid, 'fs_mgcv', mg_scv(decomp%is, decomp%js), i0, j0+case_dv, nxi, eta_v, rec, i0f=tile_fi0, j0f=tile_fv0)
          endif
        endif
      endif
      if (calc_pflx) call load_pflx_slow(ncid, rec, i0, j0, nxi, neta, xi_u, eta_v)
      if (take_imex) call load_imex_state(ncid, rec, i0, j0, nxi, neta, xi_u, eta_v, imex_n2r, imex_om)
      if (ld_phase == 1) then
        call wall_stamp('ini queued')
        call pr_flush(ncid)
        call wall_stamp('ini read')
      endif
    enddo
    call pr_end()
    if (take_imex) call imex_rst_loaded(isc, imex_n2r, imex_om)
    if (fs_rates_read .and. take_mg) call fs_mg_loaded()
    if (fs_rates_read) then
      call fs_rst_loaded()
    elseif (fs_on .and. take_rates .and. comm_rank() == 0) then
      write(*,'(a)') ' IMPLICIT_FS: no rates in the initial file (cold start of the generalized-alpha memory)'
    endif
    call wall_stamp('ini stored')
    if (case_exact_restart) then
      write(*,'(a,f12.4,a,i0,a,i0)') 'get_init :: Exact restart from day =', &
           start_time * sec2day, ' rec =', rec, ' ntstart=', ntstart
    elseif (nc_has_var(ncid, 'time_step')) then
      write(*,'(a,f12.4,a,i0,a,i0)') 'get_init :: Approximate, single-step restart from day =', &
           start_time * sec2day, ' rec =', rec, ' ntstart=', ntstart
    else
      write(*,'(a,f12.4,a,i0)') 'get_init :: Read initial conditions for day =', &
           start_time * sec2day, ' record =', rec
    endif
    call fill_loaded_halos()
    call wall_stamp('ini halos')
  end subroutine load_init_records

  subroutine load_imex_state(ncid, rec, i0, j0, nxi, neta, xi_u, eta_v, n2r, om)
    ! the IMEX_IGW state of the file (CPU 73a63afb imex_rst_get; his_io writes it): the time-less
    ! copy, or (files of e8fca7b-aeceaec, a copy per record) record rec's (par_read takes the record
    ! only for a variable that has the record dimension); only what the settings in effect use;
    ! n2r: imex_n2raw is read (else imex_rst_loaded recomputes it); om: imex_obcm
    integer, intent(in) :: ncid, rec, i0, j0, nxi, neta, xi_u, eta_v
    logical, intent(in) :: n2r, om
    integer :: nz, is, js
    nz = decomp%nz; is = decomp%is; js = decomp%js
    call pr_store_3d(ncid, 'imex_pgu', im_pgu(is, js, 1, ipg_nm1), i0+case_du, j0, xi_u, neta, nz, rec, i0f=tile_fu0, j0f=tile_fj0)
    call pr_store_3d(ncid, 'imex_pgv', im_pgv(is, js, 1, ipg_nm1), i0, j0+case_dv, nxi, eta_v, nz, rec, i0f=tile_fi0, j0f=tile_fv0)
    call pr_store_3d(ncid, 'imex_dpw', im_dpw(is, js, 1), i0, j0, nxi, neta, nz, rec, i0f=tile_fi0, j0f=tile_fj0)
    if (imex_rst_has('imex_xp')) then
      if (imex_stage_on()) then
        call pr_store_3d(ncid, 'imex_xp', im_hs1(is, js, 1), i0, j0, nxi, neta, nz, rec, i0f=tile_fi0, j0f=tile_fj0)
        call pr_store_3d(ncid, 'imex_xc', im_hs2(is, js, 1), i0, j0, nxi, neta, nz, rec, i0f=tile_fi0, j0f=tile_fj0)
      else
        call pr_store_3d(ncid, 'imex_xp', im_hsol(is, js, 1, 1), i0, j0, nxi, neta, nz, rec, i0f=tile_fi0, j0f=tile_fj0)
        call pr_store_3d(ncid, 'imex_xc', im_hsol(is, js, 1, 2), i0, j0, nxi, neta, nz, rec, i0f=tile_fi0, j0f=tile_fj0)
      endif
    endif
    if (imex_rst_has('imex_mxp')) then
      call pr_store_3d(ncid, 'imex_mxp', im_mq(is, js, 1, 1), i0, j0, nxi, neta, nz, rec, i0f=tile_fi0, j0f=tile_fj0)
      call pr_store_3d(ncid, 'imex_mxc', im_mq(is, js, 1, 2), i0, j0, nxi, neta, nz, rec, i0f=tile_fi0, j0f=tile_fj0)
    endif
    call pr_store_3d(ncid, 'imex_bref', im_bref(is, js, 1), i0, j0, nxi, neta, nz, rec, i0f=tile_fi0, j0f=tile_fj0)
    if (n2r) &
         call pr_store_3d(ncid, 'imex_n2raw', im_n2raw(is, js, 1), i0, j0, nxi, neta, nz, rec, i0f=tile_fi0, j0f=tile_fj0)
    if (imex_rst_has('imex_hzop')) then
      call pr_store_3d(ncid, 'imex_hzop', im_hzop(is, js, 1), i0, j0, nxi, neta, nz, rec, i0f=tile_fi0, j0f=tile_fj0)
      call pr_store_3d(ncid, 'imex_dza', im_dza(is, js, 1), i0, j0, nxi, neta, nz, rec, i0f=tile_fi0, j0f=tile_fj0)
    else
      call pr_store_3d(ncid, 'imex_n2o', im_n2o(is, js, 1), i0, j0, nxi, neta, nz, rec, i0f=tile_fi0, j0f=tile_fj0)
    endif
    if (om) call pr_store_3d(ncid, 'imex_obcm', im_obcm(is, js, 1), i0, j0, nxi, neta, nz, rec, i0f=tile_fi0, j0f=tile_fj0)
  end subroutine load_imex_state

  logical function has_coupling_fields(ncid) result(ok)
    integer, intent(in) :: ncid
    ok = nc_has_var(ncid, 'DU_avg1') .and. nc_has_var(ncid, 'DV_avg1') .and. &
         nc_has_var(ncid, 'DU_avg2') .and. nc_has_var(ncid, 'DV_avg2') .and. &
         nc_has_var(ncid, 'DU_avg_bak') .and. nc_has_var(ncid, 'DV_avg_bak')
  end function has_coupling_fields

  subroutine load_2d_record(ncid, rec, i0, j0, nxi, neta, xi_u, eta_v)
    integer, intent(in) :: ncid, rec, i0, j0, nxi, neta, xi_u, eta_v
    call pr_store_2d(ncid, 'zeta', zeta(decomp%is, decomp%js, 1), i0, j0, nxi, neta, rec, i0f=tile_fi0, j0f=tile_fj0)
    call pr_store_2d(ncid, 'ubar', ubar(decomp%is, decomp%js, 1), i0+case_du, j0, xi_u, neta, rec, i0f=tile_fu0, j0f=tile_fj0)
    call pr_store_2d(ncid, 'vbar', vbar(decomp%is, decomp%js, 1), i0, j0+case_dv, nxi, eta_v, rec, i0f=tile_fi0, j0f=tile_fv0)
    if (nc_has_var(ncid, 'hbls')) then
      call pr_store_2d(ncid, 'hbls', hbls(decomp%is, decomp%js), i0, j0, nxi, neta, rec, i0f=tile_fi0, j0f=tile_fj0)
    endif
    if (nc_has_var(ncid, 'hbbl')) then
      call pr_store_2d(ncid, 'hbbl', hbbl(decomp%is, decomp%js), i0, j0, nxi, neta, rec, i0f=tile_fi0, j0f=tile_fj0)
    endif
    ! River masks (CPU get_init: needed for exact restarts). Absent: 0.
    ! Clamped to [0, 1] as the CPU does (fill values on land), not masked
    ! with umask/vmask: river faces have umask = 0.
    if (nc_has_var(ncid, 'riv_umask')) then
      call pr_store_2d(ncid, 'riv_umask', riv_umask(decomp%is, decomp%js), i0+case_du, j0, xi_u, neta, rec, i0f=tile_fu0, j0f=tile_fj0)
      if (pr_taking()) then
        where (riv_umask /= riv_umask .or. riv_umask < 0.0_rp .or. riv_umask > 1.0_rp) riv_umask = 0.0_rp
      endif
    endif
    if (nc_has_var(ncid, 'riv_vmask')) then
      call pr_store_2d(ncid, 'riv_vmask', riv_vmask(decomp%is, decomp%js), i0, j0+case_dv, nxi, eta_v, rec, i0f=tile_fi0, j0f=tile_fv0)
      if (pr_taking()) then
        where (riv_vmask /= riv_vmask .or. riv_vmask < 0.0_rp .or. riv_vmask > 1.0_rp) riv_vmask = 0.0_rp
      endif
    endif
  end subroutine load_2d_record

  subroutine load_3d_record(ncid, rec, tindx, i0, j0, nxi, neta, xi_u, eta_v)
    integer, intent(in) :: ncid, rec, tindx, i0, j0, nxi, neta, xi_u, eta_v
    integer :: itp
    call pr_store_3d(ncid, 'u', u(decomp%is, decomp%js, 1, tindx), i0+case_du, j0, xi_u, neta, decomp%nz, rec, i0f=tile_fu0, j0f=tile_fj0)
    call pr_store_3d(ncid, 'v', v(decomp%is, decomp%js, 1, tindx), i0, j0+case_dv, nxi, eta_v, decomp%nz, rec, i0f=tile_fi0, j0f=tile_fv0)
    call pr_store_3d(ncid, 'temp', t(decomp%is, decomp%js, 1, tindx, 1), i0, j0, nxi, neta, decomp%nz, rec, i0f=tile_fi0, j0f=tile_fj0)
    call pr_store_3d(ncid, 'salt', t(decomp%is, decomp%js, 1, tindx, 2), i0, j0, nxi, neta, decomp%nz, rec, i0f=tile_fi0, j0f=tile_fj0)
    ! Passive tracers, when the file carries them (float32 in restarts).
    if (ntp > 0) then
      if (nc_has_var(ncid, trim(passive_name(1)))) then
        ! Gather all tracers in host memory in tp's (tracer, i, j, k) order and
        ! store them with one sweep: per-tracer stores into the managed array
        ! walk every page ntp times. A tracer the file lacks stays 0, as in
        ! the CPU model (e.g. CDR_LITE tracers in a file without them).
        do itp = 1, ntp
          if (.not. nc_has_var(ncid, trim(passive_name(itp)))) then
            if (pr_taking() .and. tindx == 1 .and. comm_rank() == 0) &
                 write(*,'(a,a,a)') '  --- ', trim(passive_name(itp)), ' not in initial file: 0'
            cycle
          endif
          call pr_store_3d_pt(ncid, trim(passive_name(itp)), tp(1, 0, 1, tindx), ntp, itp, &
                              i0, j0, nxi, neta, decomp%nz, rec, i0f=tile_fi0, j0f=tile_fj0)
        enddo
        if (pr_taking()) passive_loaded = .true.
      endif
    endif
    if (marbl_on .and. tindx == 1) call marbl_gpu_load_state(ncid, rec, i0, j0, nxi, neta, tile_fi0, tile_fj0)
  end subroutine load_3d_record

  subroutine load_coupling_fields(ncid, rec, i0, j0, nxi, neta, xi_u, eta_v)
    integer, intent(in) :: ncid, rec, i0, j0, nxi, neta, xi_u, eta_v
    call pr_store_2d(ncid, 'DU_avg1', DU_avg1(decomp%is, decomp%js), i0+case_du, j0, xi_u, neta, rec, i0f=tile_fu0, j0f=tile_fj0)
    call pr_store_2d(ncid, 'DV_avg1', DV_avg1(decomp%is, decomp%js), i0, j0+case_dv, nxi, eta_v, rec, i0f=tile_fi0, j0f=tile_fv0)
    call pr_store_2d(ncid, 'DU_avg2', DU_avg2(decomp%is, decomp%js), i0+case_du, j0, xi_u, neta, rec, i0f=tile_fu0, j0f=tile_fj0)
    call pr_store_2d(ncid, 'DV_avg2', DV_avg2(decomp%is, decomp%js), i0, j0+case_dv, nxi, eta_v, rec, i0f=tile_fi0, j0f=tile_fv0)
    call pr_store_2d(ncid, 'DU_avg_bak', DU_avg_bak(decomp%is, decomp%js), i0+case_du, j0, xi_u, neta, rec, i0f=tile_fu0, j0f=tile_fj0)
    call pr_store_2d(ncid, 'DV_avg_bak', DV_avg_bak(decomp%is, decomp%js), i0, j0+case_dv, nxi, eta_v, rec, i0f=tile_fi0, j0f=tile_fv0)
    ! CPU get_init: zero true land but keep river faces (umask = 0, riv_umask = 1)
    DU_avg1 = DU_avg1 * (umask + riv_umask)
    DV_avg1 = DV_avg1 * (vmask + riv_vmask)
    DU_avg2 = DU_avg2 * (umask + riv_umask)
    DV_avg2 = DV_avg2 * (vmask + riv_vmask)
    DU_avg_bak = DU_avg_bak * (umask + riv_umask)
    DV_avg_bak = DV_avg_bak * (vmask + riv_vmask)
  end subroutine load_coupling_fields

  subroutine load_pflx_slow(ncid, rec, i0, j0, nxi, neta, xi_u, eta_v)
    ! The CPU's get_init_slow: the running means of calc_pflx from the
    ! current record, masked; u_slow and v_slow absent: the velocity
    ! (init_pflx_slow, after the velocities are loaded and masked); p_slow
    ! absent: 0 (init_pflx).
    integer, intent(in) :: ncid, rec, i0, j0, nxi, neta, xi_u, eta_v
    ncid_has_uslow = nc_has_var(ncid, 'u_slow')
    ncid_has_vslow = nc_has_var(ncid, 'v_slow')
    if (ncid_has_uslow) then
      call pr_store_3d(ncid, 'u_slow', u_slow(decomp%is, decomp%js, 1), i0+case_du, j0, xi_u, neta, decomp%nz, rec, &
                       i0f=tile_fu0, j0f=tile_fj0)
    endif
    if (ncid_has_vslow) then
      call pr_store_3d(ncid, 'v_slow', v_slow(decomp%is, decomp%js, 1), i0, j0+case_dv, nxi, eta_v, decomp%nz, rec, &
                       i0f=tile_fi0, j0f=tile_fv0)
    endif
    if (nc_has_var(ncid, 'p_slow')) then
      call pr_store_3d(ncid, 'p_slow', p_slow(decomp%is, decomp%js, 1), i0, j0, nxi, neta, decomp%nz, rec, &
                       i0f=tile_fi0, j0f=tile_fj0)
    elseif (pr_taking() .and. comm_rank() == 0) then
      write(*,'(a)') ' --- WARNING: p_slow not in initial file.  Initialized to 0.0'
    endif
  end subroutine load_pflx_slow

  subroutine init_pflx_slow(have_u, have_v)
    ! After the restart read: mask the running means read from the file, or
    ! start them from the (masked) velocity of the current record as the
    ! CPU does (the full velocity, owned faces 1:i1 x j0:j1 / i0:i1 x 1:j1);
    ! exchange p_slow.
    logical, intent(in) :: have_u, have_v
    integer(ip) :: k, ia, ib, ja, jb
    call sync_arch()
    if (have_u) then
      do k = 1, decomp%nz
        u_slow(:, :, k) = u_slow(:, :, k) * umask
      enddo
    else
      ia = 1; ib = merge(decomp%nx + 1, decomp%nx, decomp%edge_e)
      ja = merge(0, 1, decomp%edge_s); jb = merge(decomp%ny + 1, decomp%ny, decomp%edge_n)
      u_slow(ia:ib, ja:jb, :) = u(ia:ib, ja:jb, :, 1)
      if (comm_rank() == 0) write(*,'(a)') ' --- WARNING: u_slow not in initial file.  Initialized to u'
    endif
    if (have_v) then
      do k = 1, decomp%nz
        v_slow(:, :, k) = v_slow(:, :, k) * vmask
      enddo
    else
      ia = merge(0, 1, decomp%edge_w); ib = merge(decomp%nx + 1, decomp%nx, decomp%edge_e)
      ja = 1; jb = merge(decomp%ny + 1, decomp%ny, decomp%edge_n)
      v_slow(ia:ib, ja:jb, :) = v(ia:ib, ja:jb, :, 1)
      if (comm_rank() == 0) write(*,'(a)') ' --- WARNING: v_slow not in initial file.  Initialized to v'
    endif
    do k = 1, decomp%nz
      p_slow(:, :, k) = p_slow(:, :, k) * rmask
    enddo
    call pflx_fill_slow_halos()
  end subroutine init_pflx_slow

  subroutine load_rufrc_slot(ncid, rec, tindx, i0, j0, nxi, neta, xi_u, eta_v)
    integer, intent(in) :: ncid, rec, tindx, i0, j0, nxi, neta, xi_u, eta_v
    character(len=16) :: uname, vname
    if (nc_has_var(ncid, 'rufrc_bak')) then
      uname = 'rufrc_bak'
    elseif (nc_has_var(ncid, 'rufrc')) then
      uname = 'rufrc'
    else
      return
    endif
    if (nc_has_var(ncid, 'rvfrc_bak')) then
      vname = 'rvfrc_bak'
    elseif (nc_has_var(ncid, 'rvfrc')) then
      vname = 'rvfrc'
    else
      return
    endif
    call pr_store_2d(ncid, trim(uname), rufrc_bak(decomp%is, decomp%js, tindx), i0+case_du, j0, xi_u, neta, rec, i0f=tile_fu0, j0f=tile_fj0)
    call pr_store_2d(ncid, trim(vname), rvfrc_bak(decomp%is, decomp%js, tindx), i0, j0+case_dv, nxi, eta_v, rec, i0f=tile_fi0, j0f=tile_fv0)
    rufrc_bak(:, :, tindx) = rufrc_bak(:, :, tindx) * umask
    rvfrc_bak(:, :, tindx) = rvfrc_bak(:, :, tindx) * vmask
  end subroutine load_rufrc_slot

  subroutine set_grid_layout(ncid, i0, j0, nxi, neta)
    ! The window of the grid file each tile reads (i0, j0: local start of the
    ! rho window; nxi, neta: its size), with the file's layout checked
    ! (set_file_layout). decomp was made with the namelist's periodicity
    ! (apply_decomp).
    integer, intent(in)  :: ncid
    integer, intent(out) :: i0, j0, nxi, neta
    i0 = merge(1, 0, case_periodic_x); j0 = merge(1, 0, case_periodic_y)
    case_du = merge(0, 1, case_periodic_x); case_dv = merge(0, 1, case_periodic_y)
    nxi = int(decomp%nx) + merge(0, 2, case_periodic_x)
    neta = int(decomp%ny) + merge(0, 2, case_periodic_y)
    call set_file_layout(ncid, 'grid', case_grdname)
  end subroutine set_grid_layout

  subroutine set_file_layout(ncid, what, path)
    ! The file start of this tile's window in a grid, initial or restart
    ! file. A closed direction needs
    ! LLm+2 (MMm+2) rho points. A periodic direction takes either layout,
    ! each file on its own: roms_gpu's LLm (MMm), no boundary points, or UCLA
    ! ROMS's LLm+2 (MMm+2), whose first and last points are periodic copies
    ! (roms_mpi.F90 mpi_setup); only the interior is read, and the u (v)
    ! points 1..LLm (MMm), the same in both. Any other size stops the run.
    integer,          intent(in) :: ncid
    character(len=*), intent(in) :: what, path
    integer :: nxr, ner, sx, sy
    if (.not. (nc_has_dim(ncid, 'xi_rho') .and. nc_has_dim(ncid, 'eta_rho'))) then
      if (comm_rank() == 0) write(*,'(3a)') '  ', what, &
           ' file has no xi_rho / eta_rho dimension: read in the layout of the grid file'
      return
    endif
    nxr = nc_dim_len(ncid, 'xi_rho'); ner = nc_dim_len(ncid, 'eta_rho')
    sx = axis_layout(nxr, int(case_llm), case_periodic_x)
    sy = axis_layout(ner, int(case_mmm), case_periodic_y)
    if (comm_rank() == 0) then
      write(*,'(3a,i0,a,i0,a,l1,a,l1,2a)') '  ', what, ' file layout: ', nxr, ' x ', ner, &
           ', ew_periodic = ', case_periodic_x, ', ns_periodic = ', case_periodic_y, ': ', &
           trim(layout_name(sx, sy))
      if (sx < 0 .or. sy < 0) then
        write(*,'(4a)') 'the ', what, ' file does not match ew_periodic / ns_periodic in &periodic_settings: ', trim(path)
        if (sx < 0) call layout_hint('xi_rho', nxr, 'LLm', int(case_llm), 'ew_periodic', case_periodic_x)
        if (sy < 0) call layout_hint('eta_rho', ner, 'MMm', int(case_mmm), 'ns_periodic', case_periodic_y)
        flush(6)
      endif
    endif
    if (sx < 0 .or. sy < 0) error stop 'set_file_layout: file size does not match the periodicity (see above)'
    tile_fi0 = int(decomp%i0) + sx; tile_fu0 = int(decomp%i0)
    tile_fj0 = int(decomp%j0) + sy; tile_fv0 = int(decomp%j0)
  end subroutine set_file_layout

  integer function axis_layout(nfile, nint, periodic) result(shift)
    ! File start of the first interior rho point minus that of the window
    ! (decomp%i0): 0 for a closed direction (LLm+2, the window starts at the
    ! boundary point) and for roms_gpu's periodic LLm, 1 for UCLA ROMS's
    ! periodic LLm+2 (skip the copy), -1 when the size fits neither.
    integer, intent(in) :: nfile, nint
    logical, intent(in) :: periodic
    shift = -1
    if (nfile == nint + 2) shift = merge(1, 0, periodic)
    if (periodic .and. nfile == nint) shift = 0
  end function axis_layout

  function layout_name(sx, sy) result(name)
    integer, intent(in) :: sx, sy
    character(len=80) :: name
    if (sx < 0 .or. sy < 0) then
      name = 'does not match'
    elseif (.not. (case_periodic_x .or. case_periodic_y)) then
      name = 'closed (LLm+2 x MMm+2)'
    elseif ((sx == 1 .or. .not. case_periodic_x) .and. (sy == 1 .or. .not. case_periodic_y)) then
      name = 'UCLA ROMS layout (LLm+2 x MMm+2)'
    elseif (sx == 0 .and. sy == 0) then
      name = 'roms_gpu layout (no boundary points in a periodic direction)'
    else
      name = 'roms_gpu layout in one periodic direction, UCLA ROMS layout in the other'
    endif
  end function layout_name

  subroutine layout_hint(dim, nfile, nname, nint, key, periodic)
    character(len=*), intent(in) :: dim, nname, key
    integer,          intent(in) :: nfile, nint
    logical,          intent(in) :: periodic
    if (periodic) then
      write(*,'(3a,i0,3a,i0,3a,i0,a)') '  ', dim, ' = ', nfile, ': with ', key, ' = .true. expected ', nint, ' (', &
           nname, ', roms_gpu layout) or ', nint + 2, ' (UCLA ROMS layout)'
    else
      write(*,'(3a,i0,3a,i0,2a)') '  ', dim, ' = ', nfile, ': with ', key, ' = .false. expected ', nint + 2, &
           ' (', nname//'+2)'
      if (nfile == nint) write(*,'(5a)') '  (', dim, ' = ', nname, &
           ' is a periodic direction in the roms_gpu layout: set '//key//' = .true.)'
    endif
  end subroutine layout_hint

  subroutine zero_closed_wall_velocities()
    ! CPU get_init (get_init_mod.F90:695-730): on a closed, non-periodic side the
    ! normal velocity on the boundary face is set to zero, for an initial file
    ! that was not made for a closed side: u and ubar on the west (i = 1) and
    ! east (i = nx+1) faces, v and vbar on the south (j = 1) and north (j = ny+1)
    ! faces. Here after init_bry, which sets obc_*, so every slot the
    ! load and copy_initial_slots filled is zeroed, and the cold-start barotropic
    ! fluxes are recomputed. A closed side whose boundary faces are land (CCS
    ! east) is already zero.
    ! The zeroing is per tile; the halo refill after it is collective, so every
    ! rank takes part whenever the domain has a closed side.
    integer(ip) :: j, k, m, nx, ny, nz, is, ie, js, je
    logical :: cw, ce, cs, cn, zw, ze, zs, zn
    nx = decomp%nx; ny = decomp%ny; nz = decomp%nz
    is = decomp%is; ie = decomp%ie; js = decomp%js; je = decomp%je
    cw = .not. obc_west .and. .not. case_periodic_x
    ce = .not. obc_east .and. .not. case_periodic_x
    cs = .not. obc_south .and. .not. case_periodic_y
    cn = .not. obc_north .and. .not. case_periodic_y
    if (.not. (cw .or. ce .or. cs .or. cn)) return
    zw = decomp%edge_w .and. cw; ze = decomp%edge_e .and. ce
    zs = decomp%edge_s .and. cs; zn = decomp%edge_n .and. cn
    if (zw .or. ze) then
#ifdef USE_CUDA
      !$cuf kernel do(2) <<<*,*>>>
#endif
      do k = 1, nz
        do j = js, je
          if (zw) then
            u(1, j, k, 1) = 0.0_rp; u(1, j, k, 2) = 0.0_rp
          endif
          if (ze) then
            u(nx + 1, j, k, 1) = 0.0_rp; u(nx + 1, j, k, 2) = 0.0_rp
          endif
        enddo
      enddo
#ifdef USE_CUDA
      !$cuf kernel do(1) <<<*,*>>>
#endif
      do j = js, je
        do m = 1, 4
          if (zw) ubar(1, j, m) = 0.0_rp
          if (ze) ubar(nx + 1, j, m) = 0.0_rp
        enddo
      enddo
    endif
    if (zs .or. zn) then
#ifdef USE_CUDA
      !$cuf kernel do(2) <<<*,*>>>
#endif
      do k = 1, nz
        do j = is, ie
          if (zs) then
            v(j, 1, k, 1) = 0.0_rp; v(j, 1, k, 2) = 0.0_rp
          endif
          if (zn) then
            v(j, ny + 1, k, 1) = 0.0_rp; v(j, ny + 1, k, 2) = 0.0_rp
          endif
        enddo
      enddo
#ifdef USE_CUDA
      !$cuf kernel do(1) <<<*,*>>>
#endif
      do j = is, ie
        do m = 1, 4
          if (zs) vbar(j, 1, m) = 0.0_rp
          if (zn) vbar(j, ny + 1, m) = 0.0_rp
        enddo
      enddo
    endif
    call fill_masked_velocity_halos()
    if (.not. case_exact_restart) call init_barotropic_fluxes()
    if (comm_rank() == 0) write(*,'(a,4l2)') 'closed sides W E S N: boundary-face velocity set to 0:', &
         cw, ce, cs, cn
  end subroutine zero_closed_wall_velocities

  subroutine init_barotropic_fluxes()
    ! CPU set_depth with iic == 0, which main.F90 calls after get_init on
    ! every start that is not an exact restart (get_init leaves iic = 1 only
    ! after a successful exact restart): the fast-time-averaged barotropic
    ! fluxes from the initial state,
    !   DU_avg1 = 0.5*(h(i-1)+h(i)+zeta(i)+zeta(i-1))*dn_u*ubar,
    ! which the first step's predictor coupling uses as its target. Without
    ! it a cold start couples to zero transport.
    integer(ip) :: i, j, is, ie, js, je
    is = decomp%is; ie = decomp%ie; js = decomp%js; je = decomp%je
#ifdef USE_CUDA
    !$cuf kernel do(2) <<<*,*>>>
#endif
    do j = js, je
      do i = is, ie
        if (i > is) DU_avg1(i, j) = 0.5_rp * (h(i - 1, j) + h(i, j) + zeta(i, j, 1) + &
                                    zeta(i - 1, j, 1)) * dn_u(i, j) * (ubar(i, j, 1))
        if (j > js) DV_avg1(i, j) = 0.5_rp * (h(i, j) + h(i, j - 1) + zeta(i, j, 1) + &
                                    zeta(i, j - 1, 1)) * dm_v(i, j) * (vbar(i, j, 1))
      enddo
    enddo
  end subroutine init_barotropic_fluxes

  subroutine mask_loaded_velocities()
    ! CPU get_init: the loaded ubar/vbar (slot 1) and u/v (slots 1 and 2)
    ! times (umask + riv_umask) / (vmask + riv_vmask): zero on land, kept on
    ! river faces. Initial files may hold nonzero velocities on land
    ! (Iceland0: every land face), which the CPU never sees.
    integer(ip) :: i, j, k, n, is, ie, js, je, nz
    is = decomp%is; ie = decomp%ie; js = decomp%js; je = decomp%je
    nz = decomp%nz
#ifdef USE_CUDA
    !$cuf kernel do(2) <<<*,*>>>
#endif
    do j = js, je
      do i = is, ie
        ubar(i, j, 1) = ubar(i, j, 1) * (umask(i, j) + riv_umask(i, j))
        vbar(i, j, 1) = vbar(i, j, 1) * (vmask(i, j) + riv_vmask(i, j))
      enddo
    enddo
#ifdef USE_CUDA
    !$cuf kernel do(3) <<<*,*>>>
#endif
    do k = 1, nz
      do j = js, je
        do i = is, ie
          do n = 1, 2
            u(i, j, k, n) = u(i, j, k, n) * (umask(i, j) + riv_umask(i, j))
            v(i, j, k, n) = v(i, j, k, n) * (vmask(i, j) + riv_vmask(i, j))
          enddo
        enddo
      enddo
    enddo
  end subroutine mask_loaded_velocities

  subroutine fill_masked_velocity_halos()
    ! Refill the tile halos of what mask_loaded_velocities changed. Before
    ! fill_metric_halos, umask/vmask were 1 on a tile's outermost halo column/row,
    ! so a land face there kept the file's velocity: on CCS the Nass river faces at
    ! the 2x4 tile cut kept the CPU's river velocity while their owner zeroed
    ! it, and the predictor's UP3 stencil read the stale copy. With the masks
    ! filled this refill changes nothing; it is kept as a guard.
    integer(ip) :: n
    call halo_fill_2d_s(ubar, STAGGER_U, 1_ip)
    call halo_fill_2d_s(vbar, STAGGER_V, 1_ip)
    do n = 1, 2
      call halo_fill_3d_s(u, STAGGER_U, n)
      call halo_fill_3d_s(v, STAGGER_V, n)
    enddo
  end subroutine fill_masked_velocity_halos

  subroutine sanitize_land()
    ! Elementwise on the device: the state may already be on the GPU (the
    ! restart is stored by device kernels), and host loops over these
    ! managed arrays migrated ~2 GB per rank to the host and back. The tests
    ! and assignments per element are those of the former host loops.
    integer(ip) :: i, j, k, n, m, is, ie, js, je, nz, ntr, c, nt3
    is = decomp%is; ie = decomp%ie; js = decomp%js; je = decomp%je
    nz = decomp%nz; ntr = size(t, 5)
#ifdef USE_CUDA
    !$cuf kernel do(2) <<<*,*>>>
#endif
    do j = js, je
      do i = is, ie
        if (rmask(i, j) /= rmask(i, j)) rmask(i, j) = 0.0_rp
        if (rmask(i, j) < 0.5_rp) then
          rmask(i, j) = 0.0_rp
          if (h(i, j) /= h(i, j) .or. h(i, j) <= 0.0_rp) h(i, j) = 1.0_rp
          if (pm(i, j) /= pm(i, j) .or. pm(i, j) <= 0.0_rp) pm(i, j) = 1.0_rp
          if (pn(i, j) /= pn(i, j) .or. pn(i, j) <= 0.0_rp) pn(i, j) = 1.0_rp
          ! CPU setup_grid writes f from lat_rho unmasked; Coriolis uses it on land.
          do m = 1, 4
            zeta(i, j, m) = 0.0_rp
          enddo
          hbls(i, j) = 0.0_rp
          hbbl(i, j) = 0.0_rp
          do n = 1, ntr
            do m = 1, 3
              do k = 1, nz
                t(i, j, k, m, n) = 0.0_rp
              enddo
            enddo
          enddo
        endif
        if (h(i, j) /= h(i, j) .or. h(i, j) <= 0.0_rp) h(i, j) = 1.0_rp
        if (pm(i, j) /= pm(i, j) .or. pm(i, j) <= 0.0_rp) pm(i, j) = 1.0e-4_rp
        if (pn(i, j) /= pn(i, j) .or. pn(i, j) <= 0.0_rp) pn(i, j) = 1.0e-4_rp
        if (f(i, j) /= f(i, j)) f(i, j) = 0.0_rp
      enddo
    enddo
#ifdef USE_CUDA
    !$cuf kernel do(3) <<<*,*>>>
#endif
    do k = 1, nz
      do j = js, je
        do i = is, ie
          do n = 1, 3
            if (u(i, j, k, n) /= u(i, j, k, n)) u(i, j, k, n) = 0.0_rp
            if (v(i, j, k, n) /= v(i, j, k, n)) v(i, j, k, n) = 0.0_rp
          enddo
          do n = 1, ntr
            do m = 1, 3
              if (t(i, j, k, m, n) /= t(i, j, k, m, n)) t(i, j, k, m, n) = 0.0_rp
            enddo
          enddo
        enddo
      enddo
    enddo
#ifdef USE_CUDA
    !$cuf kernel do(2) <<<*,*>>>
#endif
    do j = js, je
      do i = is, ie
        do m = 1, 4
          if (ubar(i, j, m) /= ubar(i, j, m)) ubar(i, j, m) = 0.0_rp
          if (vbar(i, j, m) /= vbar(i, j, m)) vbar(i, j, m) = 0.0_rp
          if (zeta(i, j, m) /= zeta(i, j, m)) zeta(i, j, m) = 0.0_rp
        enddo
      enddo
    enddo
    ! The passive tracers at land as the CPU's (0): land cells inside the
    ! tile read the zero column, but the stored columns of the boundary ring
    ! held the initial file's land values until the first step's boundary
    ! conditions (seen in the initial history record and in averages over
    ! the first steps).
    if (ntp > 0 .and. allocated(tp)) then
      nt3 = int(ntp)
#ifdef USE_CUDA
      !$cuf kernel do(2) <<<*,*>>>
#endif
      do j = js, je
        do i = is, ie
          c = tpcol(i, j)
          if (c > 0 .and. rmask(i, j) < 0.5_rp) then
            do m = 1, 3
              do k = 1, nz
                do n = 1, nt3
                  tp(n, c, k, m) = 0.0_pp
                enddo
              enddo
            enddo
          endif
        enddo
      enddo
    endif
  end subroutine sanitize_land

  subroutine pad_physical_halo()
    ! Halo cells outside a physical edge: copy column 0 / nx+1 outward
    ! (west/east), then copy row 0 / ny+1 metrics and zero the state
    ! (south/north). Device kernels, one per edge in the former order (the
    ! south/north passes read the corner cells the west/east passes wrote).
    integer(ip) :: i, j, k, m, n, ms, is, ie, js, je, nx, ny, nz, ntr, isrc, jsrc, i0, i1, j0, j1
    is = decomp%is; ie = decomp%ie
    js = decomp%js; je = decomp%je
    nx = decomp%nx; ny = decomp%ny; nz = decomp%nz; ntr = size(t, 5)
    do m = 1, 2
      if (m == 1) then
        if (.not. decomp%edge_w) cycle
        i0 = is; i1 = -1; isrc = 0
      else
        if (.not. decomp%edge_e) cycle
        i0 = nx + 2; i1 = ie; isrc = nx + 1
      endif
#ifdef USE_CUDA
      !$cuf kernel do(2) <<<*,*>>>
#endif
      do j = js, je
        do i = i0, i1
          h(i, j) = h(isrc, j); pm(i, j) = pm(isrc, j); pn(i, j) = pn(isrc, j)
          rmask(i, j) = rmask(isrc, j); f(i, j) = f(isrc, j)
          lonr(i, j) = lonr(isrc, j); latr(i, j) = latr(isrc, j); angler(i, j) = angler(isrc, j)
          do k = 1, 4
            zeta(i, j, k) = zeta(isrc, j, k)
            ubar(i, j, k) = ubar(isrc, j, k)
            vbar(i, j, k) = vbar(isrc, j, k)
          enddo
          do n = 1, 3
            do k = 1, nz
              u(i, j, k, n) = u(isrc, j, k, n)
              v(i, j, k, n) = v(isrc, j, k, n)
            enddo
          enddo
          do n = 1, ntr
            do ms = 1, 3
              do k = 1, nz
                t(i, j, k, ms, n) = t(isrc, j, k, ms, n)
              enddo
            enddo
          enddo
          hbls(i, j) = hbls(isrc, j); hbbl(i, j) = hbbl(isrc, j)
        enddo
      enddo
    enddo
    do m = 1, 2
      if (m == 1) then
        if (.not. decomp%edge_s) cycle
        j0 = js; j1 = -1; jsrc = 0
      else
        if (.not. decomp%edge_n) cycle
        j0 = ny + 2; j1 = je; jsrc = ny + 1
      endif
#ifdef USE_CUDA
      !$cuf kernel do(2) <<<*,*>>>
#endif
      do j = j0, j1
        do i = is, ie
          h(i, j) = h(i, jsrc); pm(i, j) = pm(i, jsrc); pn(i, j) = pn(i, jsrc)
          f(i, j) = f(i, jsrc)
          lonr(i, j) = lonr(i, jsrc); latr(i, j) = latr(i, jsrc); angler(i, j) = angler(i, jsrc)
          rmask(i, j) = 0.0_rp
          umask(i, j) = 0.0_rp
          vmask(i, j) = 0.0_rp
          do k = 1, 4
            zeta(i, j, k) = 0.0_rp
            ubar(i, j, k) = 0.0_rp
            vbar(i, j, k) = 0.0_rp
          enddo
          do n = 1, 3
            do k = 1, nz
              u(i, j, k, n) = 0.0_rp
              v(i, j, k, n) = 0.0_rp
            enddo
          enddo
          do n = 1, ntr
            do ms = 1, 3
              do k = 1, nz
                t(i, j, k, ms, n) = 0.0_rp
              enddo
            enddo
          enddo
          hbls(i, j) = 0.0_rp
          hbbl(i, j) = 0.0_rp
        enddo
      enddo
    enddo
  end subroutine pad_physical_halo

  subroutine copy_initial_slots(copy_prev)
    ! zeta/ubar/vbar slots 2-4 = slot 1; with copy_prev also u, v and the
    ! two active tracers slot 2 = slot 1 (device kernels, as sanitize_land).
    logical, intent(in) :: copy_prev
    integer(ip) :: i, j, k, m, is, ie, js, je, nz
    is = decomp%is; ie = decomp%ie; js = decomp%js; je = decomp%je; nz = decomp%nz
#ifdef USE_CUDA
    !$cuf kernel do(2) <<<*,*>>>
#endif
    do j = js, je
      do i = is, ie
        do m = 2, 4
          zeta(i, j, m) = zeta(i, j, 1)
          ubar(i, j, m) = ubar(i, j, 1)
          vbar(i, j, m) = vbar(i, j, 1)
        enddo
      enddo
    enddo
    if (.not. copy_prev) return
#ifdef USE_CUDA
    !$cuf kernel do(3) <<<*,*>>>
#endif
    do k = 1, nz
      do j = js, je
        do i = is, ie
          u(i, j, k, 2) = u(i, j, k, 1)
          v(i, j, k, 2) = v(i, j, k, 1)
          t(i, j, k, 2, 1) = t(i, j, k, 1, 1)
          t(i, j, k, 2, 2) = t(i, j, k, 1, 2)
        enddo
      enddo
    enddo
  end subroutine copy_initial_slots

  subroutine fill_static_halos()
    ! Tile halos of the grid fields: the window read covers local 0..nx+1
    ! and pad_physical_halo the physical edges; the two halo points toward a
    ! neighbor tile come from that neighbor. No-op on a single tile.
    call halo_fill_2d(h, STAGGER_RHO)
    call halo_fill_2d(pm, STAGGER_RHO)
    call halo_fill_2d(pn, STAGGER_RHO)
    call halo_fill_2d(rmask, STAGGER_RHO)
    call halo_fill_2d(f, STAGGER_RHO)
    call halo_fill_2d(lonr, STAGGER_RHO)
    call halo_fill_2d(latr, STAGGER_RHO)
    call halo_fill_2d(angler, STAGGER_RHO)
  end subroutine fill_static_halos

  subroutine fill_metric_halos()
    ! setup_metrics sets the u-point fields from is+1 and the v-point fields from
    ! js+1, so on a tile's outermost halo column (u) or row (v) they kept their
    ! defaults (masks 1). Take them from the neighbor tile, as for the grid fields,
    ! before anything reads them. The p-point fields (pmask, dm_p, dn_p) have the
    ! same gap, but no kernel reads them on the outermost halo. No-op on a single tile.
    call halo_fill_2d(umask, STAGGER_U)
    call halo_fill_2d(dm_u, STAGGER_U)
    call halo_fill_2d(dn_u, STAGGER_U)
    call halo_fill_2d(pmon_u, STAGGER_U)
    call halo_fill_2d(vmask, STAGGER_V)
    call halo_fill_2d(dm_v, STAGGER_V)
    call halo_fill_2d(dn_v, STAGGER_V)
    call halo_fill_2d(pnom_v, STAGGER_V)
  end subroutine fill_metric_halos

  subroutine fill_loaded_halos()
    ! Tile halos of every state field read from the initial/restart file
    ! (slots 1 and 2; slot 2 only matters for an exact restart). No-op on a
    ! single tile.
    integer(ip) :: n, itrc
    do n = 1, 2
      call halo_fill_2d_s(zeta, STAGGER_RHO, n)
      call halo_fill_2d_s(ubar, STAGGER_U, n)
      call halo_fill_2d_s(vbar, STAGGER_V, n)
      call halo_fill_3d_s(u, STAGGER_U, n)
      call halo_fill_3d_s(v, STAGGER_V, n)
      do itrc = 1, nt
        call halo_fill_3d_t(t, STAGGER_RHO, n, itrc)
      enddo
      if (ntp > 0) call halo_fill_3d_tp(tp, ntp, n)
    enddo
    call halo_fill_2d(hbls, STAGGER_RHO)
    call halo_fill_2d(hbbl, STAGGER_RHO)
    call halo_fill_2d(DU_avg1, STAGGER_U)
    call halo_fill_2d(DV_avg1, STAGGER_V)
    call halo_fill_2d(DU_avg2, STAGGER_U)
    call halo_fill_2d(DV_avg2, STAGGER_V)
    call halo_fill_2d(DU_avg_bak, STAGGER_U)
    call halo_fill_2d(DV_avg_bak, STAGGER_V)
    call halo_fill_2d(rufrc, STAGGER_U)
    call halo_fill_2d(rvfrc, STAGGER_V)
  end subroutine fill_loaded_halos

  subroutine report_loaded_case()
    integer(ip) :: nwet, i, j, k
    real(rp) :: hmin, hmax, tmin, tmax, zmax, umax
    nwet = count(rmask(1:decomp%nx, 1:decomp%ny) > 0.5_rp)
    hmin = huge(1.0_rp); hmax = -huge(1.0_rp)
    tmin = huge(1.0_rp); tmax = -huge(1.0_rp)
    zmax = 0.0_rp; umax = 0.0_rp
    do j = 1, decomp%ny
      do i = 1, decomp%nx
        if (rmask(i, j) > 0.5_rp) then
          hmin = min(hmin, h(i, j))
          hmax = max(hmax, h(i, j))
          zmax = max(zmax, abs(zeta(i, j, 1)))
          do k = 1, decomp%nz
            tmin = min(tmin, t(i, j, k, 1, 1))
            tmax = max(tmax, t(i, j, k, 1, 1))
          enddo
        endif
      enddo
    enddo
    umax = 0.0_rp
    ic_u_i = 0; ic_u_j = 0; ic_u_k = 0
    do j = 1, decomp%ny
      do i = 1, decomp%nx + 1
        if (umask(i, j) <= 0.5_rp) cycle
        do k = 1, decomp%nz
          if (abs(u(i, j, k, 1)) > umax) then
            umax = abs(u(i, j, k, 1))
            ic_u_i = i; ic_u_j = j; ic_u_k = k
          endif
        enddo
      enddo
    enddo
    ic_u_val = umax
    write(*,'(a)') 'loaded case'
    write(*,'(a,a)') '  title  = ', trim(case_title)
    write(*,'(a,3i6)') '  nx,ny,nz = ', decomp%nx, decomp%ny, decomp%nz
    write(*,'(a,i8)') '  wet rho = ', nwet
    write(*,'(a,2es14.6)') '  h min,max = ', hmin, hmax
    write(*,'(a,2es14.6)') '  T min,max = ', tmin, tmax
    write(*,'(a,es14.6)') '  max |zeta| = ', zmax
    write(*,'(a,es14.6,a,3i6)') '  max |u|    = ', umax, ' at i,j,k =', ic_u_i, ic_u_j, ic_u_k
    write(*,'(a,es14.6)') '  ocean_time = ', start_time
    write(*,'(a,2i8,a,l1)') '  ntstart, forw_start = ', ntstart, forw_start, &
         '  exact = ', case_exact_restart
    write(*,'(a,3es12.4)') '  dt, theta_s, hc = ', dt, theta_s, hc
    iic = 0
    knew = 1
    call set_depth()
    write(*,'(a,es14.6)') '  max |Hz|   = ', maxval(abs(Hz(1:decomp%nx, 1:decomp%ny, :)), &
         mask=spread(rmask(1:decomp%nx, 1:decomp%ny) > 0.5_rp, 3, decomp%nz))
  end subroutine report_loaded_case

  subroutine write_toy_case(dir, llm, mmm, nz)
    character(len=*), intent(in) :: dir
    integer(ip),      intent(in) :: llm, mmm, nz
    integer :: ncid, d_xi, d_eta, d_xiu, d_etav, d_s, d_t, nxi, neta
    integer :: i, j, k
    integer :: id_h, id_pm, id_pn, id_mask, id_f, id_z, id_ub, id_vb, id_u, id_v, id_t, id_s, id_ot
    real(rp), allocatable :: a2(:,:), au(:,:), av(:,:), a3(:,:,:), au3(:,:,:), av3(:,:,:)
    integer :: unit

    nxi = llm + 2
    neta = mmm + 2
    allocate(a2(nxi, neta), au(nxi - 1, neta), av(nxi, neta - 1))
    allocate(a3(nxi, neta, nz), au3(nxi - 1, neta, nz), av3(nxi, neta - 1, nz))

    do j = 1, neta
      do i = 1, nxi
        a2(i, j) = 200.0_rp + real(i + j, rp)
      enddo
    enddo
    call nc_create(trim(dir)//'/toy_grid.nc', ncid)
    d_xi = nc_def_dim(ncid, 'xi_rho', nxi)
    d_eta = nc_def_dim(ncid, 'eta_rho', neta)
    d_xiu = nc_def_dim(ncid, 'xi_u', nxi - 1)
    d_etav = nc_def_dim(ncid, 'eta_v', neta - 1)
    id_h = nc_def_var(ncid, 'h', (/d_xi, d_eta/))
    id_pm = nc_def_var(ncid, 'pm', (/d_xi, d_eta/))
    id_pn = nc_def_var(ncid, 'pn', (/d_xi, d_eta/))
    id_mask = nc_def_var(ncid, 'mask_rho', (/d_xi, d_eta/))
    id_f = nc_def_var(ncid, 'f', (/d_xi, d_eta/))
    call nc_enddef(ncid)
    call nc_put_2d(ncid, 'h', a2)
    a2 = 1.0_rp / 12000.0_rp
    call nc_put_2d(ncid, 'pm', a2)
    call nc_put_2d(ncid, 'pn', a2)
    a2 = 1.0_rp
    a2(3, 3) = 0.0_rp
    call nc_put_2d(ncid, 'mask_rho', a2)
    a2 = 1.0e-4_rp
    call nc_put_2d(ncid, 'f', a2)
    call nc_close(ncid)

    a2 = 0.01_rp
    a2(3, 3) = 0.0_rp
    au = 0.02_rp
    av = -0.03_rp
    do k = 1, nz
      a3(:, :, k) = 15.0_rp + 0.1_rp * real(k, rp)
      au3(:, :, k) = 0.05_rp
      av3(:, :, k) = -0.04_rp
    enddo
    call nc_create(trim(dir)//'/toy_init.nc', ncid)
    d_t = nc_def_dim(ncid, 'ocean_time', 1)
    d_s = nc_def_dim(ncid, 's_rho', nz)
    d_xi = nc_def_dim(ncid, 'xi_rho', nxi)
    d_eta = nc_def_dim(ncid, 'eta_rho', neta)
    d_xiu = nc_def_dim(ncid, 'xi_u', nxi - 1)
    d_etav = nc_def_dim(ncid, 'eta_v', neta - 1)
    id_ot = nc_def_var(ncid, 'ocean_time', (/d_t/))
    id_z = nc_def_var(ncid, 'zeta', (/d_xi, d_eta/))
    id_ub = nc_def_var(ncid, 'ubar', (/d_xiu, d_eta/))
    id_vb = nc_def_var(ncid, 'vbar', (/d_xi, d_etav/))
    id_u = nc_def_var(ncid, 'u', (/d_xiu, d_eta, d_s/))
    id_v = nc_def_var(ncid, 'v', (/d_xi, d_etav, d_s/))
    id_t = nc_def_var(ncid, 'temp', (/d_xi, d_eta, d_s/))
    id_s = nc_def_var(ncid, 'salt', (/d_xi, d_eta, d_s/))
    call nc_enddef(ncid)
    call nc_put_1d(ncid, 'ocean_time', (/ 86400.0_rp /))
    call nc_put_2d(ncid, 'zeta', a2)
    call nc_put_2d(ncid, 'ubar', au)
    call nc_put_2d(ncid, 'vbar', av)
    call nc_put_3d(ncid, 'u', au3)
    call nc_put_3d(ncid, 'v', av3)
    call nc_put_3d(ncid, 'temp', a3)
    a3 = 35.0_rp
    call nc_put_3d(ncid, 'salt', a3)
    call nc_close(ncid)

    open(newunit=unit, file=trim(dir)//'/toy.nml', status='replace')
    write(unit,'(a)') '&param_settings'
    write(unit,'(a,i0)') '    llm = ', llm
    write(unit,'(a,i0)') '    mmm = ', mmm
    write(unit,'(a)')    '    np_eta = 1'
    write(unit,'(a)')    '    np_xi = 1'
    write(unit,'(a)')    '    nt_bgc = 0'
    write(unit,'(a)')    '    nt_passive = 0'
    write(unit,'(a,i0)') '    nz = ', nz
    write(unit,'(a)')    '/'
    write(unit,'(a)') '&grid_settings'
    write(unit,'(a)') "    grdname = 'toy_grid.nc'"
    write(unit,'(a)') '/'
    write(unit,'(a)') '&initial_conditions'
    write(unit,'(a)') "    inifile = 'toy_init.nc'"
    write(unit,'(a)') '/'
    write(unit,'(a)') '&s_coord'
    write(unit,'(a)') '    hc = 250.0'
    write(unit,'(a)') '    theta_b = 6.0'
    write(unit,'(a)') '    theta_s = 6.0'
    write(unit,'(a)') '/'
    write(unit,'(a)') '&time_stepping'
    write(unit,'(a)') '    dt = 900.0'
    write(unit,'(a)') '    ndtfast = 20'
    write(unit,'(a)') '    ninfo = 1'
    write(unit,'(a)') '    ntimes = 3'
    write(unit,'(a)') '/'
    write(unit,'(a)') '&bottom_drag_settings'
    write(unit,'(a)') '    rdrg = 0.0'
    write(unit,'(a)') '    rdrg2 = 0.001'
    write(unit,'(a)') '    zob = 0.01'
    write(unit,'(a)') '/'
    write(unit,'(a)') '&vertical_mixing_settings'
    write(unit,'(a)') '    akt_bak = 0.0, 0.0'
    write(unit,'(a)') '    akv_bak = 0.0'
    write(unit,'(a)') '/'
    write(unit,'(a)') '&surf_frc_settings'
    write(unit,'(a)') "    surf_frc_type = 'none'"
    write(unit,'(a)') '/'
    write(unit,'(a)') '&open_boundary_settings'
    write(unit,'(a)') '    obc_west = .false., obc_east = .false., obc_south = .false., obc_north = .false.'
    write(unit,'(a)') '/'
    write(unit,'(a)') '&lateral_visc_settings'
    write(unit,'(a)') '    visc2 = 0.0'
    write(unit,'(a)') '/'
    write(unit,'(a)') '&tracer_diff2'
    write(unit,'(a)') '    tnu2 = 0.0, 0.0'
    write(unit,'(a)') '/'
    write(unit,'(a)') '&rho0_settings'
    write(unit,'(a)') '    rho0 = 1000.0'
    write(unit,'(a)') '/'
    write(unit,'(a)') '&simulation_name_settings'
    write(unit,'(a)') "    output_root_name = './output'"
    write(unit,'(a)') "    title = 'toy_case'"
    write(unit,'(a)') '/'
    write(unit,'(a)') '&imex_igw_settings imex_igw = .false. /'   ! required in every namelist
    close(unit)
    deallocate(a2, au, av, a3, au3, av3)
  end subroutine write_toy_case

  function dirname(path) result(dir)
    character(len=*), intent(in) :: path
    character(len=512) :: dir
    integer :: n
    n = index(path, '/', back=.true.)
    if (n > 0) then
      dir = path(1:n-1)
    else
      dir = '.'
    endif
  end function dirname

  function resolve_path(dir, path) result(out)
    character(len=*), intent(in) :: dir, path
    character(len=512) :: out
    if (len_trim(path) == 0) then
      out = ''
    elseif (path(1:1) == '/') then
      out = trim(path)
    else
      out = trim(dir)//'/'//trim(path)
    endif
  end function resolve_path

  subroutine nml_stop(ios, msg, group)
    ! After an optional group's read: absent (end of file, ios < 0) is fine;
    ! present but unreadable (ios > 0, e.g. a key the GPU does not know)
    ! stops, since the rest of the group would silently keep its defaults.
    integer, intent(in) :: ios
    character(len=*), intent(in) :: msg, group
    if (ios <= 0) return
    write(*,*) group, ': ', trim(iomsg_text(msg))
    error stop 'read_namelist: unreadable namelist group (see above)'
  end subroutine nml_stop

end module case_io
