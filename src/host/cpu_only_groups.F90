module cpu_only_groups
  ! The namelist groups of UCLA ROMS features that the GPU model does not
  ! have. Each present group is read with the CPU's key list (a misspelled or
  ! unknown key stops the run, naming the group, as on the CPU), and an "on"
  ! value stops the run naming the key. The other values are read and not
  ! used. An absent group is off.
  use kinds
  use nml_util, only: nml_stop, nml_off
  implicit none
  private
  public :: read_cpu_only_groups

contains

  subroutine read_cpu_only_groups(unit)
    integer, intent(in) :: unit
    integer :: ios
    character(len=512) :: msg

    ! &diagnostics_settings (diagnostics.F90)
    integer :: output_period_diag, nrpf_diag
    logical :: diag_avg, diag_uv, diag_trc
    namelist /diagnostics_settings/ output_period_diag, nrpf_diag, diag_avg, diag_uv, diag_trc
    ! &particles_settings (particles.F90)
    integer :: np, nrpf_particles, pmin
    real(rp) :: extra_space_fac, exchange_facx, exchange_facy, exchange_facc, output_period_particles, ppm3
    logical :: floats, full_seed
    namelist /particles_settings/ np, extra_space_fac, exchange_facx, exchange_facy, exchange_facc, &
         output_period_particles, nrpf_particles, ppm3, pmin, floats, full_seed
    ! &zslice_settings (zslice_output.F90)
    integer, parameter :: max_ndep = 20, max_nt_z = 10
    integer :: nrpf_zslice, ndep, nt_zslice, trc2zsc(max_nt_z)
    real(rp) :: output_period_zslice, vecdep(max_ndep)
    logical :: do_zslice, zslice_avg, wrt_T_zslice, wrt_U_zslice, wrt_V_zslice
    namelist /zslice_settings/ output_period_zslice, nrpf_zslice, ndep, vecdep, nt_zslice, trc2zsc, &
         zslice_avg, wrt_T_zslice, wrt_U_zslice, wrt_V_zslice, do_zslice
    ! &pipe_frc_settings (pipe_frc.F90)
    integer :: npip
    logical :: pipe_source, p_analytical
    namelist /pipe_frc_settings/ pipe_source, p_analytical, npip
    ! &nhmg_settings (nhmg_settings_mod.F90)
    logical :: nhmg
    namelist /nhmg_settings/ nhmg
    ! &frc_output_settings (frc_output.F90)
    integer :: nrpf_frc
    real(rp) :: output_period_frc
    logical :: wrt_frc, wrt_frc_avg
    namelist /frc_output_settings/ output_period_frc, nrpf_frc, wrt_frc, wrt_frc_avg
    ! &surf_flx_output_settings (surf_flux.F90)
    integer :: nrpf_sflx
    real(rp) :: output_period_sflx
    logical :: wrt_smflx, wrt_stflx, wrt_swflx, sflx_avg, wrt_rstflx
    namelist /surf_flx_output_settings/ output_period_sflx, nrpf_sflx, wrt_smflx, wrt_stflx, wrt_swflx, &
         sflx_avg, wrt_rstflx
    ! &stdout_diag_settings (diag_mod.F90): the format of the stdout diagnostics only
    logical :: code_check_mode
    namelist /stdout_diag_settings/ code_check_mode

    diag_uv = .false.; diag_trc = .false.
    rewind(unit); read(unit, nml=diagnostics_settings, iostat=ios, iomsg=msg)
    call nml_stop(ios, msg, 'DIAGNOSTICS_SETTINGS')
    call nml_off('DIAGNOSTICS_SETTINGS', 'diag_uv', diag_uv, 'momentum budget diagnostics')
    call nml_off('DIAGNOSTICS_SETTINGS', 'diag_trc', diag_trc, 'tracer budget diagnostics')

    floats = .false.
    rewind(unit); read(unit, nml=particles_settings, iostat=ios, iomsg=msg)
    call nml_stop(ios, msg, 'PARTICLES_SETTINGS')
    call nml_off('PARTICLES_SETTINGS', 'floats', floats, 'particles (floats)')

    do_zslice = .false.
    rewind(unit); read(unit, nml=zslice_settings, iostat=ios, iomsg=msg)
    call nml_stop(ios, msg, 'ZSLICE_SETTINGS')
    call nml_off('ZSLICE_SETTINGS', 'do_zslice', do_zslice, 'z-slice output')

    pipe_source = .false.
    rewind(unit); read(unit, nml=pipe_frc_settings, iostat=ios, iomsg=msg)
    call nml_stop(ios, msg, 'PIPE_FRC_SETTINGS')
    call nml_off('PIPE_FRC_SETTINGS', 'pipe_source', pipe_source, 'pipe (point source) forcing')

    nhmg = .false.
    rewind(unit); read(unit, nml=nhmg_settings, iostat=ios, iomsg=msg)
    call nml_stop(ios, msg, 'NHMG_SETTINGS')
    call nml_off('NHMG_SETTINGS', 'nhmg', nhmg, 'the non-hydrostatic solver (NHMG)')

    wrt_frc = .false.
    rewind(unit); read(unit, nml=frc_output_settings, iostat=ios, iomsg=msg)
    call nml_stop(ios, msg, 'FRC_OUTPUT_SETTINGS')
    call nml_off('FRC_OUTPUT_SETTINGS', 'wrt_frc', wrt_frc, 'forcing output')

    wrt_smflx = .false.; wrt_stflx = .false.; wrt_swflx = .false.; wrt_rstflx = .false.
    rewind(unit); read(unit, nml=surf_flx_output_settings, iostat=ios, iomsg=msg)
    call nml_stop(ios, msg, 'SURF_FLX_OUTPUT_SETTINGS')
    call nml_off('SURF_FLX_OUTPUT_SETTINGS', 'wrt_smflx', wrt_smflx, 'surface momentum flux output')
    call nml_off('SURF_FLX_OUTPUT_SETTINGS', 'wrt_stflx', wrt_stflx, 'surface tracer flux output')
    call nml_off('SURF_FLX_OUTPUT_SETTINGS', 'wrt_rstflx', wrt_rstflx, 'surface restoring flux output')
    call nml_off('SURF_FLX_OUTPUT_SETTINGS', 'wrt_swflx', wrt_swflx, 'surface water flux (P-E) output')

    rewind(unit); read(unit, nml=stdout_diag_settings, iostat=ios, iomsg=msg)
    call nml_stop(ios, msg, 'STDOUT_DIAG_SETTINGS')
  end subroutine read_cpu_only_groups

end module cpu_only_groups
