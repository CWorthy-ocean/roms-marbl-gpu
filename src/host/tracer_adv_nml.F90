module tracer_adv_nml
  ! The optional namelist group &tracer_advection_settings of ucla-roms (tracer_adv_mod.F90: read_nml_tracer_adv,
  ! init_tracer_adv with resolve_block, describe): the same 8 keys, defaults, value
  ! parsing (any case) and start-up checks, so one namelist runs on both models. An absent group keeps the defaults.
  !
  ! The CPU resolves the two blocks into per-tracer arrays (scheme, vscheme, posdef_limit). Within a block they are
  ! uniform, so the GPU keeps one scheme code and one vertical code per block (ts = active: temperature and
  ! salinity; bgc = passive: every other tracer, MARBL, generic and CDR_LITE) as a deliberate simplification.
  !
  ! HSIMT (hsimt_mod), MPDATA (mpdata_mod; mpdata_iters and mpdata_plain go to tracer_adv_codes) and the positivity
  ! limiter with its daily report (passive_limit_mod; the flags posdef_on and posdef_rep_on of tracer_adv_codes)
  ! run. active_horizontal = 'mpdata' is stopped by resolve_block, on both models. The GPU has no parabolic splines,
  ! so a 'spline' vertical scheme stops for good.
  ! ucla-roms also stops hsimt, mpdata and passive_posdef_limit with adv_isoneutral, diag_trc and do_upscale: the
  ! GPU stops on adv_isoneutral and diag_trc already (case_io read_numerics_settings, cpu_only_groups), so only
  ! do_upscale is checked here (HSIMT with upscaling stops). The CPU also stops passive_posdef_limit and
  ! passive_horizontal = 'mpdata' with CDR_LITE tracers (nt_cdr_oae + nt_cdr_dor > 0): the same check, same text.
  use kinds
  use nml_util, only: nml_stop, nml_not_gpu
  use tracer_adv_codes, only: SCHEME_DEFAULT, SCHEME_MPDATA, SCHEME_HSIMT, VSCHEME_U3, VSCHEME_C4, &
                              ts_scheme, bgc_scheme, ts_vscheme, bgc_vscheme, posdef_on, posdef_rep_on, &
                              mpdata_npass, mpdata_plain_on, horiz_mpdata
  use comm_mod, only: comm_rank
  implicit none
  private
  public :: read_tracer_adv_namelist
  ! The scheme codes and the resolved scheme of each block live in tracer_adv_codes (this module is their only
  ! writer).

  character(len=*), parameter :: group = 'TRACER_ADVECTION_SETTINGS'

  ! Namelist keys, with the CPU's defaults
  character(len=16) :: active_horizontal = 'u3'
  character(len=16) :: active_vertical = 'default'
  character(len=16) :: passive_horizontal = 'u3'
  character(len=16) :: passive_vertical = 'default'
  logical           :: passive_posdef_limit = .false.
  integer(ip)       :: mpdata_iters = 1
  logical           :: mpdata_plain = .false.
  logical           :: posdef_report = .false.
  namelist /tracer_advection_settings/ active_horizontal, active_vertical, passive_horizontal, passive_vertical, &
       passive_posdef_limit, mpdata_iters, mpdata_plain, posdef_report

  ! parabolic_splines of &numerics_settings: the GPU stops on .true. at the read of that group (case_io)
  logical, parameter :: parabolic_splines = .false.

contains

  subroutine read_tracer_adv_namelist(unit, do_upscale, nt_cdr_lite)
    ! Read the group (absent = defaults), resolve the blocks, run the CPU's start-up checks (init_tracer_adv), hand the
    ! settings to the device modules, and print the CPU's description when the group changes anything.
    ! do_upscale: &upscale_settings, read before. nt_cdr_lite: nt_cdr_oae + nt_cdr_dor of &param_settings.
    integer, intent(in) :: unit
    logical, intent(in) :: do_upscale
    integer(ip), intent(in) :: nt_cdr_lite
    integer :: ios
    character(len=512) :: msg
    logical :: changed

    rewind(unit)
    read(unit, nml=tracer_advection_settings, iostat=ios, iomsg=msg)
    call nml_stop(ios, msg, group)

    call resolve_block('active', active_horizontal, active_vertical, ts_scheme, ts_vscheme)
    call resolve_block('passive', passive_horizontal, passive_vertical, bgc_scheme, bgc_vscheme)
    if (mpdata_iters < 1) call fail('mpdata_iters must be >= 1')
    ! The limiter and MPDATA need non-negative fields; the CDR_LITE tracers are signed anomalies that must move
    ! exactly like DIC
    if (nt_cdr_lite > 0 .and. (passive_posdef_limit .or. bgc_scheme == SCHEME_MPDATA)) &
         call fail("passive_posdef_limit and passive_horizontal = 'mpdata' need non-negative tracers, and the "// &
         'CDR_LITE tracers (nt_cdr_oae, nt_cdr_dor in PARAM_SETTINGS) are signed anomalies; '// &
         "use 'u3' or 'hsimt' without the limiter, or run without CDR_LITE tracers")
    if (ts_scheme /= SCHEME_DEFAULT .or. bgc_scheme /= SCHEME_DEFAULT .or. passive_posdef_limit) then
      ! The split corrector skips the code paths of these switches (adv_isoneutral and diag_trc stop the GPU already)
      if (do_upscale) call fail('hsimt, mpdata and passive_posdef_limit do not work with adv_isoneutral '// &
           '(NUMERICS_SETTINGS), diag_trc (DIAGNOSTICS_SETTINGS) or do_upscale (UPSCALE_SETTINGS); '// &
           "use 'u3' and passive_posdef_limit = .false. or switch those off")
    endif
    if (posdef_report .and. .not. passive_posdef_limit) &
         call fail('posdef_report needs passive_posdef_limit = .true.')

    posdef_on = passive_posdef_limit
    mpdata_npass = mpdata_iters
    mpdata_plain_on = mpdata_plain
    posdef_rep_on = posdef_report

    changed = ts_scheme /= SCHEME_DEFAULT .or. bgc_scheme /= SCHEME_DEFAULT .or. ts_vscheme /= VSCHEME_U3 .or. &
              bgc_vscheme /= VSCHEME_U3 .or. passive_posdef_limit .or. posdef_report
    if (changed .and. comm_rank() == 0) call describe_settings()
  end subroutine read_tracer_adv_namelist

  subroutine fail(text)
    ! The CPU's raise_global message, as a stop
    character(len=*), intent(in) :: text
    write(*,'(4a)') 'ERROR: ', group, ': ', text
    error stop 'read_namelist: tracer_advection_settings (see above)'
  end subroutine fail

  subroutine resolve_block(block, hkey, vkey, hcode, vcode)
    ! The CPU's resolve_block: one block's two keys into its scheme and vertical scheme codes
    character(len=*), intent(in) :: block, hkey, vkey
    integer(ip), intent(out) :: hcode, vcode
    character(len=:), allocatable :: h, v, allowed

    h = trim(adjustl(lowcase(hkey)))
    v = trim(adjustl(lowcase(vkey)))
    allowed = "'u3', 'hsimt', 'mpdata'"
    if (block == 'active') allowed = "'u3', 'hsimt'"
    hcode = SCHEME_DEFAULT
    vcode = VSCHEME_U3

    select case (h)
    case ('u3')
    case ('hsimt')
      hcode = SCHEME_HSIMT
    case ('mpdata')
      if (block == 'active') call fail("active_horizontal = 'mpdata' is not supported: MPDATA is for "// &
           'non-negative fields '// &
           'and falls back to first-order upwind where a field is zero or negative, as '// &
           "temperature in degC can be; use 'u3' or 'hsimt' ('mpdata' is for passive_horizontal)")
      hcode = SCHEME_MPDATA
    case default
      call fail(block//"_horizontal = '"//trim(hkey)//"' is not one of "//allowed)
    end select

    select case (v)
    case ('default')
    case ('u3', 'c4')
      if (parabolic_splines) call fail(block//"_vertical = '"//v//"' conflicts with parabolic_splines = .true. "// &
           '(NUMERICS_SETTINGS); set parabolic_splines = .false. and choose the vertical '// &
           "scheme of each block here ('spline' for splines)")
      if (v == 'c4') vcode = VSCHEME_C4
    case ('spline')
      call nml_not_gpu(group, block//'_vertical', "'spline'", &
           'parabolic splines are UCLA ROMS only; the GPU has thickness-aware C4 / U3')
    case default
      call fail(block//"_vertical = '"//trim(vkey)//"' is not one of 'default', 'u3', 'c4', 'spline'")
    end select

    if (hcode /= SCHEME_DEFAULT .and. v /= 'default') &
         call fail(block//"_horizontal = '"//h//"' advects vertically as well; leave "//block//"_vertical = 'default'")
  end subroutine resolve_block

  subroutine describe_settings()
    ! The CPU's start-up description (init_tracer_adv), rank 0
    write(*,'(/1x,A)') 'Tracer advection (TRACER_ADVECTION_SETTINGS):'
    write(*,'(3x,A,A)') 'active tracers (temperature, salinity): ', describe(ts_scheme, ts_vscheme)
    write(*,'(3x,A,A)') 'passive tracers (dye, CDR_LITE, MARBL): ', describe(bgc_scheme, bgc_vscheme)
    if (passive_posdef_limit) then
      write(*,'(3x,A)') 'passive tracers: positivity limiter on the advection '// &
           'and lateral diffusion (tnu2, sponge) fluxes'
      if (posdef_report) write(*,'(3x,A)') 'positivity limiter: daily report (posdef_report)'
    endif
    if (horiz_mpdata(bgc_scheme)) then
      if (mpdata_plain) then
        write(*,'(3x,A,I0,A)') 'MPDATA: plain (no third-order terms, no beta-ratio limiter), ', &
             mpdata_iters, ' antidiffusive pass(es)'
      else
        write(*,'(3x,A,I0,A)') 'MPDATA: third-order terms and beta-ratio limiter, ', &
             mpdata_iters, ' antidiffusive pass(es)'
      endif
    endif
  end subroutine describe_settings

  function describe(hcode, vcode) result(s)
    ! The CPU's describe: a block's advection
    integer(ip), intent(in) :: hcode, vcode
    character(len=:), allocatable :: s
    select case (hcode)
    case (SCHEME_HSIMT)
      s = 'HSIMT, horizontal and vertical'
    case (SCHEME_MPDATA)
      s = 'MPDATA, horizontal and vertical'
    case default
      s = 'third-order upstream horizontally; vertically '
      if (vcode == VSCHEME_C4) then
        s = s//'thickness-aware C4 (predictor and corrector)'
      else
        s = s//'thickness-aware C4 predictor, U3 corrector'
      endif
    end select
  end function describe

  function lowcase(s) result(u)
    character(len=*), intent(in) :: s
    character(len=len(s)) :: u
    integer :: i, c
    u = s
    do i = 1, len(s)
      c = iachar(s(i:i))
      if (c >= iachar('A') .and. c <= iachar('Z')) u(i:i) = achar(c + 32)
    enddo
  end function lowcase

end module tracer_adv_nml
