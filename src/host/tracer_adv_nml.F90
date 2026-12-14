module tracer_adv_nml
  ! The optional namelist group &tracer_advection_settings of ucla-roms (tracer_adv_mod.F90: read_nml_tracer_adv,
  ! init_tracer_adv with resolve_block, init_posdef_output_3d, describe): the same 13 keys, defaults, value parsing
  ! (any case) and start-up checks, so one namelist runs on both models. An absent group keeps the defaults.
  !
  ! The CPU resolves the two blocks into per-tracer arrays (scheme, vscheme, posdef_limit). Within a block they are
  ! uniform, so the GPU keeps one scheme code and one vertical code per block (ts: temperature and salinity; bgc:
  ! every passive tracer, MARBL, generic and CDR_LITE) as a deliberate simplification.
  !
  ! The schemes are not implemented yet: every non-default setting stops at start-up (not_implemented_yet), one
  ! statement per key. The GPU has no parabolic splines, so a 'spline' vertical scheme stops for good.
  ! ucla-roms also stops hsimt, mpdata and bgc_posdef_limit with adv_isoneutral and diag_trc: the GPU stops on both
  ! already (case_io read_numerics_settings, cpu_only_groups), so only do_upscale is checked here.
  use kinds
  use nml_util, only: nml_stop, nml_not_gpu
  use comm_mod, only: comm_rank
  implicit none
  private
  public :: read_tracer_adv_namelist, init_posdef_output_tracers
  public :: ts_scheme, ts_vscheme, bgc_scheme, bgc_vscheme
  public :: bgc_posdef_limit, mpdata_iters, mpdata_plain, posdef_report, posdef_output_3d, wimp_output_3d
  public :: output_period_posdef, nrpf_posdef, posdef_out_sel, npd
  public :: SCHEME_DEFAULT, SCHEME_MPDATA, SCHEME_HSIMT, VSCHEME_U3, VSCHEME_C4

  ! Scheme codes (the CPU's SCHEME_* and VSCHEME_*; the GPU has no VSCHEME_SPLINE)
  integer(ip), parameter :: SCHEME_DEFAULT = 0, SCHEME_MPDATA = 1, SCHEME_HSIMT = 2
  integer(ip), parameter :: VSCHEME_U3 = 0, VSCHEME_C4 = 1

  integer, parameter :: max_listed = 200
  character(len=*), parameter :: group = 'TRACER_ADVECTION_SETTINGS'

  ! Namelist keys, with the CPU's defaults
  character(len=16) :: ts_horizontal = 'u3'
  character(len=16) :: ts_vertical = 'default'
  character(len=16) :: bgc_horizontal = 'u3'
  character(len=16) :: bgc_vertical = 'default'
  logical           :: bgc_posdef_limit = .false.
  integer(ip)       :: mpdata_iters = 1
  logical           :: mpdata_plain = .false.
  logical           :: posdef_report = .false.
  logical           :: posdef_output_3d = .false.
  real(rp)          :: output_period_posdef = 86400.0_rp
  integer(ip)       :: nrpf_posdef = 30
  character(len=32) :: posdef_output_tracers(max_listed) = ''
  logical           :: wimp_output_3d = .false.
  namelist /tracer_advection_settings/ ts_horizontal, ts_vertical, bgc_horizontal, bgc_vertical, bgc_posdef_limit, &
       mpdata_iters, mpdata_plain, posdef_report, posdef_output_3d, output_period_posdef, nrpf_posdef, &
       posdef_output_tracers, wimp_output_3d

  ! Resolved settings that later stages read: the horizontal scheme (SCHEME_*) and the vertical scheme (VSCHEME_*)
  ! of the temperature-salinity block and of the BGC and passive block
  integer(ip) :: ts_scheme = SCHEME_DEFAULT, ts_vscheme = VSCHEME_U3
  integer(ip) :: bgc_scheme = SCHEME_DEFAULT, bgc_vscheme = VSCHEME_U3
  ! posdef_output_3d: output tracers, as flags over the passive tracers 1:ntp, and their number
  logical, allocatable :: posdef_out_sel(:)
  integer(ip) :: npd = 0

  ! parabolic_splines of &numerics_settings: the GPU stops on .true. at the read of that group (case_io)
  logical, parameter :: parabolic_splines = .false.

contains

  subroutine read_tracer_adv_namelist(unit, do_upscale)
    ! Read the group (absent = defaults), resolve the blocks, run the CPU's start-up checks (init_tracer_adv), stop on
    ! what the GPU does not implement yet, and print the CPU's description when the group changes anything.
    ! do_upscale: &upscale_settings, read before.
    integer, intent(in) :: unit
    logical, intent(in) :: do_upscale
    integer :: ios
    character(len=512) :: msg
    logical :: changed

    rewind(unit)
    read(unit, nml=tracer_advection_settings, iostat=ios, iomsg=msg)
    call nml_stop(ios, msg, group)

    call resolve_block('ts', ts_horizontal, ts_vertical, ts_scheme, ts_vscheme)
    call resolve_block('bgc', bgc_horizontal, bgc_vertical, bgc_scheme, bgc_vscheme)
    if (mpdata_iters < 1) call fail('mpdata_iters must be >= 1')
    if (ts_scheme /= SCHEME_DEFAULT .or. bgc_scheme /= SCHEME_DEFAULT .or. bgc_posdef_limit) then
      ! The split corrector skips the code paths of these switches (adv_isoneutral and diag_trc stop the GPU already)
      if (do_upscale) call fail('hsimt, mpdata and bgc_posdef_limit do not work with adv_isoneutral '// &
           '(NUMERICS_SETTINGS), diag_trc (DIAGNOSTICS_SETTINGS) or do_upscale (UPSCALE_SETTINGS); '// &
           "use 'u3' and bgc_posdef_limit = .false. or switch those off")
    endif
    if ((posdef_report .or. posdef_output_3d) .and. .not. bgc_posdef_limit) &
         call fail('posdef_report and posdef_output_3d need bgc_posdef_limit = .true.')
    if (output_period_posdef <= 0.0_rp .or. nrpf_posdef < 1) &
         call fail('output_period_posdef must be > 0 and nrpf_posdef >= 1')

    call not_implemented_yet()

    changed = ts_scheme /= SCHEME_DEFAULT .or. bgc_scheme /= SCHEME_DEFAULT .or. ts_vscheme /= VSCHEME_U3 .or. &
              bgc_vscheme /= VSCHEME_U3 .or. bgc_posdef_limit .or. posdef_report .or. posdef_output_3d .or. wimp_output_3d
    if (changed .and. comm_rank() == 0) call describe_settings()
  end subroutine read_tracer_adv_namelist

  subroutine not_implemented_yet()
    ! Settings whose scheme is not on the GPU yet. One statement per key; a later stage removes its own.
    call yet('ts_horizontal', ts_scheme /= SCHEME_DEFAULT, "'"//trim(ts_horizontal)//"'")
    call yet('bgc_horizontal', bgc_scheme /= SCHEME_DEFAULT, "'"//trim(bgc_horizontal)//"'")
    call yet('ts_vertical', ts_vscheme /= VSCHEME_U3, "'"//trim(ts_vertical)//"'")
    call yet('bgc_vertical', bgc_vscheme /= VSCHEME_U3, "'"//trim(bgc_vertical)//"'")
    call yet('bgc_posdef_limit', bgc_posdef_limit, '.true.')
    call yet('posdef_report', posdef_report, '.true.')
    call yet('posdef_output_3d', posdef_output_3d, '.true.')
    call yet('wimp_output_3d', wimp_output_3d, '.true.')
  end subroutine not_implemented_yet

  subroutine yet(key, on, value)
    character(len=*), intent(in) :: key, value
    logical, intent(in) :: on
    if (on) call nml_not_gpu(group, key, trim(value), 'not implemented on the GPU model yet')
  end subroutine yet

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
    if (block == 'ts') allowed = "'u3', 'hsimt'"
    hcode = SCHEME_DEFAULT
    vcode = VSCHEME_U3

    select case (h)
    case ('u3')
    case ('hsimt')
      hcode = SCHEME_HSIMT
    case ('mpdata')
      if (block == 'ts') call fail("ts_horizontal = 'mpdata' is not supported: MPDATA is for non-negative fields "// &
           'and falls back to first-order upwind where a field is zero or negative, as '// &
           "temperature in degC can be; use 'u3' or 'hsimt' ('mpdata' is for bgc_horizontal)")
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
    write(*,'(3x,A,A)') 'temperature, salinity: ', describe(ts_scheme, ts_vscheme)
    write(*,'(3x,A,A)') 'BGC and passive tracers: ', describe(bgc_scheme, bgc_vscheme)
    if (bgc_posdef_limit) then
      write(*,'(3x,A)') 'BGC and passive tracers: positivity limiter on the advection '// &
           'and lateral diffusion (tnu2, sponge) fluxes'
      if (posdef_report) write(*,'(3x,A)') 'positivity limiter: daily report (posdef_report)'
    endif
    if (wimp_output_3d) write(*,'(3x,A,F10.1,A)') 'implicit share of the vertical transport: '// &
         '3-D output (wimp_output_3d), every ', output_period_posdef, ' s'
    if (bgc_scheme == SCHEME_MPDATA) then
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

  subroutine init_posdef_output_tracers(names)
    ! The CPU's init_posdef_output_3d: the tracers of the <root>_posdef output, as flags posdef_out_sel over the
    ! passive tracers (names(1:ntp), MARBL, generic and CDR_LITE, all limited with bgc_posdef_limit). Default list:
    ! the autotroph pools and NO3, NH4, PO4, Fe, SiO3. temp and salt are never limited. Needs the tracer list final.
    character(len=*), intent(in) :: names(:)
    character(len=4), parameter :: nutr(5) = [character(len=4) :: 'no3', 'nh4', 'po4', 'fe', 'sio3']
    integer :: itrc, n, nt
    logical :: found

    nt = size(names)
    allocate(posdef_out_sel(nt))
    posdef_out_sel = .false.
    npd = 0
    if (.not. posdef_output_3d) return
    if (all(len_trim(posdef_output_tracers) == 0)) then
      do itrc = 1, nt
        posdef_out_sel(itrc) = is_autotroph_pool(names, itrc) .or. any(lowcase(trim(names(itrc))) == nutr)
      enddo
    else
      do n = 1, max_listed
        if (len_trim(posdef_output_tracers(n)) == 0) cycle
        found = .false.
        do itrc = 1, nt
          if (lowcase(trim(posdef_output_tracers(n))) /= lowcase(trim(names(itrc)))) cycle
          found = .true.
          posdef_out_sel(itrc) = .true.
        enddo
        if (.not. found) then
          if (any(lowcase(trim(posdef_output_tracers(n))) == [character(len=4) :: 'temp', 'salt'])) &
               call fail("posdef_output_tracers: '"//trim(posdef_output_tracers(n))// &
               "' is not limited (temperature and salinity never are)")
          call fail("unknown tracer '"//trim(posdef_output_tracers(n))//"' in posdef_output_tracers")
        endif
      enddo
    endif
    npd = count(posdef_out_sel)
    if (npd == 0) call fail('posdef_output_3d is on but none of its tracers is limited')
    if (comm_rank() == 0) write(*,'(3x,A,I0,A,F10.1,A)') 'positivity limiter: 3-D output of ', npd, &
         ' tracers (posdef_output_3d), every ', output_period_posdef, ' s'
  end subroutine init_posdef_output_tracers

  logical function is_autotroph_pool(names, itrc)
    ! The CPU's is_autotroph_pool: MARBL names the pools of autotroph type <p> <p>C, <p>Chl, <p>Fe, <p>P, <p>Si and
    ! <p>CaCO3, and every type has Chl: tracer itrc is a pool if it is <p><pool> and a tracer <p>Chl exists.
    character(len=*), intent(in) :: names(:)
    integer, intent(in) :: itrc
    character(len=5), parameter :: pool(6) = [character(len=5) :: 'c', 'chl', 'fe', 'p', 'si', 'caco3']
    character(len=:), allocatable :: name
    integer :: ichl, l, p

    is_autotroph_pool = .false.
    name = lowcase(trim(names(itrc)))
    do ichl = 1, size(names)
      l = len_trim(names(ichl))
      if (l <= 3) cycle
      if (lowcase(names(ichl)(l-2:l)) /= 'chl') cycle
      do p = 1, size(pool)
        if (name == lowcase(names(ichl)(1:l-3))//trim(pool(p))) is_autotroph_pool = .true.
      enddo
    enddo
  end function is_autotroph_pool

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
