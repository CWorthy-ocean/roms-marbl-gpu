module tracer_adv_codes
  ! Tracer advection scheme codes of the two tracer blocks (ts: temperature and salinity; bgc: every passive tracer,
  ! MARBL, generic and CDR_LITE). tracer_adv_nml resolves them from &tracer_advection_settings and is the only
  ! writer; the device modules, compiled before it, read them here. The codes are the CPU's SCHEME_* and VSCHEME_*
  ! (the GPU has no VSCHEME_SPLINE). Vertical: U3 = thickness-aware C4 predictor with U3 corrector, C4 =
  ! thickness-aware C4 in both steps. Horizontal: UP3 (default) or HSIMT, which advects vertically as well.
  use kinds
  implicit none
  private
  public :: SCHEME_DEFAULT, SCHEME_MPDATA, SCHEME_HSIMT, VSCHEME_U3, VSCHEME_C4
  public :: ts_scheme, bgc_scheme, ts_vscheme, bgc_vscheme
  public :: posdef_on, posdef_rep_on
  public :: vert_centered, horiz_hsimt

  integer(ip), parameter :: SCHEME_DEFAULT = 0, SCHEME_MPDATA = 1, SCHEME_HSIMT = 2
  integer(ip), parameter :: VSCHEME_U3 = 0, VSCHEME_C4 = 1

  ! Resolved horizontal (SCHEME_*) and vertical (VSCHEME_*) scheme of each block
  integer(ip), save :: ts_scheme = SCHEME_DEFAULT, bgc_scheme = SCHEME_DEFAULT
  integer(ip), save :: ts_vscheme = VSCHEME_U3, bgc_vscheme = VSCHEME_U3
  ! bgc_posdef_limit (the positivity-only limiter of every passive tracer; T and S are never limited) and
  ! posdef_report (its daily report)
  logical, save :: posdef_on = .false., posdef_rep_on = .false.

contains

  logical function vert_centered(vcode)
    ! The corrector's vertical stencil for a VSCHEME_* code: centred (C4) or upstream-biased (U3). The one place that
    ! maps a vertical scheme to a stencil; an unknown code stops.
    integer(ip), intent(in) :: vcode
    select case (vcode)
    case (VSCHEME_C4)
      vert_centered = .true.
    case (VSCHEME_U3)
      vert_centered = .false.
    case default
      vert_centered = .false.
      error stop 'tracer_adv_codes: unknown vertical scheme code'
    end select
  end function vert_centered

  logical function horiz_hsimt(hcode)
    ! Whether a block's corrector advects with HSIMT (horizontal and vertical, from t(n)) instead of the default
    ! UP3 + U3/C4 path. The one place that maps a horizontal scheme to a corrector; step3d_t calls it for each
    ! block once per step and passes the passive block's answer to passive_corrector, and case_io calls it once at
    ! start-up (hsimt_init). MPDATA is not on the GPU (tracer_adv_nml stops on it); an unknown code stops.
    integer(ip), intent(in) :: hcode
    select case (hcode)
    case (SCHEME_HSIMT)
      horiz_hsimt = .true.
    case (SCHEME_DEFAULT)
      horiz_hsimt = .false.
    case default
      horiz_hsimt = .false.
      error stop 'tracer_adv_codes: horizontal scheme code not implemented'
    end select
  end function horiz_hsimt

end module tracer_adv_codes
