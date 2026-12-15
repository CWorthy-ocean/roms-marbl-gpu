module tracer_adv_codes
  ! Tracer advection scheme codes of the two tracer blocks (ts: temperature and salinity; bgc: every passive tracer,
  ! MARBL, generic and CDR_LITE). tracer_adv_nml resolves them from &tracer_advection_settings and is the only
  ! writer; the device modules, compiled before it, read them here. The codes are the CPU's SCHEME_* and VSCHEME_*
  ! (the GPU has no VSCHEME_SPLINE). Vertical: U3 = thickness-aware C4 predictor with U3 corrector, C4 =
  ! thickness-aware C4 in both steps.
  use kinds
  implicit none
  private
  public :: SCHEME_DEFAULT, SCHEME_MPDATA, SCHEME_HSIMT, VSCHEME_U3, VSCHEME_C4
  public :: ts_scheme, bgc_scheme, ts_vscheme, bgc_vscheme
  public :: vert_centered

  integer(ip), parameter :: SCHEME_DEFAULT = 0, SCHEME_MPDATA = 1, SCHEME_HSIMT = 2
  integer(ip), parameter :: VSCHEME_U3 = 0, VSCHEME_C4 = 1

  ! Resolved horizontal (SCHEME_*) and vertical (VSCHEME_*) scheme of each block
  integer(ip), save :: ts_scheme = SCHEME_DEFAULT, bgc_scheme = SCHEME_DEFAULT
  integer(ip), save :: ts_vscheme = VSCHEME_U3, bgc_vscheme = VSCHEME_U3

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

end module tracer_adv_codes
