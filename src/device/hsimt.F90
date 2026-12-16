#include "mem_attr.inc"
module hsimt_mod
  ! HSIMT tracer advection (Wu and Zhu 2010; Rutgers step3d_t) of ucla-roms #568: hsimt_hflux, hsimt_vflux and
  ! prepare_schemes_step of tracer_adv_schemes_mod, with the same constants, operand order and branches. HSIMT is a
  ! forward-in-time scheme with Courant-number terms, so the corrector evaluates it from the concentration at n,
  ! t(nstp) (not the predictor slot nrhs that the default corrector reads), with the corrector transports FlxU, FlxV
  ! and the explicit vertical transport We. The implicit part Wi of the vertical transport is left to the implicit
  ! solve of step3d_t, as for every other tracer, so an HSIMT block replaces the explicit vertical flux of the
  ! corrector as well. On entry to the corrector t(nnew) holds Hz(n)*t(n) plus sources; the flux divergence
  !   dt*pm*pn*(FX(i+1) - FX(i) + FE(j+1) - FE(j) + FC(k) - FC(k-1))
  ! is subtracted from it in one expression (finish_batch of the CPU).
  !
  ! The Courant numbers use the thickness left by the explicit transport only,
  !   hzx = Hz + dt*pm*pn*(Wi(k) - Wi(k-1)),   ohz = 1/hzx
  ! (Hz of the corrector is that of n+1 and also contains the Wi divergence; hsimt_prepare, once per step). The CPU
  ! divides by hzx without a guard; here ohz = 1/max(hzx, HZX_MIN), which is the same wherever hzx > HZX_MIN (all
  ! wet points) and keeps a land or halo cell with a zero thickness from producing Inf (and Inf*0 = NaN in the
  ! Courant number): a deliberate difference.
  !
  ! The face fluxes are functions of the tracer values around the face, so the T/S kernel (cor_tracers_hsimt) and the
  ! passive-tracer kernel (passive_column_mod) share them. Domain edges (never true across a periodic seam): at a
  ! western edge no face i = 0 is computed (its slope and Courant factor are zero), and the mask of the limited
  ! correction is taken at ii = max(i-2, 0); likewise east (ii = min(i+1, nx+1)), south and north. River faces:
  ! the CPU overwrites the flux of a river face; here the face carries no flux (umask = 0, as the default scheme's)
  ! and rivers_ts / rivers_tp add the river flux afterwards. No halo exchange: t(nstp), FlxU, FlxV, We, Wi, Hz and the
  ! masks are valid in a halo of 2 at the corrector (the default scheme's stencils need the same width).
  use kinds
  use decomp_mod, only: decomp
  use gpu_state
  use time_state, only: nt
  use formulas, only: apply_mask
  implicit none
  private

  public :: hsimt_init, hsimt_prepare, cor_tracers_hsimt
  public :: hsimt_fx, hsimt_fy, hsimt_fz
  public :: ohz, hzx_tile

  real(rp), parameter :: eps1 = 1.0e-12_rp          ! Rutgers eps1
  real(rp), parameter :: cc1 = 0.25_rp              ! limiter coefficients
  real(rp), parameter :: cc2 = 0.5_rp
  real(rp), parameter :: cc3 = 1.0_rp / 12.0_rp
  real(rp), parameter :: HZX_MIN = 1.0e-30_rp       ! guard of ohz (see above)

  ! Inverse of the explicit-transport thickness hzx over the whole tile array; allocated once, only when a block
  ! uses HSIMT or MPDATA (hsimt_init). HSIMT reads ohz only. MPDATA (mpdata_mod) also divides by hzx and
  ! multiplies by it in its fluxes, so hzx_tile (= hzx) is kept as well, allocated only for MPDATA.
  real(rp), WORK_ATTR allocatable :: ohz(:,:,:)
  real(rp), WORK_ATTR allocatable :: hzx_tile(:,:,:)

contains

  subroutine hsimt_init(want_hzx)
    ! Allocate ohz (and hzx_tile when want_hzx, the MPDATA passive block) once (after alloc_state, when decomp is
    ! known); called only if a block uses HSIMT or MPDATA.
    logical, intent(in) :: want_hzx
    integer(ip) :: is, ie, js, je, nz
    if (allocated(ohz)) return
    is = decomp%is; ie = decomp%ie; js = decomp%js; je = decomp%je; nz = decomp%nz
    allocate(ohz(is:ie, js:je, nz))
    ohz = 1.0_rp
    if (want_hzx) then
      allocate(hzx_tile(is:ie, js:je, nz))
      hzx_tile = 1.0_rp
    endif
  end subroutine hsimt_init

  subroutine hsimt_prepare(dt_in)
    ! Once per step before the tracer corrector (prepare_schemes_step of the CPU): ohz (and hzx_tile for MPDATA)
    ! over the whole tile array (the CPU's range is the halo of 2, or the first ghost cell at a domain edge: a
    ! subset).
    real(rp), intent(in) :: dt_in
    integer(ip) :: i, j, k, nz, is, ie, js, je
    real(rp) :: dtl, hzx
    nz = decomp%nz
    is = decomp%is; ie = decomp%ie; js = decomp%js; je = decomp%je
    dtl = dt_in
#ifdef USE_CUDA
    !$cuf kernel do(3) <<<*,*>>>
#endif
    do k = 1, nz
      do j = js, je
        do i = is, ie
          hzx = Hz(i, j, k) + dtl * pm(i, j) * pn(i, j) * (Wi(i, j, k) - Wi(i, j, k - 1))
          ohz(i, j, k) = 1.0_rp / max(hzx, HZX_MIN)
        enddo
      enddo
    enddo
    if (allocated(hzx_tile)) call hzx_fill(dtl)
  end subroutine hsimt_prepare

  subroutine hzx_fill(dtl)
    ! hzx itself (MPDATA): the same expression as ohz's, unguarded as the CPU's
    real(rp), intent(in) :: dtl
    integer(ip) :: i, j, k, nz, is, ie, js, je
    nz = decomp%nz
    is = decomp%is; ie = decomp%ie; js = decomp%js; je = decomp%je
#ifdef USE_CUDA
    !$cuf kernel do(3) <<<*,*>>>
#endif
    do k = 1, nz
      do j = js, je
        do i = is, ie
          hzx_tile(i, j, k) = Hz(i, j, k) + dtl * pm(i, j) * pn(i, j) * (Wi(i, j, k) - Wi(i, j, k - 1))
        enddo
      enddo
    enddo
  end subroutine hzx_fill

  ! ---------------------------------------------------------------- limiter
  DEVICE_ATTR
  function hsimt_lim(g0, gn, ka0, kan, oka) result(c)
    ! The limited correction of a face value, 0.5*max(0, min(2, 2*r*rka, beta))*grad*Ka (the horizontal faces
    ! multiply it by the mask of the upwind cell; the vertical ones do not). g0, ka0: slope and Ka of the face;
    ! gn, kan: those of the face on its upwind side (i-1 for a flux >= 0, else i+1); oka = 1/Ka (0 for Ka <= eps1).
    real(rp), value :: g0, gn, ka0, kan, oka
    real(rp) :: c, r, rka, a1, b1, beta
    a1 =  cc1 * ka0 + cc2 - cc3 * oka
    b1 = -cc1 * ka0 + cc2 + cc3 * oka
    if (abs(g0) <= eps1) then
      r = 0.0_rp; rka = 0.0_rp
    else
      r = gn / g0
      rka = kan * oka
    endif
    beta = a1 + b1 * r
    c = 0.5_rp * max(0.0_rp, min(2.0_rp, 2.0_rp * r * rka, beta)) * g0 * ka0
  end function hsimt_lim

  DEVICE_ATTR
  function hsimt_inv(ka) result(oka)
    ! 1/Ka, guarded: 0 for Ka <= eps1
    real(rp), value :: ka
    real(rp) :: oka
    if (ka <= eps1) then
      oka = 0.0_rp
    else
      oka = 1.0_rp / max(ka, eps1)
    endif
  end function hsimt_inv

  ! ------------------------------------------------------ horizontal faces
  DEVICE_ATTR
  function hsimt_fx(i, j, k, tm2, tm1, t0, tp1, west, east, nx, dtl) result(fx)
    ! hsimt_hflux, FX of the u face i (between cells i-1 and i) at level k. tm2, tm1, t0, tp1: the tracer (time n)
    ! at i-2, i-1, i, i+1. west, east: edge codes of open_edge_codes (>= 1 on a physical edge).
    integer(ip), value :: i, j, k, west, east, nx
    real(rp), value :: tm2, tm1, t0, tp1, dtl
    real(rp) :: fx, cff1, g0, ka0, gn, kan, oka, cff, sw, flx
    integer(ip) :: ii
    logical :: wedge, eedge
    wedge = (west >= 1)
    eedge = (east >= 1)
    flx = FlxU(i, j, k)
    cff1 = 0.125_rp * (pm(i - 1, j) + pm(i, j)) * (pn(i - 1, j) + pn(i, j)) * dtl * (ohz(i - 1, j, k) + ohz(i, j, k))
    g0 = (t0 - tm1) * umask(i, j)
    ka0 = (1.0_rp - abs(flx * cff1)) * umask(i, j)
    oka = hsimt_inv(ka0)
    if (flx >= 0.0_rp) then
      gn = 0.0_rp; kan = 0.0_rp       ! face i-1 is not computed at a western edge (i = 1)
      if (.not. (wedge .and. i == 1)) then
        cff1 = 0.125_rp * (pm(i - 2, j) + pm(i - 1, j)) * (pn(i - 2, j) + pn(i - 1, j)) * dtl * &
               (ohz(i - 2, j, k) + ohz(i - 1, j, k))
        gn = (tm1 - tm2) * umask(i - 1, j)
        kan = (1.0_rp - abs(FlxU(i - 1, j, k) * cff1)) * umask(i - 1, j)
      endif
      ii = i - 2
      if (wedge) ii = max(ii, 0_ip)
      cff = hsimt_lim(g0, gn, ka0, kan, oka) * rmask(ii, j)
      sw = tm1 + cff
    else
      gn = 0.0_rp; kan = 0.0_rp       ! face i+1 is not computed at an eastern edge (i = nx+1)
      if (.not. (eedge .and. i == nx + 1)) then
        cff1 = 0.125_rp * (pm(i, j) + pm(i + 1, j)) * (pn(i, j) + pn(i + 1, j)) * dtl * &
               (ohz(i, j, k) + ohz(i + 1, j, k))
        gn = (tp1 - t0) * umask(i + 1, j)
        kan = (1.0_rp - abs(FlxU(i + 1, j, k) * cff1)) * umask(i + 1, j)
      endif
      ii = i + 1
      if (eedge) ii = min(ii, nx + 1_ip)
      cff = hsimt_lim(g0, gn, ka0, kan, oka) * rmask(ii, j)
      sw = t0 - cff
    endif
    fx = sw * flx
    ! a river face (umask = 0) carries no flux here; rivers_ts / rivers_tp add the river flux
    fx = apply_mask(fx, umask(i, j))
  end function hsimt_fx

  DEVICE_ATTR
  function hsimt_fy(i, j, k, tm2, tm1, t0, tp1, south, north, ny, dtl) result(fe)
    ! hsimt_hflux, FE of the v face j (between cells j-1 and j) at level k. tm2, tm1, t0, tp1: the tracer (time n)
    ! at j-2, j-1, j, j+1. As hsimt_fx, with pn before pm in the Courant factor as the CPU has it.
    integer(ip), value :: i, j, k, south, north, ny
    real(rp), value :: tm2, tm1, t0, tp1, dtl
    real(rp) :: fe, cff1, g0, ka0, gn, kan, oka, cff, sw, flx
    integer(ip) :: jj
    logical :: sedge, nedge
    sedge = (south >= 1)
    nedge = (north >= 1)
    flx = FlxV(i, j, k)
    cff1 = 0.125_rp * (pn(i, j) + pn(i, j - 1)) * (pm(i, j) + pm(i, j - 1)) * dtl * (ohz(i, j, k) + ohz(i, j - 1, k))
    g0 = (t0 - tm1) * vmask(i, j)
    ka0 = (1.0_rp - abs(flx * cff1)) * vmask(i, j)
    oka = hsimt_inv(ka0)
    if (flx >= 0.0_rp) then
      gn = 0.0_rp; kan = 0.0_rp       ! face j-1 is not computed at a southern edge (j = 1)
      if (.not. (sedge .and. j == 1)) then
        cff1 = 0.125_rp * (pn(i, j - 1) + pn(i, j - 2)) * (pm(i, j - 1) + pm(i, j - 2)) * dtl * &
               (ohz(i, j - 1, k) + ohz(i, j - 2, k))
        gn = (tm1 - tm2) * vmask(i, j - 1)
        kan = (1.0_rp - abs(FlxV(i, j - 1, k) * cff1)) * vmask(i, j - 1)
      endif
      jj = j - 2
      if (sedge) jj = max(jj, 0_ip)
      cff = hsimt_lim(g0, gn, ka0, kan, oka) * rmask(i, jj)
      sw = tm1 + cff
    else
      gn = 0.0_rp; kan = 0.0_rp       ! face j+1 is not computed at a northern edge (j = ny+1)
      if (.not. (nedge .and. j == ny + 1)) then
        cff1 = 0.125_rp * (pn(i, j + 1) + pn(i, j)) * (pm(i, j + 1) + pm(i, j)) * dtl * &
               (ohz(i, j + 1, k) + ohz(i, j, k))
        gn = (tp1 - t0) * vmask(i, j + 1)
        kan = (1.0_rp - abs(FlxV(i, j + 1, k) * cff1)) * vmask(i, j + 1)
      endif
      jj = j + 1
      if (nedge) jj = min(jj, ny + 1_ip)
      cff = hsimt_lim(g0, gn, ka0, kan, oka) * rmask(i, jj)
      sw = t0 - cff
    endif
    fe = sw * flx
    fe = apply_mask(fe, vmask(i, j))
  end function hsimt_fy

  ! ------------------------------------------------------- vertical faces
  DEVICE_ATTR
  function hsimt_ka_z(i, j, k, dtl) result(ka)
    ! KaZ(k) = 1 - |dt*pm*pn*We/dz| of the face between levels k and k+1 (k = 1..nz-1)
    integer(ip), value :: i, j, k
    real(rp), value :: dtl
    real(rp) :: ka, cff
    cff = pm(i, j) * pn(i, j) * dtl
    ka = 1.0_rp - abs(cff * We(i, j, k) / (z_r(i, j, k + 1) - z_r(i, j, k)))
  end function hsimt_ka_z

  DEVICE_ATTR
  function hsimt_fz(i, j, k, nz, tm1, t0, tp1, tp2, dtl) result(fz)
    ! hsimt_vflux, FC of the face between levels k and k+1, k = 1..nz-1 (the faces 0 and nz are zero: the caller
    ! does not call for them). tm1, t0, tp1, tp2: the tracer (time n) at levels k-1..k+2; tm1 is used only for
    ! k >= 2 and tp2 for k <= nz-2 (the caller may pass any finite value otherwise).
    integer(ip), value :: i, j, k, nz
    real(rp), value :: tm1, t0, tp1, tp2, dtl
    real(rp) :: fz, flx, g0, ka0, gn, kan, oka, cff, sw
    flx = We(i, j, k)
    if (k == 1 .and. flx >= 0.0_rp) then
      fz = flx * t0
    elseif (k == nz - 1 .and. flx < 0.0_rp) then
      fz = flx * tp1
    else
      ka0 = hsimt_ka_z(i, j, k, dtl)
      oka = hsimt_inv(ka0)
      g0 = tp1 - t0
      if (flx >= 0.0_rp) then
        gn = t0 - tm1
        kan = hsimt_ka_z(i, j, k - 1, dtl)
        cff = hsimt_lim(g0, gn, ka0, kan, oka)
        sw = t0 + cff
      else
        gn = tp2 - tp1
        kan = hsimt_ka_z(i, j, k + 1, dtl)
        cff = hsimt_lim(g0, gn, ka0, kan, oka)
        sw = tp1 - cff
      endif
      fz = flx * sw
    endif
  end function hsimt_fz

  ! ------------------------------------------------------------ T/S kernel
  subroutine cor_tracers_hsimt(ts, n_new, dt_in)
    ! The T/S corrector with HSIMT: t(nnew) -= dt*pm*pn*(FX(i+1) - FX(i) + FE(j+1) - FE(j) + FC(k) - FC(k-1)) for
    ! every tracer, the fluxes of t(ts) (= nstp, time n; the slot is never written here). One thread per cell and
    ! level; each thread forms its six face fluxes (the shared faces are formed by both neighbours).
    integer(ip), intent(in) :: ts, n_new
    real(rp), intent(in) :: dt_in
    integer(ip) :: i, j, k, itr, nx, ny, nz, ntr, tsl, nn, lim
    integer(ip) :: west, east, south, north
    real(rp) :: dtl, dtpp, t0, xm2, xm1, xp1, xp2, ym2, ym1, yp1, yp2
    real(rp) :: zm2, zm1, zp1, zp2, fzt, fzb

    nx = decomp%nx; ny = decomp%ny; nz = decomp%nz; ntr = nt
    tsl = ts; nn = n_new; dtl = dt_in
    ! edge codes: 0 interior, 1 physical edge (wall), 2 open-boundary edge (open_edge_codes)
    call open_edge_codes(west, east, south, north)
    lim = dry_lim(G_TRC)
#ifdef USE_CUDA
    !$cuf kernel do(3) <<<*,(32,16,1)>>>
#endif
    do k = 1, nz
      do j = 1, ny
        do i = 1, nx
          if (lim > 0) then; if (colact(i, j) == 0) cycle; end if
          dtpp = dtl * pm(i, j) * pn(i, j)
          do itr = 1, ntr
            t0 = t(i, j, k, tsl, itr)
            xm2 = t(i - 2, j, k, tsl, itr); xm1 = t(i - 1, j, k, tsl, itr)
            xp1 = t(i + 1, j, k, tsl, itr); xp2 = t(i + 2, j, k, tsl, itr)
            ym2 = t(i, j - 2, k, tsl, itr); ym1 = t(i, j - 1, k, tsl, itr)
            yp1 = t(i, j + 1, k, tsl, itr); yp2 = t(i, j + 2, k, tsl, itr)
            ! levels k-2..k+2, clamped: hsimt_fz ignores the ones it does not need
            zm2 = t(i, j, max(k - 2, 1), tsl, itr); zm1 = t(i, j, max(k - 1, 1), tsl, itr)
            zp1 = t(i, j, min(k + 1, nz), tsl, itr); zp2 = t(i, j, min(k + 2, nz), tsl, itr)
            fzt = 0.0_rp
            fzb = 0.0_rp
            if (k < nz) fzt = hsimt_fz(i, j, k, nz, zm1, t0, zp1, zp2, dtl)
            if (k > 1) fzb = hsimt_fz(i, j, k - 1, nz, zm2, zm1, t0, zp1, dtl)
            t(i, j, k, nn, itr) = t(i, j, k, nn, itr) - dtpp * &
                 (hsimt_fx(i + 1, j, k, xm1, t0, xp1, xp2, west, east, nx, dtl) - &
                  hsimt_fx(i, j, k, xm2, xm1, t0, xp1, west, east, nx, dtl) + &
                  hsimt_fy(i, j + 1, k, ym1, t0, yp1, yp2, south, north, ny, dtl) - &
                  hsimt_fy(i, j, k, ym2, ym1, t0, yp1, south, north, ny, dtl) + &
                  fzt - fzb)
          enddo
        enddo
      enddo
    enddo
  end subroutine cor_tracers_hsimt

end module hsimt_mod
