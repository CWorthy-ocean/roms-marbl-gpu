#include "mem_attr.inc"
module marbl_tendency_limit_mod
  ! marbl_tendency_limit on the device: the positivity scaling of MARBL's interior tendencies of
  ! ucla-roms PR #569 (marbl_driver.F90: marbldrv_limit_interior_tendencies,
  ! marbldrv_cell_scale_conservative, marbldrv_report_tendency_limit).
  !
  ! With the mode not 'none', the interior kernel (marbl_interior_mod, K2 with lstore) does not
  ! apply the tendencies: it keeps the column's tendencies in it_tend (and for 'cell' the
  ! particle fluxes, remineralization and burial terms in it_x and it_b). tl_limit_kernel, one
  ! thread per wet column, then does the CPU's top-down logic on them: the factor of each cell,
  ! the counters, the 'column' scaling or the 'cell' scaling with the export correction, the
  ! carry-down, the bottom cell's remineralization and the conservation check, and applies the
  ! tendencies with the arithmetic of emit_tend. The per-column counters accumulate in tl_acc
  ! (one row per wet column, so no atomics); the report reduces them over the columns on the
  ! device and over the ranks (comm_mod), once per model day of MARBL calls and after the last.
  ! With the mode 'none' none of this runs or is allocated.
  use kinds
  use gpu_state, only: nwet, wet_i, wet_j, ntpcol, h, pm, pn
  use decomp_mod, only: decomp
  use time_state, only: iic, ntstart, ntimes
  use comm_mod, only: comm_rank, comm_allreduce_sum, comm_allreduce_max, comm_allreduce_min
  use marbl_host, only: NTRMAX, marbl_tracer_names
  use marbl_interior_mod, only: it_tend, it_x, it_b, alloc_marbl_tendencies, marbl_interior_compute
  use marbl_interior_mod, only: IX_FLUX, IX_REMIN, IX_NFIX, IX_DENIT, IX_DUST_REMIN, IB_PON, IB_SEDDEN
#ifdef USE_CUDA
  use arch_mod, only: work_stream, sync_arch
  use marbl_interior_mod, only: prd
  use cudafor
#endif
  implicit none
  private

#ifdef USE_CUDA
#define PR prd
#endif

  integer(ip), parameter, public :: tl_none = 0, tl_count = 1, tl_column = 2, tl_cell = 3
  integer(ip), public :: tl_mode = tl_none
  character(len=8), public :: tl_name = 'none'

  ! the six particle pools of 'cell': POC, POP, CaCO3, CaCO3_ALT_CO2, SiO2, P_iron
  integer(ip), parameter :: np_pool = 6
  ! the elements of the conservation check: C, N, P, Si, Fe, ALK* = ALK + NO3 - NH4 + 2 CaCO3
  integer(ip), parameter :: ne_cons = 6
  character(len=4), parameter :: tl_ename(ne_cons) = ['C   ', 'N   ', 'P   ', 'Si  ', 'Fe  ', 'ALK*']
  real(rp), parameter :: margin = 1.0_rp - 1.0e-12_rp   ! keep the limiting tracer just above zero

  ! per wet column c (rows) and quantity q (columns), accumulated over the report period:
  !   1 .. ntm         cells where tracer m limited the factor
  !   ntm+1 .. 2*ntm   cells where tracer m would go negative
  !   2*ntm+1 .. 3*ntm cells where tracer m arrived non-positive and MARBL lowers it further
  !   3*ntm + 1..11    scaled column, scaled cells, columns seen, tracer-cells left negative by the
  !                    export correction, tracer-cells passing a correction down, export taken out
  !                    below scaled cells (mol C, N, P, Si), POC no longer buried (mol C), bottom-cell
  !                    remineralization kept unscaled (mol C)       [summed over the columns]
  !   3*ntm + 12       smallest factor                              [minimum]
  !   3*ntm + 13 .. 18 largest relative conservation error of each element [maximum]
  real(rp), WORK_ATTR allocatable :: tl_acc(:,:)
  ! the column's worst conservation record (tl_worst of the CPU): error, element, global i, j,
  ! deepest scaled cell, number of levels, its depth (m), bottom depth (m), 1 if the bottom was scaled
  real(rp), WORK_ATTR allocatable :: tl_wrec(:,:)
  ! the export correction of each particle pool, per wet column and level ('cell'): CPU dremin
  real(rp), WORK_ATTR allocatable :: tl_dr(:,:,:)      ! (c,k,pool)
  real(rp), WORK_ATTR allocatable :: tl_out(:)
  integer(ip) :: tl_nq = 0
  integer(ip) :: tl_calls = 0, tl_calls_rep = 0

  public :: marbl_tendency_limit_prepare, marbl_tendency_limit_run, marbl_tendency_limit_report
  public :: marbl_tendency_limit_set, marbl_tendency_limit_compute

contains

  subroutine marbl_tendency_limit_set(name, ok)
    ! Parse the value of marbl_tendency_limit; ok is .false. (the mode stays 'none') if it is
    ! not one of the four.
    character(len=*), intent(in) :: name
    logical, intent(out) :: ok
    ok = .true.
    select case (trim(name))
    case ('none')
      tl_mode = tl_none
    case ('count')
      tl_mode = tl_count
    case ('column')
      tl_mode = tl_column
    case ('cell')
      tl_mode = tl_cell
    case default
      ok = .false.
      tl_mode = tl_none
    end select
    if (ok) tl_name = trim(name)
  end subroutine marbl_tendency_limit_set

  integer(ip) function lstore()
    ! What the interior kernel keeps for the mode: 0 nothing (the tendencies are applied in
    ! place), 1 the tendencies, 2 also the quantities 'cell' needs.
    lstore = 0
    if (tl_mode == tl_count .or. tl_mode == tl_column) lstore = 1
    if (tl_mode == tl_cell) lstore = 2
  end function lstore

  subroutine marbl_tendency_limit_compute(ntr, ntm, nz, slot, nslot, tr, nts, ts, z_r, z_w, Hz, mask, dust, dtm, ifehold)
    ! The interior step with the mode not 'none': the column's tendencies are kept (K2 with
    ! lstore), then limited and applied. ifehold: the tracer held constant (use_constant_Fe), else 0.
    integer(ip), intent(in) :: ntr, ntm, nz, slot, nslot, nts, ifehold
    real(pp), WORK_ATTR intent(inout) :: tr(ntr, 0:ntpcol, nz, nslot)
    real(rp), WORK_ATTR intent(in) :: ts(decomp%is:decomp%ie, decomp%js:decomp%je, nz, nslot, nts)
    real(rp), WORK_ATTR intent(in) :: z_r(decomp%is:decomp%ie, decomp%js:decomp%je, nz)
    real(rp), WORK_ATTR intent(in) :: z_w(decomp%is:decomp%ie, decomp%js:decomp%je, 0:nz)
    real(rp), WORK_ATTR intent(in) :: Hz(decomp%is:decomp%ie, decomp%js:decomp%je, nz)
    real(rp), WORK_ATTR intent(in) :: mask(decomp%is:decomp%ie, decomp%js:decomp%je)
    real(rp), WORK_ATTR intent(in) :: dust(decomp%is:decomp%ie, decomp%js:decomp%je)
    real(rp), intent(in) :: dtm
    call marbl_interior_compute(ntr, nz, slot, nslot, tr, nts, ts, z_r, z_w, Hz, mask, dust, dtm, .false., lstore())
    call marbl_tendency_limit_run(ntm, ntr, nz, slot, nslot, tr, z_r, Hz, mask, dtm, ifehold)
  end subroutine marbl_tendency_limit_compute

  subroutine marbl_tendency_limit_prepare(nz, ntm)
    ! Allocate the storage of the mode (once, at start-up, after the wet list: nwet rows; nothing
    ! with the mode 'none').
    integer(ip), intent(in) :: nz, ntm
    if (tl_mode == tl_none) return
    call alloc_marbl_tendencies(nz, ntm, tl_mode == tl_cell)
    if (allocated(tl_acc)) return
    tl_nq = 3 * ntm + 18
    allocate(tl_acc(nwet, tl_nq), tl_wrec(nwet, 9), tl_out(tl_nq))
    tl_acc = 0.0_rp; tl_wrec = 0.0_rp; tl_out = 0.0_rp
    tl_acc(:, 3 * ntm + 12) = 1.0_rp
    if (tl_mode == tl_cell) then
      allocate(tl_dr(nwet, nz, np_pool))
      tl_dr = 0.0_rp
    endif
  end subroutine marbl_tendency_limit_prepare

#ifdef USE_CUDA
  !===========================================================================
  ! device helpers
  !===========================================================================

  ! tracer tendencies from remineralizing the pools at rates d (POC, POP, CaCO3, CaCO3_ALT_CO2,
  ! SiO2, P_iron) and organic N at rate dn, split into products as MARBL does
  ! (marbldrv_cell_scale_conservative's remin_products)
  attributes(device) &
  subroutine tl_remin_products(ntm, d, dn, o2, v)
    integer(ip), intent(in) :: ntm
    real(rp), intent(in) :: d(np_pool), dn, o2
    real(rp), intent(out) :: v(NTRMAX)
    real(rp) :: ramp
    integer(ip) :: m
    do m = 1, ntm
      v(m) = 0.0_rp
    enddo
    v(PR%dic)  = (1.0_rp - PR%POCremin_refract) * d(1) + d(3)
    v(PR%dica) = (1.0_rp - PR%POCremin_refract) * d(1) + d(4)
    v(PR%docr) = PR%POCremin_refract * d(1)
    v(PR%nh4)  = (1.0_rp - PR%PONremin_refract) * dn
    v(PR%donr) = PR%PONremin_refract * dn
    v(PR%alk)  = (1.0_rp - PR%PONremin_refract) * dn + 2.0_rp * d(3)
    v(PR%alka) = (1.0_rp - PR%PONremin_refract) * dn + 2.0_rp * d(4)
    v(PR%po4)  = (1.0_rp - PR%POPremin_refract) * d(2)
    v(PR%dopr) = PR%POPremin_refract * d(2)
    v(PR%sio3) = d(5)
    v(PR%fe)   = d(6)
    ramp = min(max((o2 - PR%o2_min) / PR%o2_min_delta, 0.0_rp), 1.0_rp)
    v(PR%o2)   = -ramp * (1.0_rp - PR%POCremin_refract) * d(1) / PR%Remin_D_C_O2
  end subroutine tl_remin_products

  ! tracer tracer m counts w times in element iel: its tendency into e, its absolute value into ea
  attributes(device) &
  subroutine tl_add(c, kk, m, iel, w, e, ea)
    integer(ip), intent(in) :: c, kk, m, iel
    real(rp), intent(in) :: w
    real(rp), intent(inout) :: e(ne_cons), ea(ne_cons)
    real(rp) :: t
    t = w * it_tend(c, kk, m)
    e(iel) = e(iel) + t
    ea(iel) = ea(iel) + abs(t)
  end subroutine tl_add

  ! the cell's tendency of each element's total (C, N, P, Si, Fe, ALK*) and the sum of the
  ! absolute tendencies of its tracers (CPU element_tendencies, in its order of tracers)
  attributes(device) &
  subroutine tl_elem_tend(c, kk, e, ea)
    integer(ip), intent(in) :: c, kk
    real(rp), intent(out) :: e(ne_cons), ea(ne_cons)
    integer(ip) :: n
    e = 0.0_rp; ea = 0.0_rp
    call tl_add(c, kk, PR%dic, 1_ip, 1.0_rp, e, ea)
    call tl_add(c, kk, PR%doc, 1_ip, 1.0_rp, e, ea)
    call tl_add(c, kk, PR%docr, 1_ip, 1.0_rp, e, ea)
    call tl_add(c, kk, PR%no3, 2_ip, 1.0_rp, e, ea)
    call tl_add(c, kk, PR%nh4, 2_ip, 1.0_rp, e, ea)
    call tl_add(c, kk, PR%don, 2_ip, 1.0_rp, e, ea)
    call tl_add(c, kk, PR%donr, 2_ip, 1.0_rp, e, ea)
    call tl_add(c, kk, PR%po4, 3_ip, 1.0_rp, e, ea)
    call tl_add(c, kk, PR%dop, 3_ip, 1.0_rp, e, ea)
    call tl_add(c, kk, PR%dopr, 3_ip, 1.0_rp, e, ea)
    call tl_add(c, kk, PR%sio3, 4_ip, 1.0_rp, e, ea)
    call tl_add(c, kk, PR%fe, 5_ip, 1.0_rp, e, ea)
    call tl_add(c, kk, PR%alk, 6_ip, 1.0_rp, e, ea)
    call tl_add(c, kk, PR%no3, 6_ip, 1.0_rp, e, ea)
    call tl_add(c, kk, PR%nh4, 6_ip, -1.0_rp, e, ea)
    do n = 1, size(PR%z_c)
      if (n > PR%nzoo) exit
      call tl_add(c, kk, PR%z_c(n), 1_ip, 1.0_rp, e, ea)
      call tl_add(c, kk, PR%z_c(n), 2_ip, PR%Q, e, ea)
      call tl_add(c, kk, PR%z_c(n), 3_ip, PR%Qp_zoo, e, ea)
      call tl_add(c, kk, PR%z_c(n), 5_ip, PR%Qfe_zoo, e, ea)
    enddo
    do n = 1, size(PR%a_c)
      if (n > PR%nauto) exit
      call tl_add(c, kk, PR%a_c(n), 1_ip, 1.0_rp, e, ea)
      call tl_add(c, kk, PR%a_c(n), 2_ip, PR%Q, e, ea)
      if (PR%a_p(n) > 0) call tl_add(c, kk, PR%a_p(n), 3_ip, 1.0_rp, e, ea)
      if (PR%a_si(n) > 0) call tl_add(c, kk, PR%a_si(n), 4_ip, 1.0_rp, e, ea)
      call tl_add(c, kk, PR%a_fe(n), 5_ip, 1.0_rp, e, ea)
      if (PR%a_caco3(n) > 0) then
        call tl_add(c, kk, PR%a_caco3(n), 1_ip, 1.0_rp, e, ea)
        call tl_add(c, kk, PR%a_caco3(n), 6_ip, 2.0_rp, e, ea)
      endif
    enddo
  end subroutine tl_elem_tend

  !===========================================================================
  ! the limiter: one thread per wet column
  !===========================================================================
  ! Port of marbldrv_limit_interior_tendencies (the factors, counters and the 'column' scaling)
  ! with marbldrv_cell_scale_conservative inline ('cell'). MARBL level k = 1 is the surface =
  ! ROMS level kk = nz + 1 - k; c is the wet column. cm is the state MARBL saw: the tracer before
  ! the tendencies.
  ! The CPU's diagnostics: D(id_flux) etc. are it_x (FLUX_IN 1-6, REMIN 7-12, Nfix 13,
  ! DENITRIF 14, dust_REMIN 15) and it_b (the ToSed terms 1-7, SedDenitrif 8). FESEDFLUX is zero
  ! in the ROMS driver, so its terms are left out (the CPU subtracts or adds exactly zero).
  attributes(global) &
  subroutine tl_limit_kernel(ntm, ntr, nz, slot, nslot, is, ie, js, je, nwet_, wet_i_, wet_j_, ncl, &
                             tr, mask, Hz, z_r, hb, pm_, pn_, dtm, mode, ifehold, gi0, gj0)
    integer(ip), value :: ntm, ntr, nz, slot, nslot, is, ie, js, je, nwet_, ncl, mode, ifehold, gi0, gj0
    integer(ip), device, intent(in) :: wet_i_(*), wet_j_(*)
    real(pp), device, intent(inout) :: tr(ntr, 0:ncl, nz, nslot)
    real(rp), device, intent(in) :: mask(is:ie, js:je), Hz(is:ie, js:je, nz), z_r(is:ie, js:je, nz)
    real(rp), device, intent(in) :: hb(is:ie, js:je), pm_(is:ie, js:je), pn_(is:ie, js:je)
    real(rp), value :: dtm
    integer(ip) :: c, i, j, k, kk, kl, l, m, mlim, ip_, ie_, q0, nlev, kdeep, imax
    real(rp) :: fk, fcol, cm, d, a, b, rml, fxl, dzk, dzl, dzb, area, x, xr, r, flo, sh, err, rmax
    real(rp) :: carry(NTRMAX), corr(NTRMAX), rb(NTRMAX)
    real(rp) :: dbot(np_pool), dnbot, bur(ne_cons), e0(ne_cons), e1(ne_cons), ea(ne_cons), a0s(ne_cons)
    real(rp) :: esum(ne_cons), rel(ne_cons), src(ne_cons), dr(np_pool)
    logical :: bot_scaled, anyd

    c = (blockIdx%x - 1) * blockDim%x + threadIdx%x
    if (c > nwet_) return
    i = wet_i_(c); j = wet_j_(c)
    if (mask(i, j) == 0.0_rp) return
    nlev = nz
    q0 = 3 * ntm
    tl_acc(c, q0 + 3) = tl_acc(c, q0 + 3) + 1.0_rp

    ! the factor of each cell: f = min over the tracers with c > 0 that the full tendency would make
    ! negative of c / (-tend*dtm), and the counters
    fcol = 1.0_rp
    do k = 1, nlev
      kk = nz + 1 - k
      fk = 1.0_rp; mlim = 0
      do m = 1, ntm
        if (m == ifehold) cycle
        cm = real(tr(m, c, kk, slot), rp)
        d = it_tend(c, kk, m) * dtm
        if (cm + d >= 0.0_rp) cycle
        if (cm > 0.0_rp) then
          tl_acc(c, ntm + m) = tl_acc(c, ntm + m) + 1.0_rp
          if (margin * cm / (-d) < fk) then
            fk = margin * cm / (-d); mlim = m
          endif
        else if (d < 0.0_rp) then
          tl_acc(c, 2 * ntm + m) = tl_acc(c, 2 * ntm + m) + 1.0_rp
        endif
      enddo
      if (mlim > 0) then
        tl_acc(c, mlim) = tl_acc(c, mlim) + 1.0_rp
        tl_acc(c, q0 + 2) = tl_acc(c, q0 + 2) + 1.0_rp
      endif
      fcol = min(fcol, fk)
    enddo
    if (fcol < 1.0_rp) tl_acc(c, q0 + 1) = tl_acc(c, q0 + 1) + 1.0_rp
    tl_acc(c, q0 + 12) = min(tl_acc(c, q0 + 12), fcol)

    if (mode == tl_column) then
      ! every interior tendency of the column scaled by the column's smallest factor
      if (fcol < 1.0_rp) then
        do kk = 1, nz
          do m = 1, ntm
            it_tend(c, kk, m) = fcol * it_tend(c, kk, m)
          enddo
        enddo
      endif
    else if (mode == tl_cell .and. fcol < 1.0_rp) then
      ! marbldrv_cell_scale_conservative, with the conservation check of
      ! marbldrv_limit_interior_tendencies (element_tendencies before and after)
      area = 1.0_rp / (pm_(i, j) * pn_(i, j))
      dzb = Hz(i, j, 1)
      do ip_ = 1, np_pool
        ! bottom cell: remineralization rate of what arrives from above, less burial
        dbot(ip_) = (it_x(c, 1, IX_FLUX + ip_) - it_b(c, ip_)) / dzb
      enddo
      dnbot = (PR%Q * it_x(c, 1, IX_FLUX + 1) - it_b(c, IB_PON)) / dzb
      kdeep = 0; bot_scaled = .false.
      do ip_ = 1, ne_cons
        bur(ip_) = 0.0_rp; a0s(ip_) = 0.0_rp; esum(ip_) = 0.0_rp
      enddo
      do m = 1, ntm
        carry(m) = 0.0_rp
      enddo
      do kk = 1, nz
        do ip_ = 1, np_pool
          tl_dr(c, kk, ip_) = 0.0_rp
        enddo
      enddo

      do k = 1, nlev
        kk = nz + 1 - k
        dzk = Hz(i, j, kk)
        ! this cell's unscaled tendencies of the elements, and the cells' own sources and sinks
        ! (N fixation less denitrification and, in the bottom cell, sediment denitrification;
        ! Fe from dust)
        call tl_elem_tend(c, kk, e0, ea)
        do ie_ = 1, ne_cons
          a0s(ie_) = a0s(ie_) + ea(ie_) * dzk
          src(ie_) = 0.0_rp
        enddo
        src(2) = it_x(c, kk, IX_NFIX) - it_x(c, kk, IX_DENIT)
        if (k == nlev) src(2) = src(2) - it_b(c, IB_SEDDEN) / dzk
        src(5) = it_x(c, kk, IX_DUST_REMIN) * PR%dust_to_Fe

        ! correction from the scaled cells above
        do ip_ = 1, np_pool
          dr(ip_) = tl_dr(c, kk, ip_)
        enddo
        anyd = .false.
        do ip_ = 1, np_pool
          if (dr(ip_) /= 0.0_rp) anyd = .true.
        enddo
        if (anyd) then
          call tl_remin_products(ntm, dr, PR%Q * dr(1), real(tr(PR%o2, c, kk, slot), rp), corr)
        else
          do m = 1, ntm
            corr(m) = 0.0_rp
          enddo
        endif
        ! what the cell above could not absorb
        do m = 1, ntm
          corr(m) = corr(m) - carry(m) / dzk
          carry(m) = 0.0_rp
        enddo
        ! the bottom cell's remineralization of what arrives from above, kept unscaled
        do m = 1, ntm
          rb(m) = 0.0_rp
        enddo
        if (k == nlev) call tl_remin_products(ntm, dbot, dnbot, real(tr(PR%o2, c, kk, slot), rp), rb)
        ! this cell's factor, given the correction
        fk = 1.0_rp
        do m = 1, ntm
          if (m == ifehold) cycle
          cm = real(tr(m, c, kk, slot), rp)
          a = (it_tend(c, kk, m) - rb(m)) * dtm
          b = (corr(m) + rb(m)) * dtm
          if (cm <= 0.0_rp .or. a >= 0.0_rp .or. cm + a + b >= 0.0_rp) cycle
          fk = min(fk, max(0.0_rp, margin * (cm + b) / (-a)))
        enddo
        if (fk < 1.0_rp) then
          do m = 1, ntm
            it_tend(c, kk, m) = fk * (it_tend(c, kk, m) - rb(m)) + rb(m) + corr(m)
          enddo
          kdeep = k
        else
          do m = 1, ntm
            it_tend(c, kk, m) = it_tend(c, kk, m) + corr(m)
          enddo
        endif
        ! the part of the correction this cell cannot absorb goes to the cell below
        if (k < nlev) then
          do m = 1, ntm
            if (corr(m) >= 0.0_rp) cycle
            cm = real(tr(m, c, kk, slot), rp)
            flo = min(cm, 0.0_rp)
            if (cm + it_tend(c, kk, m) * dtm >= flo) cycle
            sh = min(-corr(m), (flo - cm) / dtm - it_tend(c, kk, m))
            it_tend(c, kk, m) = it_tend(c, kk, m) + sh
            carry(m) = carry(m) + sh * dzk
            tl_acc(c, q0 + 5) = tl_acc(c, q0 + 5) + 1.0_rp
          enddo
        endif
        do m = 1, ntm
          cm = real(tr(m, c, kk, slot), rp)
          if (cm > 0.0_rp .and. cm + it_tend(c, kk, m) * dtm < 0.0_rp) tl_acc(c, q0 + 4) = tl_acc(c, q0 + 4) + 1.0_rp
        enddo
        tl_acc(c, q0 + 12) = min(tl_acc(c, q0 + 12), fk)

        if (fk < 1.0_rp) then
          if (k == nlev) then
            bot_scaled = .true.
            tl_acc(c, q0 + 11) = tl_acc(c, q0 + 11) &
                 + (1.0_rp - fk) * (dbot(1) + dbot(3)) * dzb * area * dtm * 1.0e-3_rp
          else
            ! the export this cell no longer makes comes out of the remineralization below
            do ip_ = 1, np_pool
              x = (1.0_rp - fk) * (it_x(c, kk - 1, IX_FLUX + ip_) - it_x(c, kk, IX_FLUX + ip_))
              if (x == 0.0_rp) cycle
              xr = x
              do l = k + 1, nlev - 1   ! cells above the bottom: MARBL's remineralized fraction of the flux in
                kl = nz + 1 - l
                dzl = Hz(i, j, kl)
                fxl = it_x(c, kl, IX_FLUX + ip_)
                rml = it_x(c, kl, IX_REMIN + ip_)
                ! MARBL's P_iron_REMIN also holds the Fe released by dust dissolution; only the
                ! remineralization of sinking P_iron is wanted here
                if (ip_ == 6) rml = rml - it_x(c, kl, IX_DUST_REMIN) * PR%dust_to_Fe
                r = 1.0_rp
                if (fxl > 0.0_rp) r = min(1.0_rp, max(0.0_rp, rml * dzl / fxl))
                tl_dr(c, kl, ip_) = tl_dr(c, kl, ip_) - xr * r / dzl
                xr = xr * (1.0_rp - r)
                if (xr == 0.0_rp) exit
              enddo
              if (xr /= 0.0_rp) then   ! the bottom cell: remineralized share of what arrives; the rest is not buried
                r = 1.0_rp
                if (it_x(c, 1, IX_FLUX + ip_) > 0.0_rp) &
                  r = min(1.0_rp, max(0.0_rp, dbot(ip_) * dzb / it_x(c, 1, IX_FLUX + ip_)))
                tl_dr(c, 1, ip_) = tl_dr(c, 1, ip_) - xr * r / dzb
                xr = xr * (1.0_rp - r)
                ! the element content of the burial no longer made
                select case (ip_)
                case (1)
                  bur(1) = bur(1) + xr; bur(2) = bur(2) + PR%Q * xr
                case (2)
                  bur(3) = bur(3) + xr
                case (3)
                  bur(1) = bur(1) + xr; bur(6) = bur(6) + 2.0_rp * xr
                case (5)
                  bur(4) = bur(4) + xr
                case (6)
                  bur(5) = bur(5) + xr
                end select
                if (ip_ == 1) tl_acc(c, q0 + 10) = tl_acc(c, q0 + 10) + xr * area * dtm * 1.0e-3_rp
              endif
              select case (ip_)
              case (1)
                tl_acc(c, q0 + 6) = tl_acc(c, q0 + 6) + x * area * dtm * 1.0e-3_rp
                tl_acc(c, q0 + 7) = tl_acc(c, q0 + 7) + PR%Q * x * area * dtm * 1.0e-3_rp
              case (2)
                tl_acc(c, q0 + 8) = tl_acc(c, q0 + 8) + x * area * dtm * 1.0e-3_rp
              case (5)
                tl_acc(c, q0 + 9) = tl_acc(c, q0 + 9) + x * area * dtm * 1.0e-3_rp
              end select
            enddo
          endif
        endif

        ! the column's total tendency of each element after the scaling and the correction, less
        ! the unscaled one, plus the scaled share of the cells' own sources and sinks
        call tl_elem_tend(c, kk, e1, ea)
        do ie_ = 1, ne_cons
          esum(ie_) = esum(ie_) + ((e1(ie_) - e0(ie_)) + (1.0_rp - fk) * src(ie_)) * dzk
        enddo
      enddo

      ! the column keeps the burial no longer made; the error relative to the summed absolute
      ! tendencies of the element (Fe is checked only without use_constant_Fe)
      if (ifehold /= 0) a0s(5) = 0.0_rp
      do ie_ = 1, ne_cons
        rel(ie_) = 0.0_rp
      enddo
      do ie_ = 1, ne_cons
        if (a0s(ie_) <= 0.0_rp) cycle
        err = esum(ie_) - bur(ie_)
        rel(ie_) = abs(err) / a0s(ie_)
        tl_acc(c, q0 + 12 + ie_) = max(tl_acc(c, q0 + 12 + ie_), rel(ie_))
      enddo
      rmax = rel(1); imax = 1
      do ie_ = 2, ne_cons
        if (rel(ie_) > rmax) then
          rmax = rel(ie_); imax = ie_
        endif
      enddo
      if (rmax > tl_wrec(c, 1)) then   ! kdeep is 0 if the correction left no cell scaled
        kk = nz + 1 - max(kdeep, 1)
        tl_wrec(c, 1) = rmax
        tl_wrec(c, 2) = real(imax, rp)
        tl_wrec(c, 3) = real(i + gi0, rp)
        tl_wrec(c, 4) = real(j + gj0, rp)
        tl_wrec(c, 5) = real(kdeep, rp)
        tl_wrec(c, 6) = real(nlev, rp)
        tl_wrec(c, 7) = -z_r(i, j, kk)
        tl_wrec(c, 8) = hb(i, j)
        tl_wrec(c, 9) = 0.0_rp
        if (bot_scaled) tl_wrec(c, 9) = 1.0_rp
      endif
    endif

    ! apply: the tracer plus the (scaled) tendency times the step, as emit_tend does
    do kk = 1, nz
      do m = 1, ntm
        tr(m, c, kk, slot) = real(real(tr(m, c, kk, slot), rp) + it_tend(c, kk, m) * dtm, pp)
      enddo
    enddo
  end subroutine tl_limit_kernel

  ! sum, minimum and maximum over the columns of the quantities of tl_acc, one block per quantity
  attributes(global) &
  subroutine tl_reduce_kernel(nc, nsum)
    integer(ip), value :: nc, nsum
    real(rp), shared :: s(128)
    integer(ip) :: q, t, cc, st
    real(rp) :: v, a
    q = blockIdx%x; t = threadIdx%x
    v = 0.0_rp
    if (q == nsum + 1) v = 1.0_rp
    do cc = t, nc, 128
      a = tl_acc(cc, q)
      if (q <= nsum) then
        v = v + a
      else if (q == nsum + 1) then
        v = min(v, a)
      else
        v = max(v, a)
      endif
    enddo
    s(t) = v
    call syncthreads()
    st = 64
    do while (st >= 1)
      if (t <= st) then
        a = s(t + st)
        if (q <= nsum) then
          s(t) = s(t) + a
        else if (q == nsum + 1) then
          s(t) = min(s(t), a)
        else
          s(t) = max(s(t), a)
        endif
      endif
      call syncthreads()
      st = st / 2
    enddo
    if (t == 1) tl_out(q) = s(1)
  end subroutine tl_reduce_kernel
#endif

  !===========================================================================
  ! host
  !===========================================================================

  subroutine marbl_tendency_limit_run(ntm, ntr, nz, slot, nslot, tr, z_r, Hz, mask, dtm, ifehold)
    ! Limit and apply the tendencies the interior kernel kept (mode not 'none'). ifehold: the tracer
    ! held constant (use_constant_Fe),
    ! else 0. tr is the passive tracer array tp.
    integer(ip), intent(in) :: ntm, ntr, nz, slot, nslot, ifehold
    real(pp), WORK_ATTR intent(inout) :: tr(ntr, 0:ntpcol, nz, nslot)
    real(rp), WORK_ATTR intent(in) :: z_r(decomp%is:decomp%ie, decomp%js:decomp%je, nz)
    real(rp), WORK_ATTR intent(in) :: Hz(decomp%is:decomp%ie, decomp%js:decomp%je, nz)
    real(rp), WORK_ATTR intent(in) :: mask(decomp%is:decomp%ie, decomp%js:decomp%je)
    real(rp), intent(in) :: dtm
#ifdef USE_CUDA
    type(dim3) :: grid, block
    block = dim3(128, 1, 1)
    grid = dim3((nwet + 127) / 128, 1, 1)
    call tl_limit_kernel<<<grid, block, 0, work_stream>>>(ntm, ntr, nz, slot, nslot, &
         decomp%is, decomp%ie, decomp%js, decomp%je, nwet, wet_i, wet_j, ntpcol, &
         tr, mask, Hz, z_r, h, pm, pn, dtm, tl_mode, ifehold, decomp%i0 - 1, decomp%j0 - 1)
#else
    error stop 'marbl_tendency_limit_run: CUDA build required'
#endif
  end subroutine marbl_tendency_limit_run

  subroutine marbl_tendency_limit_report(ntm, dtm, ratio)
    ! marbldrv_report_tendency_limit: once a model day of MARBL calls, and after the run's last
    ! one, sum the counts over the columns and the ranks, print them (rank 0) and reset them.
    ! Collective: every rank calls it after each MARBL call.
    integer(ip), intent(in) :: ntm, ratio
    real(rp), intent(in) :: dtm
    integer(ip) :: ncalls_day, m, nsum, c
    real(rp) :: o(tl_nq), gs(3 * ntm + 11), gmin(1), gcons(ne_cons), wl(9), wg(9), own(1), ownmin(1), wmax
    integer(8) :: n8(3 * ntm + 11)
    character(len=1024) :: line
    character(len=64) :: item
    if (tl_mode == tl_none) return
    tl_calls = tl_calls + 1
    ncalls_day = max(1_ip, nint(86400.0_rp / dtm, ip))
    ! once a model day, and after the run's last MARBL call
    if (mod(tl_calls, ncalls_day) /= 0 .and. iic + ratio <= ntstart + ntimes - 1) return

    nsum = 3 * ntm + 11
#ifdef USE_CUDA
    call tl_reduce_kernel<<<tl_nq, 128, 0, work_stream>>>(nwet, nsum)
    call sync_arch()
#endif
    o = tl_out
    call comm_allreduce_sum(nsum, o(1:nsum), gs)
    call comm_allreduce_min(1, o(nsum + 1:nsum + 1), gmin)
    call comm_allreduce_max(ne_cons, o(nsum + 2:nsum + 1 + ne_cons), gcons)
    n8 = nint(gs, 8)
    ! the worst column's record: the lowest rank holding the largest error keeps it
    wl = 0.0_rp
    wmax = maxval(o(nsum + 2:nsum + 1 + ne_cons))
    if (tl_mode == tl_cell .and. wmax > 0.0_rp) then
      do c = 1, nwet
        if (tl_wrec(c, 1) == wmax) then
          wl = tl_wrec(c, :)
          exit
        endif
      enddo
    endif
    own(1) = real(huge(1_ip), rp)
    if (wl(1) > 0.0_rp .and. wl(1) == maxval(gcons)) own(1) = real(comm_rank(), rp)
    call comm_allreduce_min(1, own, ownmin)
    if (real(comm_rank(), rp) /= ownmin(1)) wl = 0.0_rp
    call comm_allreduce_sum(9, wl, wg)

    if (comm_rank() == 0) then
      write(*,'(1x,A,A,I0,A,I0,A,I0,A,I0,A,ES10.3)') 'MARBL tendency limit (', trim(tl_name)//') last ', &
           tl_calls - tl_calls_rep, ' calls: scaled columns ', n8(3 * ntm + 1), ' of ', n8(3 * ntm + 3), &
           ', cells ', n8(3 * ntm + 2), ', min factor ', gmin(1)
      line = '   limiting [would go negative] {arrived <=0}:'
      do m = 1, ntm
        if (n8(m) + n8(ntm + m) + n8(2 * ntm + m) == 0) cycle
        write(item,'(1x,A,1x,I0,A,I0,A,I0,A)') trim(marbl_tracer_names(m)), &
             n8(m), ' [', n8(ntm + m), '] {', n8(2 * ntm + m), '}'
        line = trim(line)//trim(item)
      enddo
      write(*,'(A)') trim(line)
      if (tl_mode == tl_cell) write(*,'(A,4ES11.3,A,I0)') &
           '   export taken out below scaled cells (mol C, N, P, Si):', gs(3 * ntm + 6:3 * ntm + 9), &
           '; tracer-cells still negative: ', n8(3 * ntm + 4)
      if (tl_mode == tl_cell) then
        line = '   conservation, largest relative error of a column total:'
        do m = 1, ne_cons
          write(item,'(1x,A,1x,ES10.3)') trim(tl_ename(m)), gcons(m)
          line = trim(line)//trim(item)
        enddo
        write(*,'(A)') trim(line)
      endif
      if (tl_mode == tl_cell) write(*,'(A,ES11.3)') &
           '   bottom-cell remineralization of arriving particles kept unscaled (mol C):', gs(3 * ntm + 11)
      if (tl_mode == tl_cell) write(*,'(A,ES11.3,A,I0)') &
           '   export correction: POC no longer buried (mol C):', gs(3 * ntm + 10), &
           '; tracer-cells passing a correction down: ', n8(3 * ntm + 5)
      if (tl_mode == tl_cell .and. wg(1) > 0.0_rp) then
        write(*,'(A,ES11.3,A,I0,A,I0,A,I0,A,I0,A,F9.2,A,F9.2,A,L1)') &
             '   that column: error', wg(1), ' ('//trim(tl_ename(nint(wg(2))))//') at i ', &
             nint(wg(3)), ' j ', nint(wg(4)), &
             ', deepest scaled k ', nint(wg(5)), ' of ', nint(wg(6)), ' (from the top) at ', &
             wg(7), ' m, h ', wg(8), ' m, bottom cell scaled ', wg(9) > 0.5_rp
      endif
    endif
    call reset_acc(ntm)
    tl_calls_rep = tl_calls
  end subroutine marbl_tendency_limit_report

  subroutine reset_acc(ntm)
    integer(ip), intent(in) :: ntm
    integer(ip) :: c, q
#ifdef USE_CUDA
    !$cuf kernel do(2) <<<*,*,0,work_stream>>>
#endif
    do q = 1, tl_nq
      do c = 1, nwet
        tl_acc(c, q) = 0.0_rp
        if (q == 3 * ntm + 12) tl_acc(c, q) = 1.0_rp
      enddo
    enddo
#ifdef USE_CUDA
    !$cuf kernel do(2) <<<*,*,0,work_stream>>>
#endif
    do q = 1, 9
      do c = 1, nwet
        tl_wrec(c, q) = 0.0_rp
      enddo
    enddo
  end subroutine reset_acc

end module marbl_tendency_limit_mod
