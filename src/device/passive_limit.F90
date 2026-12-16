#include "mem_attr.inc"
module passive_limit_mod
  ! The positivity-only flux limiter of ucla-roms #568 (passive_posdef_limit; tracer_adv_mod posdef_ratio, finish_batch,
  ! t3dmix_s_lim_*) and its daily report (posdef_report; report_posdef_limit) for the passive tracers of tp: every
  ! tracer after T and S, which is all of tp. Skamarock (2006): the fluxes leaving a cell are scaled so that it
  ! cannot end up negative, each face flux by the factor R of its donor cell (the flux sign picks the donor), so a
  ! flux removed from one cell is added unchanged to its neighbour and the tracer is conserved.
  !
  ! Like the CPU, the advective face fluxes are stored in 3-D arrays, R is computed from them, exchanged, and the
  ! fluxes are applied scaled. The storage is the real(rp) array (ntr, 0:ntpcol, nz, 3) of the total face fluxes
  ! in the advective sign: the west u face, the south v face and the face above each level of every cell (the
  ! shared faces stored once; the east and north faces of the last column and row in the halo column that tile
  ! does not own). Mode 1 (lim_stored_col) forms Q = dt*pm*pn*(the parts leaving the cell) and R = 1 if
  ! Q <= C*margin, else max(C,0)*margin/Q, with C the content in slot nnew, into rlim (ntr, 0:ntpcol, nz); the
  ! exchange fills the halo columns of rlim (ghost columns across a physical edge keep their 1, as
  ! exchange_posdef_ratio); mode 2 subtracts the divergence of the faces, each times the R of its donor, from slot
  ! nnew.
  !   advection (passive_limit_adv_run): content C = tp(nnew), which holds Hz(n)*t(n) plus the CDR sources (not the
  !     river input, which the CPU adds to the fluxes it limits and this model adds afterwards, unlimited, as
  !     for every scheme). Faces: UP3 horizontal and the U3 or C4 corrector vertical flux of slot nrhs, or the
  !     HSIMT faces of slot nstp, formed once by lim_face_kernel into lim_fl, which this module owns (allocated
  !     at start-up, only with the limiter and without MPDATA); the top and bottom faces are zero. The limited
  !     update then runs through passive_limit_stored_run. The implicit vertical solve follows
  !     (passive_column_run, vadv = .false.).
  !   stored fluxes (passive_limit_stored_run, MPDATA): the total face fluxes MPDATA stores (mpdata_mod md_fl) in
  !     the same layout, so the limiter allocates nothing with MPDATA; content tp(nnew) as for advection.
  !   lateral diffusion (passive_limit_t3dmix_run): the diffusive fluxes of t3dmix_faces from slot nrhs, negated to
  !     the advective sign, horizontal faces only, content Hz*tp(nnew); applied divided by Hz as t3dmix_point.
  !     Each of its two kernels forms the faces of its cell (the shared faces by both neighbours, from identical
  !     operands). The mix map (cells with no nonzero diffusivity within 2 cells are skipped) is kept: a face flux
  !     is nonzero only if one of its two cells has a diffusivity within 1 cell, so its donor and the cell it
  !     feeds are in the map, and the stale advection R that rlim holds in a cell outside the map is only ever
  !     multiplied by a zero flux.
  ! The vertical flux of a face is vflux_face (column_col's arithmetic) and the horizontal UP3 faces are up3_faces,
  ! the faces of the unlimited paths, so with R = 1 the limited update equals the unlimited one up to the rounding
  ! of the sums (the divergence is applied in one expression before the implicit solve, not inside it).
  ! Order of the sources in passive_corrector when limited: CDR releases into tp(nnew), limited advection (faces
  ! into lim_fl, R in mode 1, exchange of R, apply in mode 2), river faces (rivers_tp), the column pass (surface
  ! fluxes, implicit solve), t3dbc.
  !
  ! Report (posdef_rep_on): in mode 1, each limited cell (R < 1) adds to device counters per tracer and path
  ! (1 advection, 2 lateral diffusion): the cells per third of the levels, the empty ones (R = 0), the content
  ! withheld, (1-R)*dt*q with q the parts leaving the cell per area (the CPU's), and the smallest R. Counters are
  ! summed over the ranks and printed once a model day (posdef_report_step, after t3dmix, every step); the counts
  ! are exact, the withheld content may differ from the CPU in rounding (atomic sums). Nothing but the
  ! single-element dummies of the kernel arguments is allocated when the report is off.
  use kinds
  use decomp_mod, only: decomp
  use gpu_state
  use gpu_state, only: nwet, wet_i, wet_j
  use formulas
  use time_state, only: dt
  use hsimt_mod, only: hsimt_fx, hsimt_fy, hsimt_fz
  use passive_column_mod, only: up3_faces, vflux_face, t3dmix_faces, stencil_cols, HLEV
  use halo_mod, only: halo_fill_rlim
  use tracer_adv_codes, only: posdef_rep_on
  use comm_mod, only: comm_rank, comm_reduce_sum, comm_allreduce_min, comm_allreduce_max
  use arch_mod, only: sync_arch
#ifdef USE_CUDA
  use cudafor
#endif
  implicit none
  private
  public :: passive_limit_alloc, passive_limit_init, passive_limit_adv_run, passive_limit_stored_run, &
            passive_limit_t3dmix_run
  public :: posdef_report_step

  ! A cell may lose at most this fraction of its content (a cell the limiter drains would otherwise land at
  ! zero +- the rounding of the update, often below zero); the CPU's constant
  real(rp), parameter :: posdef_margin = 1.0_rp - 1.0e-14_rp

  ! R of every cell of every passive tracer, 1 in every column the kernels do not write (column 0, the halo and
  ! the physical-edge columns until an exchange fills them)
  real(rp), WORK_ATTR allocatable :: rlim(:, :, :)

  ! The advective face fluxes of the limiter's own advection (passive_limit_adv_run), tp-shaped (ntr, 0:ntpcol, nz, 3)
  ! in the layout of mpdata_mod's md_fl: the west u face, the south v face and the face above each level. Allocated
  ! once, only with passive_posdef_limit and without MPDATA (which stores its own total fluxes).
  real(rp), WORK_ATTR allocatable :: lim_fl(:, :, :, :)

  ! Report counters (device): cells with R < 1 per third of the levels, empty cells, withheld content, min R;
  ! per tracer and path. Single-element dummies when the report is off.
#ifdef USE_CUDA
  integer(8), device, allocatable :: rn_d(:, :, :), re_d(:, :)
  real(rp), device, allocatable :: rw_d(:, :), rm_d(:, :)
#else
  integer(8), allocatable :: rn_d(:, :, :), re_d(:, :)
  real(rp), allocatable :: rw_d(:, :), rm_d(:, :)
#endif
  logical :: diff_any = .false.             ! some tracer has a lateral diffusivity (the CPU's diff_on)
  integer(ip) :: nrep = 0, ntr_rep = 0       ! steps counted, tracers
  character(len=32), allocatable :: rep_name(:)
  integer(ip), allocatable :: rep_order(:)   ! tp indices in the CPU's tracer order

contains

  subroutine passive_limit_alloc(ntr, own_fl)
    ! After build_tp_columns (alloc_passive): rlim, the face-flux array lim_fl when own_fl (no MPDATA), and the report
    ! counters (or their dummies). Prints the size of lim_fl, the largest over the ranks.
    integer(ip), intent(in) :: ntr
    logical, intent(in) :: own_fl
    real(8) :: gbl(1), gbm(1)
    if (allocated(rlim)) deallocate(rlim)
    allocate(rlim(ntr, 0:ntpcol, decomp%nz))
    rlim = 1.0_rp
    if (allocated(lim_fl)) deallocate(lim_fl)
    if (own_fl) then
      allocate(lim_fl(ntr, 0:ntpcol, decomp%nz, 3))
      lim_fl = 0.0_rp
      gbl(1) = 3.0d0 * 8.0d0 * real(ntr, 8) * real(ntpcol + 1, 8) * real(decomp%nz, 8) / 1.0d9
      call comm_allreduce_max(1, gbl, gbm)
      if (comm_rank() == 0) write(*,'(3x,A,F8.2,A)') 'Positivity limiter face fluxes per GPU (largest over the ranks): ', &
                                                    gbm(1), ' GB'
    endif
    if (allocated(rn_d)) deallocate(rn_d, re_d, rw_d, rm_d)
    ntr_rep = ntr
    if (posdef_rep_on) then
      allocate(rn_d(3, ntr, 2), re_d(ntr, 2), rw_d(ntr, 2), rm_d(ntr, 2))
    else
      allocate(rn_d(1, 1, 1), re_d(1, 1), rw_d(1, 1), rm_d(1, 1))
    endif
    rn_d = 0_8; re_d = 0_8; rw_d = 0.0_rp; rm_d = 1.0_rp
  end subroutine passive_limit_alloc

  subroutine passive_limit_init(names, order, diff_on)
    ! Once the tracer list is final. names(itp): the name of tp tracer itp (the CPU's and the GPU's names are the same); order(itp): its index in the CPU's
    ! tracer order (the report lists the tracers in that order); diff_on: the CPU's diff_on (a nonzero tnu2 or
    ! tracer sponge: the report has its lateral-diffusion lines and the limited t3dmix runs).
    character(len=*), intent(in) :: names(:)
    integer(ip), intent(in) :: order(:)
    logical, intent(in) :: diff_on
    integer(ip) :: m, n, l, tmp
    diff_any = diff_on
    if (.not. posdef_rep_on) return
    n = size(names)
    if (allocated(rep_name)) deallocate(rep_name, rep_order)
    allocate(rep_name(n), rep_order(n))
    do m = 1, n
      rep_name(m) = trim(names(m))
      rep_order(m) = m
    enddo
    do m = 2, n                     ! insertion sort by the CPU index
      tmp = rep_order(m)
      l = m - 1
      do while (l >= 1)
        if (order(rep_order(l)) <= order(tmp)) exit
        rep_order(l + 1) = rep_order(l)
        l = l - 1
      enddo
      rep_order(l + 1) = tmp
    enddo
    nrep = 0
  end subroutine passive_limit_init

  ! ------------------------------------------------------------- report counters
  DEVICE_ATTR
  subroutine rep_flush(itr, path, ntr, n1, n2, n3, nek, whk, rmn, rn, re, rw, rm_)
    ! Add a thread's limited cells (n1/n2/n3 per third of the levels, nek empty, withheld whk, smallest R rmn)
    ! to the counters of tracer itr and path
    integer(ip), intent(in) :: itr, path, ntr
    integer(8), intent(in) :: n1, n2, n3, nek
    real(rp), intent(in) :: whk, rmn
    integer(8), intent(inout) :: rn(3, ntr, 2), re(ntr, 2)
    real(rp), intent(inout) :: rw(ntr, 2), rm_(ntr, 2)
#ifdef USE_CUDA
    integer(8) :: o8
    real(rp) :: o
    if (n1 > 0) o8 = atomicadd(rn(1, itr, path), n1)
    if (n2 > 0) o8 = atomicadd(rn(2, itr, path), n2)
    if (n3 > 0) o8 = atomicadd(rn(3, itr, path), n3)
    if (nek > 0) o8 = atomicadd(re(itr, path), nek)
    if (n1 + n2 + n3 > 0) then
      o = atomicadd(rw(itr, path), whk)
      o = atomicmin(rm_(itr, path), rmn)
    endif
#else
    rn(1, itr, path) = rn(1, itr, path) + n1
    rn(2, itr, path) = rn(2, itr, path) + n2
    rn(3, itr, path) = rn(3, itr, path) + n3
    re(itr, path) = re(itr, path) + nek
    if (n1 + n2 + n3 > 0) then
      rw(itr, path) = rw(itr, path) + whk
      rm_(itr, path) = min(rm_(itr, path), rmn)
    endif
#endif
  end subroutine rep_flush

  DEVICE_ATTR
  function ratio_of(q_area, cff, cpos) result(r)
    ! posdef_ratio: R = 1 if Q = cff*q_area <= cpos, else cpos/Q
    real(rp), value :: q_area, cff, cpos
    real(rp) :: r, q
    q = cff * q_area
    if (q <= cpos) then
      r = 1.0_rp
    else
      r = cpos / q
    endif
  end function ratio_of

  DEVICE_ATTR
  function lim_outflow(fxw, fxe, fes, fen, fzt, fzb) result(q)
    ! the parts of the six face fluxes that leave the cell, per area
    real(rp), value :: fxw, fxe, fes, fen, fzt, fzb
    real(rp) :: q
    q = max(fxe, 0.0_rp) + max(-fxw, 0.0_rp) + max(fen, 0.0_rp) + max(-fes, 0.0_rp) &
        + max(fzt, 0.0_rp) + max(-fzb, 0.0_rp)
  end function lim_outflow

  DEVICE_ATTR
  subroutine lim_ratio_report(q, c, dtpp, dtp, rep, k, nz, r, n1, n2, n3, nek, whk, rmn)
    ! Mode 1 of one cell and level, from the outflow q and the content c: R and the report
    ! counters
    real(rp), value :: q, c, dtpp, dtp
    logical, value :: rep
    integer(ip), value :: k, nz
    real(rp), intent(out) :: r
    integer(8), intent(inout) :: n1, n2, n3, nek
    real(rp), intent(inout) :: whk, rmn
    real(rp) :: cpos
    integer(ip) :: kb
    cpos = max(c, 0.0_rp) * posdef_margin
    r = ratio_of(q, dtpp, cpos)
    if (rep .and. r < 1.0_rp) then
      kb = min(3, 1 + (3 * (nz - k)) / nz)
      if (kb == 1) then
        n1 = n1 + 1_8
      elseif (kb == 2) then
        n2 = n2 + 1_8
      else
        n3 = n3 + 1_8
      endif
      if (r == 0.0_rp) nek = nek + 1_8           ! R = 0 only for content <= 0
      whk = whk + (1.0_rp - r) * dtp * q
      rmn = min(rmn, r)
    endif
  end subroutine lim_ratio_report

  DEVICE_ATTR
  function lim_apply(c, dtpp, fxw, fxe, fes, fen, fzt, fzb, rc, rxw, rxe, rys, ryn, rup, rdn, ktop, kbot) result(v)
    ! Mode 2 of one cell and level: the content c minus the divergence of the six face fluxes, each times the R of
    ! its donor cell (the flux sign picks the donor). rup and rdn are the R of the cells above and below, read
    ! only where those exist (ktop: k < nz, kbot: k > 1); the top and bottom faces are zero, unlimited.
    real(rp), value :: c, dtpp, fxw, fxe, fes, fen, fzt, fzb, rc, rxw, rxe, rys, ryn, rup, rdn
    logical, value :: ktop, kbot
    real(rp) :: v, fup, fdn
    if (ktop) then
      fup = fzt * merge(rc, rup, fzt > 0.0_rp)
    else
      fup = fzt
    endif
    if (kbot) then
      fdn = fzb * merge(rdn, rc, fzb > 0.0_rp)
    else
      fdn = fzb
    endif
    v = c - dtpp * ( &
         fxe * merge(rc, rxe, fxe > 0.0_rp) - fxw * merge(rxw, rc, fxw > 0.0_rp) &
         + fen * merge(rc, ryn, fen > 0.0_rp) - fes * merge(rys, rc, fes > 0.0_rp) &
         + fup - fdn)
  end function lim_apply

  ! ------------------------------------------------- advection faces, one thread per (tracer, wet column, levels)
  DEVICE_ATTR
  subroutine lim_face_col(hs, ctr, itr, ci, i, j, k0, k1, dtp, ntr, nx, ny, is, ie, js, je, nz, &
                          west, east, south, north, tps, nbt_, ncl, nwet_, &
                          Hz_, We_, FlxU_, FlxV_, umask_, vmask_, rmask_, lc, fl)
    ! Levels k0:k1 of wet column ci: the corrector faces from tps (slot nrhs for UP3 + U3/C4, slot nstp for
    ! HSIMT) stored once in fl, in the layout lim_stored_col reads: the west u face and the south v face of the
    ! cell, and the face above level k (k < nz), all in the advective sign; at i = nx and j = ny also the east
    ! and north faces, into the halo column that cell does not own (none if that column is land: the face is
    ! masked). The faces are up3_col's (stencil, masks, edge codes, up3_faces) and vflux_face (hsimt_fx, hsimt_fy,
    ! hsimt_fz with hs); both cells that share a face form it from identical operands, so one of them stores it.
    ! The 3-D arrays are addressed through flat 64-bit offsets as in up3_col; tps has the layout (ntr, 0:ncl, nz).
    integer(ip), intent(in) :: ctr, itr, ci, i, j, k0, k1, ntr, nx, ny, is, ie, js, je, nz
    integer(ip), intent(in) :: west, east, south, north, ncl, nwet_
    logical, intent(in) :: hs, lc
    real(rp), intent(in) :: dtp
    integer(ip), intent(in) :: nbt_(8, nwet_)
    real(pp), intent(in) :: tps(*)
    real(rp), intent(inout) :: fl(ntr, 0:ncl, nz, 3)
    real(rp), intent(in) :: Hz_(is:ie, js:je, nz), We_(is:ie, js:je, 0:nz)
    real(rp), intent(in) :: FlxU_(is:ie, js:je, nz), FlxV_(is:ie, js:je, nz)
    real(rp), intent(in) :: umask_(is:ie, js:je), vmask_(is:ie, js:je), rmask_(is:ie, js:je)
    real(rp) :: rm, t0, xm2, xm1, xp1, xp2, ym2, ym1, yp1, yp2, zm1, zp1, zp2
    real(rp) :: um0, um1, um2, um3, vm0, vm1, vm2, vm3, fu1, fu2, fv1, fv2
    real(rp) :: fxw, fxe, fes, fen, fzt
    logical :: wedge, eedge, sedge, nedge, bu0, bu1, bu2, bu3, bv0, bv1, bv2, bv3, ow, oe, os, on
    logical :: brw, brc, bre, brs, brn
    integer(ip) :: nb8(8), k, ce, cn
    integer(8) :: tk, ts0, o1, o2, o3, o4, o5, o6, o7, o8
    call stencil_cols(ci, i, nx, ncl, nwet_, nbt_, nb8)
    ce = nb8(3); cn = nb8(7)
    rm = rmask_(i, j)
    um0 = umask_(i - 1, j); um1 = umask_(i, j); um2 = umask_(i + 1, j); um3 = umask_(i + 2, j)
    vm0 = vmask_(i, j - 1); vm1 = vmask_(i, j); vm2 = vmask_(i, j + 1); vm3 = vmask_(i, j + 2)
    bu0 = um0 > 0.5_rp; bu1 = um1 > 0.5_rp; bu2 = um2 > 0.5_rp; bu3 = um3 > 0.5_rp
    bv0 = vm0 > 0.5_rp; bv1 = vm1 > 0.5_rp; bv2 = vm2 > 0.5_rp; bv3 = vm3 > 0.5_rp
    if (.not. lc) then   ! um*, vm* only scale the curvature terms of up3_faces from here
      um0 = 1.0_rp; um1 = 1.0_rp; um2 = 1.0_rp; um3 = 1.0_rp
      vm0 = 1.0_rp; vm1 = 1.0_rp; vm2 = 1.0_rp; vm3 = 1.0_rp
    endif
    brw = rmask_(i - 1, j) > 0.5_rp; brc = rm > 0.5_rp; bre = rmask_(i + 1, j) > 0.5_rp
    brs = rmask_(i, j - 1) > 0.5_rp; brn = rmask_(i, j + 1) > 0.5_rp
    wedge = (west >= 1 .and. i == 1)
    eedge = (east >= 1 .and. i == nx)
    sedge = (south >= 1 .and. j == 1)
    nedge = (north >= 1 .and. j == ny)
    ow = (west == 2 .and. i == 1)
    oe = (east == 2 .and. i == nx)
    os = (south == 2 .and. j == 1)
    on = (north == 2 .and. j == ny)
    tk = int(ntr, 8) * int(ncl + 1, 8)
    ts0 = int(itr, 8) + int(ntr, 8) * int(ci, 8) + tk * int(k0 - 1, 8)
    o1 = int(ntr, 8) * int(nb8(1) - ci, 8); o2 = int(ntr, 8) * int(nb8(2) - ci, 8)
    o3 = int(ntr, 8) * int(nb8(3) - ci, 8); o4 = int(ntr, 8) * int(nb8(4) - ci, 8)
    o5 = int(ntr, 8) * int(nb8(5) - ci, 8); o6 = int(ntr, 8) * int(nb8(6) - ci, 8)
    o7 = int(ntr, 8) * int(nb8(7) - ci, 8); o8 = int(ntr, 8) * int(nb8(8) - ci, 8)
    fxe = 0.0_rp; fen = 0.0_rp; fzt = 0.0_rp
    do k = k0, k1
      t0 = real(tps(ts0), rp)
      xm2 = real(tps(ts0 + o1), rp); xm1 = real(tps(ts0 + o2), rp)
      xp1 = real(tps(ts0 + o3), rp); xp2 = real(tps(ts0 + o4), rp)
      ym2 = real(tps(ts0 + o5), rp); ym1 = real(tps(ts0 + o6), rp)
      yp1 = real(tps(ts0 + o7), rp); yp2 = real(tps(ts0 + o8), rp)
      ! levels k-1..k+2, clamped: the vertical face ignores the ones it does not need
      zm1 = real(tps(ts0 - tk * int(min(1, k - 1), 8)), rp)
      zp1 = real(tps(ts0 + tk * int(min(1, nz - k), 8)), rp); zp2 = real(tps(ts0 + tk * int(min(2, nz - k), 8)), rp)
      if (hs) then
        fxw = hsimt_fx(i, j, k, xm2, xm1, t0, xp1, west, east, nx, dtp)
        fes = hsimt_fy(i, j, k, ym2, ym1, t0, yp1, south, north, ny, dtp)
        if (i == nx) fxe = hsimt_fx(i + 1, j, k, xm1, t0, xp1, xp2, west, east, nx, dtp)
        if (j == ny) fen = hsimt_fy(i, j + 1, k, ym1, t0, yp1, yp2, south, north, ny, dtp)
        if (k < nz) fzt = hsimt_fz(i, j, k, nz, zm1, t0, zp1, zp2, dtp)
      else
        fu1 = FlxU_(i, j, k); fu2 = FlxU_(i + 1, j, k)
        fv1 = FlxV_(i, j, k); fv2 = FlxV_(i, j + 1, k)
        call up3_faces(t0, xm2, xm1, xp1, xp2, ym2, ym1, yp1, yp2, wedge, eedge, sedge, nedge, &
                       um0, um1, um2, um3, vm0, vm1, vm2, vm3, bu0, bu1, bu2, bu3, bv0, bv1, bv2, bv3, &
                       brw, brc, bre, brs, brn, fu1, fu2, fv1, fv2, ow, oe, os, on, fxw, fxe, fes, fen)
        if (k < nz) fzt = vflux_face(k, nz, ctr, rm, We_(i, j, k), zm1, t0, zp1, zp2, &
                                     Hz_(i, j, max(k - 1, 1)), Hz_(i, j, k), Hz_(i, j, k + 1), Hz_(i, j, min(k + 2, nz)))
      endif
      fl(itr, ci, k, 1) = fxw
      fl(itr, ci, k, 2) = fes
      if (k < nz) fl(itr, ci, k, 3) = fzt
      if (i == nx .and. ce > 0) fl(itr, ce, k, 1) = fxe
      if (j == ny .and. cn > 0) fl(itr, cn, k, 2) = fen
      ts0 = ts0 + tk
    enddo
  end subroutine lim_face_col

  ! ------------------------------------------- advection from stored face fluxes (lim_fl or MPDATA's md_fl)
  DEVICE_ATTR
  subroutine lim_stored_col(mode, rep, itr, ci, i, j, k0, k1, dtp, ntr, nx, ny, nz, ncl, nwet_, nbt_, fl, tpn, rl, &
                            rn, re, rw, rm_)
    ! The limiter on stored face fluxes: fl(:, :, :, 1) is the u flux of the west face of each cell,
    ! fl(.., 2) the v flux of its south face, fl(.., 3) the flux through the face above level k (zero above the
    ! top level), all in the advective sign. A face has one stored value, read by both cells that share it (the
    ! east and north faces of a cell are the west and south faces of its neighbours, nbt_ columns 3 and 7; column
    ! 0, land, holds zeros). Mode 1: R into rl from the content in tpn, with the report counters and the posdef
    ! sums. Mode 2: the limited divergence subtracted from tpn.
    integer(ip), intent(in) :: mode, itr, ci, i, j, k0, k1, ntr, nx, ny, nz, ncl, nwet_
    logical, intent(in) :: rep
    real(rp), intent(in) :: dtp
    integer(ip), intent(in) :: nbt_(8, nwet_)
    real(rp), intent(in) :: fl(ntr, 0:ncl, nz, 3)
    real(pp), intent(inout) :: tpn(ntr, 0:ncl, nz)
    real(rp), intent(inout) :: rl(ntr, 0:ncl, nz)
    integer(8), intent(inout) :: rn(3, ntr, 2), re(ntr, 2)
    real(rp), intent(inout) :: rw(ntr, 2), rm_(ntr, 2)
    real(rp) :: dtpp, q, r, whk, rmn, rc, rxw, rxe, rys, ryn, rup, rdn
    real(rp) :: fxw, fxe, fes, fen, fzt, fzb
    integer(8) :: n1, n2, n3, nek
    integer(ip) :: k, cw, ce, cs, cn
    cw = nbt_(2, ci); ce = nbt_(3, ci); cs = nbt_(6, ci); cn = nbt_(7, ci)
    dtpp = dtp * pm(i, j) * pn(i, j)
    n1 = 0_8; n2 = 0_8; n3 = 0_8; nek = 0_8; whk = 0.0_rp; rmn = 1.0_rp
    do k = k0, k1
      fxw = fl(itr, ci, k, 1); fxe = fl(itr, ce, k, 1)
      fes = fl(itr, ci, k, 2); fen = fl(itr, cn, k, 2)
      fzt = 0.0_rp
      fzb = 0.0_rp
      if (k < nz) fzt = fl(itr, ci, k, 3)
      if (k > 1) fzb = fl(itr, ci, k - 1, 3)
      if (mode == 1) then
        q = lim_outflow(fxw, fxe, fes, fen, fzt, fzb)
        call lim_ratio_report(q, real(tpn(itr, ci, k), rp), dtpp, dtp, rep, k, nz, r, n1, n2, n3, nek, whk, rmn)
        rl(itr, ci, k) = r
      else
        rc = rl(itr, ci, k)
        rxw = rl(itr, cw, k); rxe = rl(itr, ce, k); rys = rl(itr, cs, k); ryn = rl(itr, cn, k)
        rup = rc; rdn = rc
        if (k < nz) rup = rl(itr, ci, k + 1)
        if (k > 1) rdn = rl(itr, ci, k - 1)
        tpn(itr, ci, k) = real(lim_apply(real(tpn(itr, ci, k), rp), dtpp, fxw, fxe, fes, fen, fzt, fzb, rc, rxw, rxe, &
                                         rys, ryn, rup, rdn, k < nz, k > 1), pp)
      endif
    enddo
    if (mode == 1 .and. rep) call rep_flush(itr, 1_ip, ntr, n1, n2, n3, nek, whk, rmn, rn, re, rw, rm_)
  end subroutine lim_stored_col

  ! ------------------------------------------------ lateral diffusion, one thread per (tracer, cell)
  DEVICE_ATTR
  subroutine lim_mix_point(mode, rep, itr, ci, i, j, k, nr, nn, dtl, ntr, is, ie, js, je, nz, &
                           tp_, rl, nbt_, ncl, nwet_, Hz_, pm_, pn_, pmon_u_, pnom_v_, umask_, vmask_, sp_, tnu_, &
                           rn, re, rw, rm_)
    ! t3dmix_point with the limiter. mode 1: R of the cell into rl from the diffusive fluxes of slot nr (negated to
    ! the advective sign) and the content Hz*tp(nn). mode 2: update slot nn with each flux times the R of its donor.
    ! One thread is one cell, so a limited cell makes one rep_flush (one set of atomics); limited cells are rare and
    ! batching would cost registers (lim_mix_kernel already needs launch_bounds(128, 2)).
    integer(ip), intent(in) :: mode, itr, ci, i, j, k, nr, nn, ntr, is, ie, js, je, nz, ncl, nwet_
    logical, intent(in) :: rep
    real(rp), intent(in) :: dtl
    integer(ip), intent(in) :: nbt_(8, nwet_)
    real(pp), intent(inout) :: tp_(ntr, 0:ncl, nz, 3)
    real(rp), intent(inout) :: rl(ntr, 0:ncl, nz)
    real(rp), intent(in) :: Hz_(is:ie, js:je, nz), pm_(is:ie, js:je), pn_(is:ie, js:je)
    real(rp), intent(in) :: pmon_u_(is:ie, js:je), pnom_v_(is:ie, js:je), umask_(is:ie, js:je), vmask_(is:ie, js:je)
    real(rp), intent(in) :: sp_(is:ie, js:je), tnu_(ntr)
    integer(8), intent(inout) :: rn(3, ntr, 2), re(ntr, 2)
    real(rp), intent(inout) :: rw(ntr, 2), rm_(ntr, 2)
    real(rp) :: fxw, fxe, fes, fen, gxw, gxe, ges, gen, q, cpos, r, cff, rc
    integer(8) :: n1, n2, n3, nek
    integer(ip) :: kb
    call t3dmix_faces(itr, ci, i, j, k, nr, ntr, is, ie, js, je, nz, 3_ip, &
                      tp_, nbt_, ncl, nwet_, Hz_, pmon_u_, pnom_v_, umask_, vmask_, sp_, tnu_, fxw, fxe, fes, fen)
    gxw = -fxw; gxe = -fxe; ges = -fes; gen = -fen
    if (mode == 1) then
      cff = dtl * pm_(i, j) * pn_(i, j)
      q = max(gxe, 0.0_rp) + max(-gxw, 0.0_rp) + max(gen, 0.0_rp) + max(-ges, 0.0_rp)
      cpos = max(real(tp_(itr, ci, k, nn), rp) * Hz_(i, j, k), 0.0_rp) * posdef_margin
      r = ratio_of(q, cff, cpos)
      rl(itr, ci, k) = r
      if (rep .and. r < 1.0_rp) then
        kb = min(3, 1 + (3 * (nz - k)) / nz)
        n1 = 0_8; n2 = 0_8; n3 = 0_8; nek = 0_8
        if (kb == 1) then
          n1 = 1_8
        elseif (kb == 2) then
          n2 = 1_8
        else
          n3 = 1_8
        endif
        if (r == 0.0_rp) nek = 1_8
        call rep_flush(itr, 2_ip, ntr, n1, n2, n3, nek, (1.0_rp - r) * dtl * q, r, rn, re, rw, rm_)
      endif
    else
      rc = rl(itr, ci, k)
      tp_(itr, ci, k, nn) = real(real(tp_(itr, ci, k, nn), rp) - dtl * pm_(i, j) * pn_(i, j) * ( &
           gxe * merge(rc, rl(itr, nbt_(3, ci), k), gxe > 0.0_rp) - gxw * merge(rl(itr, nbt_(2, ci), k), rc, gxw > 0.0_rp) &
           + gen * merge(rc, rl(itr, nbt_(7, ci), k), gen > 0.0_rp) - ges * merge(rl(itr, nbt_(6, ci), k), rc, ges > 0.0_rp)) &
           / max(Hz_(i, j, k), 1.0e-30_rp), pp)
    endif
  end subroutine lim_mix_point

#ifdef USE_CUDA
  attributes(global) launch_bounds(128, 2) subroutine lim_face_kernel(hs, ctr, nwet_, nlev, wet_i_, wet_j_, dtp, ntr, &
                                  nx, ny, nz, is, ie, js, je, west, east, south, north, tps, nbt_, ncl, &
                                  Hz_, We_, FlxU_, FlxV_, umask_, vmask_, rmask_, lc, fl)
    ! block (ntr, cells), grid (cells, level blocks of nlev), as hsimt_kernel (128, 2: the face functions are not
    ! inlined and need many registers)
    integer(ip), value :: ctr, nwet_, nlev, ntr, nx, ny, nz, is, ie, js, je, west, east, south, north, ncl
    logical, value :: hs, lc
    real(rp), value :: dtp
    integer(ip), device, intent(in) :: wet_i_(*), wet_j_(*)
    integer(ip), device, intent(in) :: nbt_(8, nwet_)
    real(pp), device, intent(in) :: tps(ntr, 0:ncl, nz)
    real(rp), device, intent(inout) :: fl(ntr, 0:ncl, nz, 3)
    real(rp), device, intent(in) :: Hz_(is:ie, js:je, nz), We_(is:ie, js:je, 0:nz)
    real(rp), device, intent(in) :: FlxU_(is:ie, js:je, nz), FlxV_(is:ie, js:je, nz)
    real(rp), device, intent(in) :: umask_(is:ie, js:je), vmask_(is:ie, js:je), rmask_(is:ie, js:je)
    integer(ip) :: cc, k0, k1
    cc = (blockIdx%x - 1) * blockDim%y + threadIdx%y
    if (cc > nwet_) return
    k0 = (blockIdx%y - 1) * nlev + 1
    k1 = min(k0 + nlev - 1, nz)
    call lim_face_col(hs, ctr, threadIdx%x, cc, wet_i_(cc), wet_j_(cc), k0, k1, dtp, ntr, nx, ny, is, ie, js, je, nz, &
                      west, east, south, north, tps, nbt_, ncl, nwet_, &
                      Hz_, We_, FlxU_, FlxV_, umask_, vmask_, rmask_, lc, fl)
  end subroutine lim_face_kernel

  attributes(global) launch_bounds(128, 2) subroutine lim_stored_kernel(mode, rep, nwet_, nlev, wet_i_, wet_j_, dtp, ntr, &
                                  nx, ny, nz, ncl, tpn, rl, nbt_, fl, rn, re, rw, rm_)
    ! block (ntr, cells), grid (cells, level blocks of nlev), as lim_face_kernel
    integer(ip), value :: mode, nwet_, nlev, ntr, nx, ny, nz, ncl
    logical, value :: rep
    real(rp), value :: dtp
    integer(ip), device, intent(in) :: wet_i_(*), wet_j_(*)
    integer(ip), device, intent(in) :: nbt_(8, nwet_)
    real(rp), device, intent(in) :: fl(ntr, 0:ncl, nz, 3)
    real(pp), device, intent(inout) :: tpn(ntr, 0:ncl, nz)
    real(rp), device, intent(inout) :: rl(ntr, 0:ncl, nz)
    integer(8), device, intent(inout) :: rn(3, ntr, 2), re(ntr, 2)
    real(rp), device, intent(inout) :: rw(ntr, 2), rm_(ntr, 2)
    integer(ip) :: cc, k0, k1
    cc = (blockIdx%x - 1) * blockDim%y + threadIdx%y
    if (cc > nwet_) return
    k0 = (blockIdx%y - 1) * nlev + 1
    k1 = min(k0 + nlev - 1, nz)
    call lim_stored_col(mode, rep, threadIdx%x, cc, wet_i_(cc), wet_j_(cc), k0, k1, dtp, ntr, nx, ny, nz, ncl, nwet_, nbt_, fl, &
                        tpn, rl, rn, re, rw, rm_)
  end subroutine lim_stored_kernel

  attributes(global) launch_bounds(128, 2) subroutine lim_mix_kernel(mode, rep, nel, nwet_, nmx, mixc_, wet_i_, wet_j_, &
                                  nr, nn, dtl, ntr, nz, is, ie, js, je, tp_, rl, nbt_, ncl, &
                                  Hz_, pm_, pn_, pmon_u_, pnom_v_, umask_, vmask_, sp_, tnu_, rn, re, rw, rm_)
    ! one thread per (tracer, cell of the mix map, level), as t3dmix_kernel
    integer(ip), value :: mode, nel, nwet_, nmx, nr, nn, ntr, nz, is, ie, js, je, ncl
    logical, value :: rep
    real(rp), value :: dtl
    integer(ip), device, intent(in) :: mixc_(*), wet_i_(*), wet_j_(*)
    integer(ip), device, intent(in) :: nbt_(8, nwet_)
    real(pp), device, intent(inout) :: tp_(ntr, 0:ncl, nz, 3)
    real(rp), device, intent(inout) :: rl(ntr, 0:ncl, nz)
    real(rp), device, intent(in) :: Hz_(is:ie, js:je, nz), pm_(is:ie, js:je), pn_(is:ie, js:je)
    real(rp), device, intent(in) :: pmon_u_(is:ie, js:je), pnom_v_(is:ie, js:je), umask_(is:ie, js:je), vmask_(is:ie, js:je)
    real(rp), device, intent(in) :: sp_(is:ie, js:je), tnu_(ntr)
    integer(8), device, intent(inout) :: rn(3, ntr, 2), re(ntr, 2)
    real(rp), device, intent(inout) :: rw(ntr, 2), rm_(ntr, 2)
    integer(ip) :: tid, c, cc, itr, i, j, k
    tid = (blockIdx%x - 1) * blockDim%x + threadIdx%x
    if (tid > nel) return
    itr = mod(tid - 1, ntr) + 1; c = (tid - 1) / ntr
    cc = mixc_(mod(c, nmx) + 1); k = c / nmx + 1
    i = wet_i_(cc); j = wet_j_(cc)
    call lim_mix_point(mode, rep, itr, cc, i, j, k, nr, nn, dtl, ntr, is, ie, js, je, nz, &
                       tp_, rl, nbt_, ncl, nwet_, Hz_, pm_, pn_, pmon_u_, pnom_v_, umask_, vmask_, sp_, tnu_, &
                       rn, re, rw, rm_)
  end subroutine lim_mix_kernel
#endif

  ! ------------------------------------------------------------------ launchers
  subroutine passive_limit_adv_run(tp, ntr, hs, ts, nn, dtp, ctr)
    ! The limited corrector update of slot nn (/= ts): horizontal and vertical advection of the faces of slot ts
    ! (hs: HSIMT, ts = nstp; else UP3 + U3/C4 with ctr = 1 for C4, ts = nrhs), content in slot nn (Hz*t plus CDR
    ! sources). The faces are formed once into lim_fl (lim_face_col), then limited and applied from there
    ! (passive_limit_stored_run). Collective (the exchange of R): every rank calls it, also one without wet columns.
    integer(ip), intent(in) :: ntr, ts, nn, ctr
    real(pp), WORK_ATTR intent(inout) :: tp(ntr, 0:ntpcol, decomp%nz, 3)
    logical, intent(in) :: hs
    real(rp), intent(in) :: dtp
    integer(ip) :: nx, ny, nz, is, ie, js, je, west, east, south, north
#ifdef USE_CUDA
    integer(ip) :: ncb
    type(dim3) :: grid, block
#else
    integer(ip) :: itr, c
#endif
    nx = decomp%nx; ny = decomp%ny; nz = decomp%nz
    is = decomp%is; ie = decomp%ie; js = decomp%js; je = decomp%je
    call open_edge_codes(west, east, south, north)
    if (.not. allocated(lim_fl)) error stop 'passive_limit_adv_run: no face-flux array (passive_limit_alloc)'
    if (nwet > 0) then
#ifdef USE_CUDA
      if (ntr > 128) error stop 'passive_limit_adv_run: ntr > 128 (kernel block size)'
      ncb = max(1_ip, 128_ip / ntr)
      block = dim3(ntr, ncb, 1)
      grid = dim3((nwet + ncb - 1) / ncb, (nz + HLEV - 1) / HLEV, 1)
      call lim_face_kernel<<<grid, block>>>(hs, ctr, nwet, HLEV, wet_i, wet_j, dtp, ntr, &
           nx, ny, nz, is, ie, js, je, west, east, south, north, tp(1, 0, 1, ts), tpnb, &
           ntpcol, Hz, We, FlxU, FlxV, umask, vmask, rmask, land_curv_on, lim_fl)
#else
      do c = 1, nwet; do itr = 1, ntr
        call lim_face_col(hs, ctr, itr, c, wet_i(c), wet_j(c), 1_ip, nz, dtp, ntr, nx, ny, is, ie, js, je, nz, &
             west, east, south, north, tp(1, 0, 1, ts), tpnb, ntpcol, nwet, &
             Hz, We, FlxU, FlxV, umask, vmask, rmask, land_curv_on, lim_fl)
      enddo; enddo
#endif
    endif
    call passive_limit_stored_run(tp, ntr, lim_fl, nn, dtp)
  end subroutine passive_limit_adv_run

  subroutine passive_limit_stored_run(tp, ntr, fl, nn, dtp)
    ! The limited corrector update of slot nn from stored total face fluxes (lim_fl, or mpdata_mod md_fl with
    ! MPDATA): content in slot nn (Hz*t plus CDR sources). Collective like passive_limit_adv_run (the exchange of R).
    integer(ip), intent(in) :: ntr, nn
    real(pp), WORK_ATTR intent(inout) :: tp(ntr, 0:ntpcol, decomp%nz, 3)
    real(rp), WORK_ATTR intent(in) :: fl(ntr, 0:ntpcol, decomp%nz, 3)
    real(rp), intent(in) :: dtp
    integer(ip) :: nz, mode
    logical :: rep
#ifdef USE_CUDA
    integer(ip) :: ncb
    type(dim3) :: grid, block
#else
    integer(ip) :: itr, c
#endif
    nz = decomp%nz
    rep = posdef_rep_on
#ifdef USE_CUDA
    if (ntr > 128) error stop 'passive_limit_stored_run: ntr > 128 (kernel block size)'
    ncb = max(1_ip, 128_ip / ntr)
    block = dim3(ntr, ncb, 1)
    grid = dim3((max(nwet, 1_ip) + ncb - 1) / ncb, (nz + HLEV - 1) / HLEV, 1)
#endif
    do mode = 1, 2
      if (nwet > 0) then
#ifdef USE_CUDA
        call lim_stored_kernel<<<grid, block>>>(mode, rep, nwet, HLEV, wet_i, wet_j, dtp, ntr, decomp%nx, decomp%ny, nz, ntpcol, &
             tp(1, 0, 1, nn), rlim, tpnb, fl, rn_d, re_d, rw_d, rm_d)
#else
        do c = 1, nwet; do itr = 1, ntr
          call lim_stored_col(mode, rep, itr, c, wet_i(c), wet_j(c), 1_ip, nz, dtp, ntr, decomp%nx, decomp%ny, nz, ntpcol, nwet, tpnb, fl, &
               tp(1, 0, 1, nn), rlim, rn_d, re_d, rw_d, rm_d)
        enddo; enddo
#endif
      endif
      if (mode == 1) call halo_fill_rlim(rlim, ntr)
    enddo
  end subroutine passive_limit_stored_run

  subroutine passive_limit_t3dmix_run(tp, ntr, nr, nn, dtl, tnu)
    ! The limited lateral diffusion of slot nn from the fluxes of slot nr. Collective like passive_limit_adv_run:
    ! the ranks agree on whether any tracer diffuses (diff_any), and then all exchange R, also one whose mix
    ! map is empty.
    integer(ip), intent(in) :: ntr, nr, nn
    real(pp), WORK_ATTR intent(inout) :: tp(ntr, 0:ntpcol, decomp%nz, 3)
    real(rp), intent(in) :: dtl
    real(rp), WORK_ATTR intent(in) :: tnu(ntr)
    integer(ip) :: nz, is, ie, js, je, nel, mode
    logical :: rep
#ifndef USE_CUDA
    integer(ip) :: itr, c, k
#endif
    if (.not. diff_any) return
    nz = decomp%nz
    is = decomp%is; ie = decomp%ie; js = decomp%js; je = decomp%je
    rep = posdef_rep_on
    nel = ntr * nmix * nz
    do mode = 1, 2
      if (nel > 0) then
#ifdef USE_CUDA
        call lim_mix_kernel<<<(nel + 127) / 128, 128>>>(mode, rep, nel, nwet, nmix, mixc, wet_i, wet_j, nr, nn, dtl, &
             ntr, nz, is, ie, js, je, tp, rlim, tpnb, ntpcol, Hz, pm, pn, pmon_u, pnom_v, umask, vmask, diff2_sp, tnu, &
             rn_d, re_d, rw_d, rm_d)
#else
        do k = 1, nz; do c = 1, nmix; do itr = 1, ntr
          call lim_mix_point(mode, rep, itr, mixc(c), wet_i(mixc(c)), wet_j(mixc(c)), k, nr, nn, dtl, ntr, is, ie, js, je, &
               nz, tp, rlim, tpnb, ntpcol, nwet, Hz, pm, pn, pmon_u, pnom_v, umask, vmask, diff2_sp, tnu, &
               rn_d, re_d, rw_d, rm_d)
        enddo; enddo; enddo
#endif
      endif
      if (mode == 1) call halo_fill_rlim(rlim, ntr)
    enddo
  end subroutine passive_limit_t3dmix_run

  ! ------------------------------------------------------------------ daily report
  subroutine posdef_report_step()
    ! report_posdef_limit: every step (after t3dmix); once a model day of steps, sum the counters over the ranks,
    ! print them (rank 0) and reset them. Collective. A no-op when the report is off.
    integer(ip) :: nsteps_day, path, m, itp, ntr
    integer(8), allocatable :: hn(:, :, :), he(:, :)
    real(rp), allocatable :: hw(:, :), hm(:, :), x(:), gx(:), gmin(:, :)
    integer(ip) :: nn3, ne, nw
    character(len=17), parameter :: pname(2) = [character(len=17) :: 'advection', 'lateral diffusion']
    if (.not. posdef_rep_on) return
    nrep = nrep + 1
    nsteps_day = max(1, nint(86400.0_rp / dt))
    if (mod(nrep, nsteps_day) /= 0) return
    ntr = ntr_rep
    call sync_arch()
    allocate(hn(3, ntr, 2), he(ntr, 2), hw(ntr, 2), hm(ntr, 2), gmin(ntr, 2))
    hn = rn_d; he = re_d; hw = rw_d; hm = rm_d
    nn3 = 3 * ntr * 2; ne = ntr * 2; nw = ntr * 2
    allocate(x(nn3 + ne + nw), gx(nn3 + ne + nw))
    x(1:nn3) = real(reshape(hn, [nn3]), rp)
    x(nn3 + 1:nn3 + ne) = real(reshape(he, [ne]), rp)
    x(nn3 + ne + 1:nn3 + ne + nw) = reshape(hw, [nw])
    call comm_reduce_sum(nn3 + ne + nw, x, gx)
    call comm_allreduce_min(ne, reshape(hm, [ne]), gmin)
    if (comm_rank() == 0) then
      hn = nint(reshape(gx(1:nn3), [3, ntr, 2]), 8)
      he = nint(reshape(gx(nn3 + 1:nn3 + ne), [ntr, 2]), 8)
      hw = reshape(gx(nn3 + ne + 1:nn3 + ne + nw), [ntr, 2])
      do path = 1, 2
        if (path == 2 .and. .not. diff_any) cycle
        write(*,'(1x,A,I0,A,I0,A,ES10.3)') 'positivity limiter ('//trim(pname(path))//'), last ', &
             nsteps_day, ' steps: limited tracer-cells ', sum(hn(:, :, path)), ', min R ', minval(gmin(:, path))
        do m = 1, size(rep_order)
          itp = rep_order(m)
          if (sum(hn(:, itp, path)) == 0) cycle
          write(*,'(3x,A,1x,I0,A,I0,A,I0,A,I0,A,ES10.3,A,ES10.3)') trim(rep_name(itp)), &
               hn(1, itp, path), '/', hn(2, itp, path), '/', hn(3, itp, path), &
               ' cells (top/mid/bottom third of k), ', he(itp, path), ' empty, withheld ', &
               hw(itp, path), ' (units*m3), min R ', gmin(itp, path)
        enddo
      enddo
    endif
    rn_d = 0_8; re_d = 0_8; rw_d = 0.0_rp; rm_d = 1.0_rp
    deallocate(hn, he, hw, hm, gmin, x, gx)
  end subroutine posdef_report_step

end module passive_limit_mod
