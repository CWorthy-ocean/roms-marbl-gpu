#include "mem_attr.inc"
module mpdata_mod
  ! MPDATA tracer advection (Smolarkiewicz 1983, 1984; Smolarkiewicz and Grabowski 1990; Rutgers mpdata_adiff) of
  ! ucla-roms #568 for the passive block (passive_horizontal = 'mpdata': every tracer of tp): mpdata_donor,
  ! mpdata_passes, set_edge_ghosts, adiff_velocities, adiff_fluxes and prepare_schemes_step of tracer_adv_schemes_mod, with the
  ! same constants, branches and operand order. Like HSIMT it evaluates the corrector from t(nstp) with the
  ! corrector transports FlxU, FlxV and the explicit We (hsimt_mod: hzx, ohz = 1/hzx); the implicit Wi part is left
  ! to the implicit vertical solve (passive_column_run with vadv = .false.).
  !
  ! Per corrector step (mpdata_run):
  !   1. donor kernel: first-order upstream fluxes of t(nstp) (u and v faces from the ghost values at a domain edge,
  !      vertical We faces), stored as the first part of the total face fluxes; Ta = rmask*(t(nnew) - dt*pm*pn*
  !      div)/hzx, the content t(nnew) holding the CDR releases. River faces carry no flux here (umask = 0); the
  !      river input enters Ta through rivers_tp_ta (a rounding-level difference from the CPU's single expression),
  !      and tp(nnew) through rivers_tp after the update, as for every scheme.
  !   2. Ta at the domain-edge ghost cells = rmask*t(nstp), corners the mean of their two neighbours (set_edge_ghosts);
  !      one exchange of Ta (width 2, corners).
  !   3. per pass: the antidiffusive velocities of every stored column of the tile (halo included, as the CPU
  !      computes them there), unlimited; unless mpdata_plain the beta ratios bup, bdn and the limited velocities;
  !      then the antidiffusive fluxes, added to the stored totals, and, if more passes follow, Ta advanced by them
  !      (into a second Ta array: a thread reads its neighbours' Ta) with an exchange of Ta and of the velocities.
  !      Pass 1 takes the physical Courant numbers cu0, cv0, cw0 (tile arrays, mpdata_prepare) as pseudo-velocity,
  !      later passes the previous pass's limited velocities.
  ! The total fluxes (donor + every pass) are stored per cell, tp-shaped: west u face, south v face and the face
  ! above each level (md_fl), each face once. Both cells that share a face read that value (conservation); the
  ! cell on the tile edge also writes the east and north faces into the halo column it does not own. mpdata_apply
  ! subtracts the divergence; the positivity limiter (passive_limit_stored_run) takes the same arrays.
  !
  ! Columns. The velocity kernels run over every stored column (interior wet, halo and physical-edge ghost columns,
  ! tpcol), so the velocities exist in the halo of 2 as on the CPU; land is the shared column 0, which no kernel
  ! writes (zero; bup = bdn = 2 as the CPU's land value). A face velocity is stored in the column of the cell east
  ! (north) of the face; a face next to a land cell has umask = 0, so its velocity and flux are zero and need no
  ! storage. Diagonal neighbours are looked up in tpcol. Index ranges per face type follow the CPU's loops (md_rg).
  !
  ! Differences from the CPU, besides the river rounding: ohz = 1/max(hzx, 1e-30) (hsimt_mod) in the Courant numbers;
  ! land and halo cells outside the CPU's loop ranges are not evaluated. Scratch (tp-shaped real(rp) arrays,
  ! allocated once, only for MPDATA): Ta (2 with mpdata_iters > 1), the total fluxes (3), the velocities (3, 6 with
  ! mpdata_iters > 1), bup and bdn (2, none with mpdata_plain). So mpdata_init allocates 7 (plain, mpdata_iters 1),
  ! 9 (not plain, 1), 11 (plain, 2 or more) or 13 (not plain, 2 or more) arrays of the size of tp, in double
  ! precision. MiniPac (512x432x100, 32 MARBL tracers) on 2x2 GPUs: up to about 1.4 GB per array on the wettest
  ! tile, so up to 9.6, 12.3, 15.1 or 17.8 GB per GPU, plus the limiter's R array with passive_posdef_limit. The
  ! arrays are managed memory: more than the device holds pages and slows the run, it does not fail. mpdata_init
  ! prints the largest figure over the ranks.
  use kinds
  use decomp_mod, only: decomp
  use gpu_state
  use gpu_state, only: nwet, wet_i, wet_j
  use hsimt_mod, only: ohz, hzx_tile
  use formulas, only: apply_mask
  use halo_mod, only: halo_fill_rlim
  use rivers_mod, only: river_on, rivers_tp_ta, RIV_COR
  use tracer_adv_codes, only: mpdata_npass, mpdata_plain_on
  use comm_mod, only: comm_rank, comm_allreduce_max
#ifdef USE_CUDA
  use cudafor
  use arch_mod, only: work_stream
#endif
  implicit none
#include "cuf_launch.inc"
  private

  public :: mpdata_init, mpdata_prepare, mpdata_run, mpdata_apply
  public :: md_fl

  real(rp), parameter :: eps = 1.0e-18_rp          ! Rutgers mpdata_adiff
  real(rp), parameter :: eps2 = 1.0e-10_rp
  integer(ip), parameter :: MDLEV = 10             ! levels per thread

  ! tile arrays, tracer independent: physical Courant numbers and the land lift of the beta ratio
  real(rp), WORK_ATTR allocatable :: cu0(:,:,:), cv0(:,:,:), cw0(:,:,:), landbig(:,:)
  ! tp-shaped scratch (ntr, 0:ntpcol, nz, ...)
  real(rp), WORK_ATTR allocatable :: md_ta(:,:,:,:)      ! Ta (1 or 2 slots)
  real(rp), WORK_ATTR allocatable :: md_fl(:,:,:,:)      ! total fluxes: u (west), v (south), w (above level k)
  real(rp), WORK_ATTR allocatable :: md_va(:,:,:,:)      ! velocity set a: u, v, w
  real(rp), WORK_ATTR allocatable :: md_vb(:,:,:,:)      ! velocity set b (mpdata_iters > 1)
  real(rp), WORK_ATTR allocatable :: md_bb(:,:,:,:)      ! beta ratios bup, bdn (not mpdata_plain)
  ! column lists
  integer(ip) :: ng1 = 0, ng2 = 0
#ifdef USE_CUDA
  integer(ip), device, allocatable :: sc_i(:), sc_j(:)   ! (i, j) of every stored column
  integer(ip), device, allocatable :: g1_c(:), g1_i(:), g1_j(:), g2_c(:), g2_i(:), g2_j(:), g2_k(:)
  integer(ip), device, allocatable :: md_rg(:)           ! loop ranges (see mpdata_init)
#else
  integer(ip), allocatable :: sc_i(:), sc_j(:)
  integer(ip), allocatable :: g1_c(:), g1_i(:), g1_j(:), g2_c(:), g2_i(:), g2_j(:), g2_k(:)
  integer(ip), allocatable :: md_rg(:)
#endif

contains

  ! ------------------------------------------------------------------ set-up
  subroutine mpdata_init(ntr)
    ! After build_tp_columns and hsimt_init (alloc_passive): scratch, column lists and loop ranges
    integer(ip), intent(in) :: ntr
    integer(ip) :: is, ie, js, je, nx, ny, nz, i, j, c, n, ib0, ib1, jb0, jb1, nta
    integer(ip), allocatable :: hi(:), hj(:), l1c(:), l1i(:), l1j(:), l2c(:), l2i(:), l2j(:), l2k(:), rg(:)
    logical :: we, ee, se, ne
    real(rp) :: gb
    real(8) :: gbl(1), gbm(1)
    if (ntr > 128) then
      if (comm_rank() == 0) write(*,'(A,I0,A)') &
           'mpdata_init: MPDATA runs at most 128 passive tracers (the kernel block size); this run has ', ntr, ' tracers'
      error stop 'mpdata_init: more than 128 tracers'
    endif
    is = decomp%is; ie = decomp%ie; js = decomp%js; je = decomp%je
    nx = decomp%nx; ny = decomp%ny; nz = decomp%nz
    if (nz < 2) error stop 'mpdata_init: MPDATA needs at least two levels'
    if (.not. allocated(tpcol_h)) error stop 'mpdata_init: build_tp_columns first'
    if (.not. allocated(hzx_tile)) error stop 'mpdata_init: hsimt_init allocates hzx for MPDATA first'
    allocate(cu0(is:ie, js:je, nz), cv0(is:ie, js:je, nz), cw0(is:ie, js:je, 0:nz), landbig(is:ie, js:je))
    cu0 = 0.0_rp; cv0 = 0.0_rp; cw0 = 0.0_rp; landbig = 0.0_rp
    nta = 1
    if (mpdata_npass > 1) nta = 2
    allocate(md_ta(ntr, 0:ntpcol, nz, nta), md_fl(ntr, 0:ntpcol, nz, 3), md_va(ntr, 0:ntpcol, nz, 3))
    md_ta = 0.0_rp; md_fl = 0.0_rp; md_va = 0.0_rp
    gb = real(nta + 6, rp)
    if (mpdata_npass > 1) then
      allocate(md_vb(ntr, 0:ntpcol, nz, 3))
      md_vb = 0.0_rp
      gb = gb + 3.0_rp
    else
      allocate(md_vb(1, 0:0, 1, 1))
      md_vb = 0.0_rp
    endif
    if (.not. mpdata_plain_on) then
      allocate(md_bb(ntr, 0:ntpcol, nz, 2))
      md_bb = 0.0_rp
      md_bb(:, 0, :, :) = 2.0_rp           ! land: 2, as the CPU's beta ratio there
      gb = gb + 2.0_rp
    else
      allocate(md_bb(1, 0:0, 1, 2))
      md_bb = 0.0_rp
    endif
    gb = gb * 8.0_rp * real(ntr, rp) * real(ntpcol + 1, rp) * real(nz, rp) / 1.0e9_rp
    gbl(1) = real(gb, 8)
    call comm_allreduce_max(1, gbl, gbm)
    if (comm_rank() == 0) write(*,'(3x,A,F8.2,A)') 'MPDATA scratch per GPU (largest over the ranks): ', gbm(1), ' GB'

    ! column coordinates
    allocate(hi(max(ntpcol, 1)), hj(max(ntpcol, 1)))
    hi = 0; hj = 0
    do j = js, je
      do i = is, ie
        c = tpcol_h(i, j)
        if (c > 0) then
          hi(c) = i; hj(c) = j
        endif
      enddo
    enddo
    allocate(sc_i(max(ntpcol, 1)), sc_j(max(ntpcol, 1)))
    sc_i = hi; sc_j = hj

    ! physical-edge ghost columns (set_edge_ghosts): edges, then corners (list 2: column, i, j, kind 1..4)
    we = decomp%edge_w; ee = decomp%edge_e; se = decomp%edge_s; ne = decomp%edge_n
    allocate(l1c(2 * (nx + ny) + 4), l1i(2 * (nx + ny) + 4), l1j(2 * (nx + ny) + 4))
    allocate(l2c(4), l2i(4), l2j(4), l2k(4))
    n = 0
    if (we) then
      do j = 1, ny
        n = n + 1; l1c(n) = tpcol_h(0, j); l1i(n) = 0; l1j(n) = j
      enddo
    endif
    if (ee) then
      do j = 1, ny
        n = n + 1; l1c(n) = tpcol_h(nx + 1, j); l1i(n) = nx + 1; l1j(n) = j
      enddo
    endif
    if (se) then
      do i = 1, nx
        n = n + 1; l1c(n) = tpcol_h(i, 0); l1i(n) = i; l1j(n) = 0
      enddo
    endif
    if (ne) then
      do i = 1, nx
        n = n + 1; l1c(n) = tpcol_h(i, ny + 1); l1i(n) = i; l1j(n) = ny + 1
      enddo
    endif
    ng1 = n
    n = 0
    if (we .and. se) then
      n = n + 1; l2c(n) = tpcol_h(0, 0); l2i(n) = 0; l2j(n) = 0; l2k(n) = 1
    endif
    if (ee .and. se) then
      n = n + 1; l2c(n) = tpcol_h(nx + 1, 0); l2i(n) = nx + 1; l2j(n) = 0; l2k(n) = 2
    endif
    if (we .and. ne) then
      n = n + 1; l2c(n) = tpcol_h(0, ny + 1); l2i(n) = 0; l2j(n) = ny + 1; l2k(n) = 3
    endif
    if (ee .and. ne) then
      n = n + 1; l2c(n) = tpcol_h(nx + 1, ny + 1); l2i(n) = nx + 1; l2j(n) = ny + 1; l2k(n) = 4
    endif
    ng2 = n
    allocate(g1_c(max(ng1, 1)), g1_i(max(ng1, 1)), g1_j(max(ng1, 1)))
    allocate(g2_c(max(ng2, 1)), g2_i(max(ng2, 1)), g2_j(max(ng2, 1)), g2_k(max(ng2, 1)))
    g1_c = 0; g1_i = 0; g1_j = 0; g2_c = 0; g2_i = 0; g2_j = 0; g2_k = 0
    if (ng1 > 0) then
      g1_c(1:ng1) = l1c(1:ng1); g1_i(1:ng1) = l1i(1:ng1); g1_j(1:ng1) = l1j(1:ng1)
    endif
    if (ng2 > 0) then
      g2_c(1:ng2) = l2c(1:ng2); g2_i(1:ng2) = l2i(1:ng2); g2_j(1:ng2) = l2j(1:ng2); g2_k(1:ng2) = l2k(1:ng2)
    endif

    ! loop ranges of the CPU (domain edges only; ib0 ... as init_tracer_adv_schemes)
    ib0 = merge(0_ip, -1_ip, we); ib1 = merge(nx + 1, nx + 2, ee)
    jb0 = merge(0_ip, -1_ip, se); jb1 = merge(ny + 1, ny + 2, ne)
    allocate(rg(24))
    ! unlimited u faces: i in ufl..ufh, rows jb0+1..jb1-1
    rg(1) = merge(2_ip, ib0 + 1, we); rg(2) = merge(nx, ib1, ee); rg(3) = jb0 + 1; rg(4) = jb1 - 1
    ! unlimited v faces: columns ib0+1..ib1-1, j in vfl..vfh
    rg(5) = ib0 + 1; rg(6) = ib1 - 1; rg(7) = merge(2_ip, jb0 + 1, se); rg(8) = merge(ny, jb1, ne)
    ! w faces and beta ratios: cells ib0+1..ib1-1, jb0+1..jb1-1
    rg(9) = ib0 + 1; rg(10) = ib1 - 1; rg(11) = jb0 + 1; rg(12) = jb1 - 1
    ! limited u faces: i in (2 or 1)..(nx or nx+1), rows 1..ny
    rg(13) = merge(2_ip, 1_ip, we); rg(14) = merge(nx, nx + 1, ee); rg(15) = 1; rg(16) = ny
    ! limited v faces: columns 1..nx, j in (2 or 1)..(ny or ny+1)
    rg(17) = 1; rg(18) = nx; rg(19) = merge(2_ip, 1_ip, se); rg(20) = merge(ny, ny + 1, ne)
    ! limited w faces: interior
    rg(21) = 1; rg(22) = nx; rg(23) = 1; rg(24) = ny
    allocate(md_rg(24))
    md_rg = rg
    deallocate(hi, hj, l1c, l1i, l1j, l2c, l2i, l2j, l2k, rg)
  end subroutine mpdata_init

  subroutine mpdata_prepare(dt_in)
    ! Once per step (after hsimt_prepare; prepare_schemes_step of the CPU): the physical Courant numbers cu0, cv0, cw0
    ! and landbig. The CPU's loop ranges (halo of 2, or one ghost cell at a domain edge) are a subset of these.
    real(rp), intent(in) :: dt_in
    integer(ip) :: i, j, k, nz, is, ie, js, je
    real(rp) :: dtl, wk
    nz = decomp%nz
    is = decomp%is; ie = decomp%ie; js = decomp%js; je = decomp%je
    dtl = dt_in
    if (.not. mpdata_plain_on) then
      CUF_DO2
      do j = js, je
        do i = is, ie
          landbig(i, j) = merge(0.0_rp, huge(1.0_rp), rmask(i, j) /= 0.0_rp)
        enddo
      enddo
    endif
    CUF_DO3
    do k = 1, nz
      do j = js, je
        do i = is + 1, ie
          cu0(i, j, k) = FlxU(i, j, k) * dtl * 0.125_rp * (pm(i - 1, j) + pm(i, j)) * (pn(i - 1, j) + pn(i, j)) &
                         * (ohz(i - 1, j, k) + ohz(i, j, k))
        enddo
      enddo
    enddo
    CUF_DO3
    do k = 1, nz
      do j = js + 1, je
        do i = is, ie
          cv0(i, j, k) = FlxV(i, j, k) * dtl * 0.125_rp * (pn(i, j - 1) + pn(i, j)) * (pm(i, j - 1) + pm(i, j)) &
                         * (ohz(i, j - 1, k) + ohz(i, j, k))
        enddo
      enddo
    enddo
    CUF_DO2
    do j = js, je
      do i = is, ie
        cw0(i, j, 0) = 0.0_rp
        cw0(i, j, nz) = 0.0_rp
      enddo
    enddo
    CUF_DO3
    do k = 1, nz - 1
      do j = js, je
        do i = is, ie
          wk = 1.0_rp / (z_r(i, j, k + 1) - z_r(i, j, k))
          cw0(i, j, k) = We(i, j, k) * wk * pm(i, j) * pn(i, j) * dtl
        enddo
      enddo
    enddo
  end subroutine mpdata_prepare

  ! ---------------------------------------------------------- face functions
  DEVICE_ATTR
  function md_hot_u(hA, hB, hC, hX, hY, hZ) result(cff1)
    ! The third-order terms of mpdata_hot.h (u and w faces): the antidiffusive velocity of a face from hA, hX (its
    ! own direction) and hB, hY, hC, hZ (the other two, in Rutgers' order for that face). md_hot_v differs only
    ! in the sig_b and sig_c terms. Two functions, not one with a logical switch: nvfortran 25.9 stopped with an
    ! internal error on a logical value argument in this function (the face functions below take theirs fine).
    real(rp), value :: hA, hB, hC, hX, hY, hZ
    real(rp) :: cff1, AA, BB, CC, AB, AC, XX, YY, ZZ, XY, XZ
    real(rp) :: sig_alfa, sig_beta, sig_gama, sig_a, sig_b, sig_c, sig_d, sig_e, sig_f
    AA = hA * hA; BB = hB * hB; CC = hC * hC; AB = hA * hB; AC = hA * hC
    XX = hX * hX; YY = hY * hY; ZZ = hZ * hZ; XY = hX * hY; XZ = hX * hZ
    sig_alfa = 1.0_rp / (1.0_rp - abs(hA) + eps)
    sig_beta = -hA / ((1.0_rp - abs(hA)) * (1.0_rp - AA) + eps)
    sig_gama = 2.0_rp * abs(AA * hA) / ((1.0_rp - abs(hA)) * (1.0_rp - AA) * (1.0_rp - abs(AA * hA)) + eps)
    sig_a = -hB / ((1.0_rp - abs(hA)) * (1.0_rp - abs(AB)) + eps)
    sig_b = AB / ((1.0_rp - abs(hA)) * (1.0_rp - AA * abs(hB)) + eps) &
            * (abs(hB) / (1.0_rp - abs(AB) + eps) + 2.0_rp * hA / (1.0_rp - AA + eps))
    sig_c = abs(hA) * BB / ((1.0_rp - abs(hA)) * (1.0_rp - BB * abs(hA)) * (1.0_rp - abs(AB)) + eps)
    sig_d = -hC / ((1.0_rp - abs(hA)) * (1.0_rp - abs(AC)) + eps)
    sig_e = AC / ((1.0_rp - abs(hA)) * (1.0_rp - AA * abs(hC)) + eps) &
            * (abs(hC) / (1.0_rp - abs(AC) + eps) + 2.0_rp * hA / (1.0_rp - AA + eps))
    sig_f = abs(hA) * CC / ((1.0_rp - abs(hA)) * (1.0_rp - CC * abs(hA)) * (1.0_rp - abs(AC)) + eps)
    cff1 = sig_alfa * hX + sig_beta * XX + sig_gama * XX * hX + sig_a * XY + sig_b * XX * hY + sig_c * hX * YY &
           + sig_d * XZ + sig_e * XX * hZ + sig_f * hX * ZZ
  end function md_hot_u

  DEVICE_ATTR
  function md_hot_v(hA, hB, hC, hX, hY, hZ) result(cff1)
    ! As md_hot_u, for the v faces: the sig_b and sig_c terms multiply X*YY and XX*Y (own and second direction
    ! swapped), kept as the CPU has it.
    real(rp), value :: hA, hB, hC, hX, hY, hZ
    real(rp) :: cff1, AA, BB, CC, AB, AC, XX, YY, ZZ, XY, XZ
    real(rp) :: sig_alfa, sig_beta, sig_gama, sig_a, sig_b, sig_c, sig_d, sig_e, sig_f
    AA = hA * hA; BB = hB * hB; CC = hC * hC; AB = hA * hB; AC = hA * hC
    XX = hX * hX; YY = hY * hY; ZZ = hZ * hZ; XY = hX * hY; XZ = hX * hZ
    sig_alfa = 1.0_rp / (1.0_rp - abs(hA) + eps)
    sig_beta = -hA / ((1.0_rp - abs(hA)) * (1.0_rp - AA) + eps)
    sig_gama = 2.0_rp * abs(AA * hA) / ((1.0_rp - abs(hA)) * (1.0_rp - AA) * (1.0_rp - abs(AA * hA)) + eps)
    sig_a = -hB / ((1.0_rp - abs(hA)) * (1.0_rp - abs(AB)) + eps)
    sig_b = AB / ((1.0_rp - abs(hA)) * (1.0_rp - AA * abs(hB)) + eps) &
            * (abs(hB) / (1.0_rp - abs(AB) + eps) + 2.0_rp * hA / (1.0_rp - AA + eps))
    sig_c = abs(hA) * BB / ((1.0_rp - abs(hA)) * (1.0_rp - BB * abs(hA)) * (1.0_rp - abs(AB)) + eps)
    sig_d = -hC / ((1.0_rp - abs(hA)) * (1.0_rp - abs(AC)) + eps)
    sig_e = AC / ((1.0_rp - abs(hA)) * (1.0_rp - AA * abs(hC)) + eps) &
            * (abs(hC) / (1.0_rp - abs(AC) + eps) + 2.0_rp * hA / (1.0_rp - AA + eps))
    sig_f = abs(hA) * CC / ((1.0_rp - abs(hA)) * (1.0_rp - CC * abs(hA)) * (1.0_rp - abs(AC)) + eps)
    cff1 = sig_alfa * hX + sig_beta * XX + sig_gama * XX * hX + sig_a * XY + sig_b * hX * YY + sig_c * XX * hY &
           + sig_d * XZ + sig_e * XX * hZ + sig_f * hX * ZZ
  end function md_hot_v

  DEVICE_ATTR
  function pv_u(first, a, itr, i, j, k, ntr, ncl, nz) result(v)
    ! u-face (pseudo-)velocity at (i, j, k): the physical Courant number on pass 1, else the stored velocity
    logical, value :: first
    integer(ip), value :: itr, i, j, k, ntr, ncl, nz
    real(rp), intent(in) :: a(ntr, 0:ncl, nz)
    real(rp) :: v
    if (first) then
      v = cu0(i, j, k)
    else
      v = a(itr, tpcol(i, j), k)
    endif
  end function pv_u

  DEVICE_ATTR
  function pv_w(first, a, itr, i, j, k, ntr, ncl, nz) result(v)
    ! w-face (pseudo-)velocity above level k (0 at k = 0 and k = nz)
    logical, value :: first
    integer(ip), value :: itr, i, j, k, ntr, ncl, nz
    real(rp), intent(in) :: a(ntr, 0:ncl, nz)
    real(rp) :: v
    if (first) then
      v = cw0(i, j, k)
    elseif (k >= 1 .and. k <= nz - 1) then
      v = a(itr, tpcol(i, j), k)
    else
      v = 0.0_rp
    endif
  end function pv_w

  DEVICE_ATTR
  function pv_v(first, a, itr, i, j, k, ntr, ncl, nz) result(v)
    logical, value :: first
    integer(ip), value :: itr, i, j, k, ntr, ncl, nz
    real(rp), intent(in) :: a(ntr, 0:ncl, nz)
    real(rp) :: v
    if (first) then
      v = cv0(i, j, k)
    else
      v = a(itr, tpcol(i, j), k)
    endif
  end function pv_v

  DEVICE_ATTR
  function md_gz(ta, itr, c, i, j, k, ntr, ncl, nz) result(g)
    ! vertical gradient of Ta at the face above level k of the cell (i, j) in column c
    integer(ip), value :: itr, c, i, j, k, ntr, ncl, nz
    real(rp), intent(in) :: ta(ntr, 0:ncl, nz)
    real(rp) :: g
    g = (ta(itr, c, k + 1) - ta(itr, c, k)) / (z_r(i, j, k + 1) - z_r(i, j, k))
  end function md_gz

  DEVICE_ATTR
  function md_cz(ta, itr, k, i1, j1, c1, i0, j0, c0, ntr, ncl, nz) result(cz)
    ! face_zgrad: the vertical-gradient term C (before the division by the sum of Ta) at level k of the face between
    ! the cells (i0, j0) and (i1, j1), from the w-face gradients of both
    integer(ip), value :: itr, k, i1, j1, c1, i0, j0, c0, ntr, ncl, nz
    real(rp), intent(in) :: ta(ntr, 0:ncl, nz)
    real(rp) :: cz
    if (k == 1) then
      cz = 0.25_rp * (md_gz(ta, itr, c1, i1, j1, 1_ip, ntr, ncl, nz) + md_gz(ta, itr, c0, i0, j0, 1_ip, ntr, ncl, nz)) &
           * (z_r(i1, j1, 2) - z_r(i1, j1, 1) + z_r(i0, j0, 2) - z_r(i0, j0, 1))
    elseif (k == nz) then
      cz = 0.25_rp * (md_gz(ta, itr, c1, i1, j1, nz - 1, ntr, ncl, nz) + md_gz(ta, itr, c0, i0, j0, nz - 1, ntr, ncl, nz)) &
           * (z_r(i1, j1, nz) - z_r(i1, j1, nz - 1) + z_r(i0, j0, nz) - z_r(i0, j0, nz - 1))
    else
      cz = 0.0625_rp * (md_gz(ta, itr, c1, i1, j1, k, ntr, ncl, nz) + md_gz(ta, itr, c1, i1, j1, k - 1, ntr, ncl, nz) &
                        + md_gz(ta, itr, c0, i0, j0, k, ntr, ncl, nz) + md_gz(ta, itr, c0, i0, j0, k - 1, ntr, ncl, nz)) &
           * (z_r(i1, j1, k + 1) - z_r(i1, j1, k - 1) + z_r(i0, j0, k + 1) - z_r(i0, j0, k - 1))
    endif
  end function md_cz

  DEVICE_ATTR
  function md_uface(ta, us, vs, ws, first, plain, itr, i, j, k, ntr, ncl, nz) result(vel)
    ! Antidiffusive velocity of the u face i (between cells i-1 and i) at level k (adiff_velocities, U faces)
    logical, value :: first, plain
    integer(ip), value :: itr, i, j, k, ntr, ncl, nz
    real(rp), intent(in) :: ta(ntr, 0:ncl, nz), us(ntr, 0:ncl, nz), vs(ntr, 0:ncl, nz), ws(ntr, 0:ncl, nz)
    real(rp) :: vel, tm, t0, den, rA, rB, rC, rU, rV, rW, X, Y, Z, cff1
    integer(ip) :: c0, cm, cn, cs, cmn, cms
    vel = 0.0_rp
    c0 = tpcol(i, j); cm = tpcol(i - 1, j)
    tm = ta(itr, cm, k); t0 = ta(itr, c0, k)
    if (min(tm, t0) > 0.0_rp .and. abs(tm - t0) > eps2) then
      cn = tpcol(i, j + 1); cs = tpcol(i, j - 1); cmn = tpcol(i - 1, j + 1); cms = tpcol(i - 1, j - 1)
      den = tm + t0 + eps
      rA = (t0 - tm) / den
      rB = 0.03125_rp * ((ta(itr, cn, k) - t0) * (pn(i, j) + pn(i, j + 1)) * vmask(i, j + 1) &
                         + (t0 - ta(itr, cs, k)) * (pn(i, j - 1) + pn(i, j)) * vmask(i, j) &
                         + (ta(itr, cmn, k) - tm) * (pn(i - 1, j) + pn(i - 1, j + 1)) * vmask(i - 1, j + 1) &
                         + (tm - ta(itr, cms, k)) * (pn(i - 1, j - 1) + pn(i - 1, j)) * vmask(i - 1, j))
      rB = rB * (dn_v(i, j) + dn_v(i, j + 1) + dn_v(i - 1, j) + dn_v(i - 1, j + 1)) / den
      rC = md_cz(ta, itr, k, i, j, c0, i - 1, j, cm, ntr, ncl, nz) / den
      rU = pv_u(first, us, itr, i, j, k, ntr, ncl, nz)
      rV = 0.25_rp * (pv_v(first, vs, itr, i - 1, j, k, ntr, ncl, nz) + pv_v(first, vs, itr, i - 1, j + 1, k, ntr, ncl, nz) &
                      + pv_v(first, vs, itr, i, j, k, ntr, ncl, nz) + pv_v(first, vs, itr, i, j + 1, k, ntr, ncl, nz))
      rW = 0.25_rp * (pv_w(first, ws, itr, i - 1, j, k - 1, ntr, ncl, nz) + pv_w(first, ws, itr, i - 1, j, k, ntr, ncl, nz) &
                      + pv_w(first, ws, itr, i, j, k - 1, ntr, ncl, nz) + pv_w(first, ws, itr, i, j, k, ntr, ncl, nz))
      X = (abs(rU) - rU * rU) * rA - rB * rU * rV - rC * rU * rW
      if (plain) then
        cff1 = (1.0_rp / (1.0_rp - abs(rA) + eps)) * X
      else
        Y = (abs(rV) - rV * rV) * rB - rA * rU * rV - rC * rV * rW
        Z = (abs(rW) - rW * rW) * rC - rA * rU * rW - rB * rV * rW
        cff1 = md_hot_u(rA, rB, rC, X, Y, Z)
      endif
      vel = min(abs(cff1), abs(rU)) * sign(1.0_rp, cff1) * umask(i, j)
    endif
  end function md_uface

  DEVICE_ATTR
  function md_vface(ta, us, vs, ws, first, plain, itr, i, j, k, ntr, ncl, nz) result(vel)
    ! v face j (between cells j-1 and j) at level k
    logical, value :: first, plain
    integer(ip), value :: itr, i, j, k, ntr, ncl, nz
    real(rp), intent(in) :: ta(ntr, 0:ncl, nz), us(ntr, 0:ncl, nz), vs(ntr, 0:ncl, nz), ws(ntr, 0:ncl, nz)
    real(rp) :: vel, tm, t0, den, rA, rB, rC, rU, rV, rW, X, Y, Z, cff1
    integer(ip) :: c0, cm, ce, cw, cem, cwm
    vel = 0.0_rp
    c0 = tpcol(i, j); cm = tpcol(i, j - 1)
    tm = ta(itr, cm, k); t0 = ta(itr, c0, k)
    if (min(tm, t0) > 0.0_rp .and. abs(tm - t0) > eps2) then
      ce = tpcol(i + 1, j); cw = tpcol(i - 1, j); cem = tpcol(i + 1, j - 1); cwm = tpcol(i - 1, j - 1)
      den = tm + t0 + eps
      rA = 0.03125_rp * ((ta(itr, ce, k) - t0) * (pm(i + 1, j) + pm(i, j)) * umask(i + 1, j) &
                         + (t0 - ta(itr, cw, k)) * (pm(i - 1, j) + pm(i, j)) * umask(i, j) &
                         + (ta(itr, cem, k) - tm) * (pm(i + 1, j - 1) + pm(i, j - 1)) * umask(i + 1, j - 1) &
                         + (tm - ta(itr, cwm, k)) * (pm(i - 1, j - 1) + pm(i, j - 1)) * umask(i, j - 1))
      rA = rA * (dm_u(i, j) + dm_u(i + 1, j) + dm_u(i, j - 1) + dm_u(i + 1, j - 1)) / den
      rB = (t0 - tm) / den
      rC = md_cz(ta, itr, k, i, j, c0, i, j - 1, cm, ntr, ncl, nz) / den
      rU = 0.25_rp * (pv_u(first, us, itr, i + 1, j, k, ntr, ncl, nz) + pv_u(first, us, itr, i + 1, j - 1, k, ntr, ncl, nz) &
                      + pv_u(first, us, itr, i, j, k, ntr, ncl, nz) + pv_u(first, us, itr, i, j - 1, k, ntr, ncl, nz))
      rV = pv_v(first, vs, itr, i, j, k, ntr, ncl, nz)
      rW = 0.25_rp * (pv_w(first, ws, itr, i, j - 1, k - 1, ntr, ncl, nz) + pv_w(first, ws, itr, i, j - 1, k, ntr, ncl, nz) &
                      + pv_w(first, ws, itr, i, j, k - 1, ntr, ncl, nz) + pv_w(first, ws, itr, i, j, k, ntr, ncl, nz))
      Y = (abs(rV) - rV * rV) * rB - rA * rU * rV - rC * rV * rW
      if (plain) then
        cff1 = (1.0_rp / (1.0_rp - abs(rB) + eps)) * Y
      else
        X = (abs(rU) - rU * rU) * rA - rB * rU * rV - rC * rU * rW
        Z = (abs(rW) - rW * rW) * rC - rA * rU * rW - rB * rV * rW
        cff1 = md_hot_v(rB, rA, rC, Y, X, Z)
      endif
      vel = min(abs(cff1), abs(rV)) * sign(1.0_rp, cff1) * vmask(i, j)
    endif
  end function md_vface

  DEVICE_ATTR
  function md_wface(ta, us, vs, ws, first, plain, itr, i, j, k, ntr, ncl, nz) result(vel)
    ! w face above level k (k = 1..nz-1)
    logical, value :: first, plain
    integer(ip), value :: itr, i, j, k, ntr, ncl, nz
    real(rp), intent(in) :: ta(ntr, 0:ncl, nz), us(ntr, 0:ncl, nz), vs(ntr, 0:ncl, nz), ws(ntr, 0:ncl, nz)
    real(rp) :: vel, tb, tt, den, rA, rB, rC, rU, rV, rW, X, Y, Z, cff1
    integer(ip) :: c0, ce, cw, cn, cs
    vel = 0.0_rp
    c0 = tpcol(i, j)
    tb = ta(itr, c0, k); tt = ta(itr, c0, k + 1)
    if (min(tb, tt) > 0.0_rp .and. abs(tb - tt) > eps2) then
      ce = tpcol(i + 1, j); cw = tpcol(i - 1, j); cn = tpcol(i, j + 1); cs = tpcol(i, j - 1)
      den = tt + tb + eps
      rC = (tt - tb) / den
      rA = 0.0625_rp * ((ta(itr, ce, k + 1) - ta(itr, c0, k + 1)) * (pm(i + 1, j) + pm(i, j)) * umask(i + 1, j) &
                        + (ta(itr, c0, k + 1) - ta(itr, cw, k + 1)) * (pm(i, j) + pm(i - 1, j)) * umask(i, j) &
                        + (ta(itr, ce, k) - ta(itr, c0, k)) * (pm(i + 1, j) + pm(i, j)) * umask(i + 1, j) &
                        + (ta(itr, c0, k) - ta(itr, cw, k)) * (pm(i, j) + pm(i - 1, j)) * umask(i, j))
      rB = 0.0625_rp * ((ta(itr, cn, k + 1) - ta(itr, c0, k + 1)) * (pn(i, j + 1) + pn(i, j)) * vmask(i, j + 1) &
                        + (ta(itr, c0, k + 1) - ta(itr, cs, k + 1)) * (pn(i, j) + pn(i, j - 1)) * vmask(i, j) &
                        + (ta(itr, cn, k) - ta(itr, c0, k)) * (pn(i, j + 1) + pn(i, j)) * vmask(i, j + 1) &
                        + (ta(itr, c0, k) - ta(itr, cs, k)) * (pn(i, j) + pn(i, j - 1)) * vmask(i, j))
      rA = rA * (dm_u(i + 1, j) + dm_u(i, j)) / den
      rB = rB * (dn_v(i, j + 1) + dn_v(i, j)) / den
      rU = 0.25_rp * (pv_u(first, us, itr, i, j, k, ntr, ncl, nz) + pv_u(first, us, itr, i, j, k + 1, ntr, ncl, nz) &
                      + pv_u(first, us, itr, i + 1, j, k, ntr, ncl, nz) + pv_u(first, us, itr, i + 1, j, k + 1, ntr, ncl, nz))
      rV = 0.25_rp * (pv_v(first, vs, itr, i, j, k, ntr, ncl, nz) + pv_v(first, vs, itr, i, j, k + 1, ntr, ncl, nz) &
                      + pv_v(first, vs, itr, i, j + 1, k, ntr, ncl, nz) + pv_v(first, vs, itr, i, j + 1, k + 1, ntr, ncl, nz))
      rW = pv_w(first, ws, itr, i, j, k, ntr, ncl, nz)
      Z = (abs(rW) - rW * rW) * rC - rA * rU * rW - rB * rV * rW
      if (plain) then
        cff1 = (1.0_rp / (1.0_rp - abs(rC) + eps)) * Z
      else
        X = (abs(rU) - rU * rU) * rA - rB * rU * rV - rC * rU * rW
        Y = (abs(rV) - rV * rV) * rB - rA * rU * rV - rC * rV * rW
        cff1 = md_hot_u(rC, rB, rA, Z, Y, X)
      endif
      vel = min(abs(cff1), abs(rW)) * sign(1.0_rp, cff1) * rmask(i, j)
    endif
  end function md_wface

  ! ------------------------------------------------------------- donor step
  DEVICE_ATTR
  subroutine md_donor_col(itr, c, i, j, k0, k1, ntr, ncl, nz, nx, ny, dtp, tps, tpn, ta, fl)
    ! mpdata_donor and upstream_hflux for the levels k0:k1 of the interior wet column c: the donor fluxes into the
    ! stored totals (u west, v south, w above; at i = nx and j = ny also the east and north faces, written into the
    ! halo column that no thread of this tile owns) and Ta.
    integer(ip), intent(in) :: itr, c, i, j, k0, k1, ntr, ncl, nz, nx, ny
    real(rp), intent(in) :: dtp
    real(pp), intent(in) :: tps(ntr, 0:ncl, nz)
    real(pp), intent(in) :: tpn(ntr, 0:ncl, nz)
    real(rp), intent(inout) :: ta(ntr, 0:ncl, nz), fl(ntr, 0:ncl, nz, 3)
    integer(ip) :: k, cw, ce, cs, cn
    real(rp) :: dtpp, t0, tw, te, ts_, tn, fu1, fu2, fv1, fv2, fxw, fxe, fes, fen, fct, fcb, rm, wt, wb
    cw = tpcol(i - 1, j); ce = tpcol(i + 1, j); cs = tpcol(i, j - 1); cn = tpcol(i, j + 1)
    dtpp = dtp * pm(i, j) * pn(i, j)
    rm = rmask(i, j)
    do k = k0, k1
      t0 = real(tps(itr, c, k), rp)
      tw = real(tps(itr, cw, k), rp); te = real(tps(itr, ce, k), rp)
      ts_ = real(tps(itr, cs, k), rp); tn = real(tps(itr, cn, k), rp)
      fu1 = FlxU(i, j, k); fu2 = FlxU(i + 1, j, k)
      fv1 = FlxV(i, j, k); fv2 = FlxV(i, j + 1, k)
      fxw = apply_mask(max(fu1, 0.0_rp) * tw + min(fu1, 0.0_rp) * t0, umask(i, j))
      fxe = apply_mask(max(fu2, 0.0_rp) * t0 + min(fu2, 0.0_rp) * te, umask(i + 1, j))
      fes = apply_mask(max(fv1, 0.0_rp) * ts_ + min(fv1, 0.0_rp) * t0, vmask(i, j))
      fen = apply_mask(max(fv2, 0.0_rp) * t0 + min(fv2, 0.0_rp) * tn, vmask(i, j + 1))
      fct = 0.0_rp
      fcb = 0.0_rp
      if (k < nz) then
        wt = We(i, j, k)
        fct = max(wt, 0.0_rp) * t0 + min(wt, 0.0_rp) * real(tps(itr, c, k + 1), rp)
      endif
      if (k > 1) then
        wb = We(i, j, k - 1)
        fcb = max(wb, 0.0_rp) * real(tps(itr, c, k - 1), rp) + min(wb, 0.0_rp) * t0
      endif
      fl(itr, c, k, 1) = fxw
      fl(itr, c, k, 2) = fes
      fl(itr, c, k, 3) = fct
      if (i == nx .and. ce > 0) fl(itr, ce, k, 1) = fxe
      if (j == ny .and. cn > 0) fl(itr, cn, k, 2) = fen
      ta(itr, c, k) = rm * (real(tpn(itr, c, k), rp) - dtpp * (fxe - fxw + fen - fes + fct - fcb)) / hzx_tile(i, j, k)
    enddo
  end subroutine md_donor_col

  ! ------------------------------------------------- antidiffusive velocities
  DEVICE_ATTR
  subroutine md_vel_col(first, plain, itr, c, i, j, k0, k1, ntr, ncl, nz, ta, us, vs, ws, uo, vo, wo)
    ! adiff_velocities (before the beta ratios) for the levels k0:k1 of stored column c: the unlimited velocities of
    ! its west u face, south v face and the w face above each level, zero outside the loop ranges of the CPU.
    ! Overwrites the column of the output set (the CPU zeroes the whole array first).
    logical, intent(in) :: first, plain
    integer(ip), intent(in) :: itr, c, i, j, k0, k1, ntr, ncl, nz
    real(rp), intent(in) :: ta(ntr, 0:ncl, nz), us(ntr, 0:ncl, nz), vs(ntr, 0:ncl, nz), ws(ntr, 0:ncl, nz)
    real(rp), intent(inout) :: uo(ntr, 0:ncl, nz), vo(ntr, 0:ncl, nz), wo(ntr, 0:ncl, nz)
    logical :: oku, okv, okw
    integer(ip) :: k
    oku = i >= md_rg(1) .and. i <= md_rg(2) .and. j >= md_rg(3) .and. j <= md_rg(4)
    okv = i >= md_rg(5) .and. i <= md_rg(6) .and. j >= md_rg(7) .and. j <= md_rg(8)
    okw = i >= md_rg(9) .and. i <= md_rg(10) .and. j >= md_rg(11) .and. j <= md_rg(12)
    do k = k0, k1
      uo(itr, c, k) = 0.0_rp
      vo(itr, c, k) = 0.0_rp
      wo(itr, c, k) = 0.0_rp
      if (oku) uo(itr, c, k) = md_uface(ta, us, vs, ws, first, plain, itr, i, j, k, ntr, ncl, nz)
      if (okv) vo(itr, c, k) = md_vface(ta, us, vs, ws, first, plain, itr, i, j, k, ntr, ncl, nz)
      if (okw .and. k < nz) wo(itr, c, k) = md_wface(ta, us, vs, ws, first, plain, itr, i, j, k, ntr, ncl, nz)
    enddo
  end subroutine md_vel_col

  DEVICE_ATTR
  subroutine md_beta_col(itr, c, i, j, k0, k1, ntr, ncl, nz, ta, tps, uo, vo, wo, bb)
    ! The beta ratios bup, bdn (Smolarkiewicz and Grabowski 1990) of the cell in column c, levels k0:k1, from Ta and
    ! t(nstp) of the cell and its six neighbours (land neighbours drop out of the minimum through landbig), and
    ! the unlimited velocities of its faces. Cells of the CPU's range only (md_rg 9:12).
    integer(ip), intent(in) :: itr, c, i, j, k0, k1, ntr, ncl, nz
    real(rp), intent(in) :: ta(ntr, 0:ncl, nz), uo(ntr, 0:ncl, nz), vo(ntr, 0:ncl, nz), wo(ntr, 0:ncl, nz)
    real(pp), intent(in) :: tps(ntr, 0:ncl, nz)
    real(rp), intent(inout) :: bb(ntr, 0:ncl, nz, 2)
    integer(ip) :: k, cw, ce, cs, cn
    real(rp) :: a0, n0, aw, nw, ae, ne_, as_, ns_, an, nn_, tmx, tmn, c1, c2, rm
    real(rp) :: uw, ue, vs_, vn, wbt, wtp, az, nz_
    if (.not. (i >= md_rg(9) .and. i <= md_rg(10) .and. j >= md_rg(11) .and. j <= md_rg(12))) return
    cw = tpcol(i - 1, j); ce = tpcol(i + 1, j); cs = tpcol(i, j - 1); cn = tpcol(i, j + 1)
    rm = rmask(i, j)
    do k = k0, k1
      a0 = ta(itr, c, k); n0 = real(tps(itr, c, k), rp)
      aw = ta(itr, cw, k); nw = real(tps(itr, cw, k), rp)
      ae = ta(itr, ce, k); ne_ = real(tps(itr, ce, k), rp)
      as_ = ta(itr, cs, k); ns_ = real(tps(itr, cs, k), rp)
      an = ta(itr, cn, k); nn_ = real(tps(itr, cn, k), rp)
      tmx = max(a0, n0)
      tmn = min(a0, n0)
      tmx = max(tmx, aw * rmask(i - 1, j), nw * rmask(i - 1, j))
      tmn = min(tmn, aw + landbig(i - 1, j), nw + landbig(i - 1, j))
      tmx = max(tmx, ae * rmask(i + 1, j), ne_ * rmask(i + 1, j))
      tmn = min(tmn, ae + landbig(i + 1, j), ne_ + landbig(i + 1, j))
      tmx = max(tmx, as_ * rmask(i, j - 1), ns_ * rmask(i, j - 1))
      tmn = min(tmn, as_ + landbig(i, j - 1), ns_ + landbig(i, j - 1))
      tmx = max(tmx, an * rmask(i, j + 1), nn_ * rmask(i, j + 1))
      tmn = min(tmn, an + landbig(i, j + 1), nn_ + landbig(i, j + 1))
      uw = uo(itr, c, k); ue = uo(itr, ce, k); vs_ = vo(itr, c, k); vn = vo(itr, cn, k)
      c1 = aw * max(0.0_rp, uw) - ae * min(0.0_rp, ue) + as_ * max(0.0_rp, vs_) - an * min(0.0_rp, vn)
      c2 = a0 * (max(0.0_rp, ue) - min(0.0_rp, uw) + max(0.0_rp, vn) - min(0.0_rp, vs_))
      if (k > 1) then
        az = ta(itr, c, k - 1); nz_ = real(tps(itr, c, k - 1), rp)
        wbt = wo(itr, c, k - 1)
        tmx = max(tmx, az * rm, nz_ * rm)
        tmn = min(tmn, az + landbig(i, j), nz_ + landbig(i, j))
        c1 = c1 + az * max(0.0_rp, wbt)
        c2 = c2 - a0 * min(0.0_rp, wbt)
      endif
      if (k < nz) then
        az = ta(itr, c, k + 1); nz_ = real(tps(itr, c, k + 1), rp)
        wtp = wo(itr, c, k)
        tmx = max(tmx, az * rm, nz_ * rm)
        tmn = min(tmn, az + landbig(i, j), nz_ + landbig(i, j))
        c1 = c1 - az * min(0.0_rp, wtp)
        c2 = c2 + a0 * max(0.0_rp, wtp)
      endif
      c1 = (tmx - a0) / (c1 + eps)
      c2 = (a0 - tmn) / (c2 + eps)
      bb(itr, c, k, 1) = merge(c1, 2.0_rp, rm /= 0.0_rp)
      bb(itr, c, k, 2) = merge(c2, 2.0_rp, rm /= 0.0_rp)
    enddo
  end subroutine md_beta_col

  DEVICE_ATTR
  subroutine md_limit_col(itr, c, i, j, k0, k1, ntr, ncl, nz, bb, uo, vo, wo)
    ! The monotone (limited) velocities of the faces of column c, in place, over the CPU's loop ranges (md_rg 13:24)
    integer(ip), intent(in) :: itr, c, i, j, k0, k1, ntr, ncl, nz
    real(rp), intent(in) :: bb(ntr, 0:ncl, nz, 2)
    real(rp), intent(inout) :: uo(ntr, 0:ncl, nz), vo(ntr, 0:ncl, nz), wo(ntr, 0:ncl, nz)
    integer(ip) :: k, cw, cs
    real(rp) :: cff1, cff2
    logical :: oku, okv, okw
    oku = i >= md_rg(13) .and. i <= md_rg(14) .and. j >= md_rg(15) .and. j <= md_rg(16)
    okv = i >= md_rg(17) .and. i <= md_rg(18) .and. j >= md_rg(19) .and. j <= md_rg(20)
    okw = i >= md_rg(21) .and. i <= md_rg(22) .and. j >= md_rg(23) .and. j <= md_rg(24)
    cw = 0; cs = 0
    if (oku) cw = tpcol(i - 1, j)
    if (okv) cs = tpcol(i, j - 1)
    do k = k0, k1
      if (oku) then
        cff1 = min(bb(itr, cw, k, 2), bb(itr, c, k, 1), 1.0_rp)
        cff2 = min(bb(itr, cw, k, 1), bb(itr, c, k, 2), 1.0_rp)
        uo(itr, c, k) = (cff1 * max(0.0_rp, uo(itr, c, k)) + cff2 * min(0.0_rp, uo(itr, c, k))) * umask(i, j)
      endif
      if (okv) then
        cff1 = min(bb(itr, cs, k, 2), bb(itr, c, k, 1), 1.0_rp)
        cff2 = min(bb(itr, cs, k, 1), bb(itr, c, k, 2), 1.0_rp)
        vo(itr, c, k) = (cff1 * max(0.0_rp, vo(itr, c, k)) + cff2 * min(0.0_rp, vo(itr, c, k))) * vmask(i, j)
      endif
      if (okw .and. k < nz) then
        cff1 = min(bb(itr, c, k, 2), bb(itr, c, k + 1, 1), 1.0_rp)
        cff2 = min(bb(itr, c, k, 1), bb(itr, c, k + 1, 2), 1.0_rp)
        wo(itr, c, k) = (cff1 * max(0.0_rp, wo(itr, c, k)) + cff2 * min(0.0_rp, wo(itr, c, k))) * rmask(i, j)
      endif
    enddo
  end subroutine md_limit_col

  ! --------------------------------------------- antidiffusive fluxes, Ta advance
  DEVICE_ATTR
  function md_fxa(ta, uo, itr, cw_, c0, i, j, k, odt, ntr, ncl, nz) result(f)
    ! adiff_fluxes, u face i between the columns cw_ and c0 (velocity uo of the face)
    real(rp), value :: uo, odt
    integer(ip), value :: itr, cw_, c0, i, j, k, ntr, ncl, nz
    real(rp), intent(in) :: ta(ntr, 0:ncl, nz)
    real(rp) :: f
    f = (max(uo, 0.0_rp) * ta(itr, cw_, k) + min(uo, 0.0_rp) * ta(itr, c0, k)) &
        * odt * dm_u(i, j) * 0.5_rp * (hzx_tile(i, j, k) + hzx_tile(i - 1, j, k)) * dn_u(i, j)
  end function md_fxa

  DEVICE_ATTR
  function md_fea(ta, vo, itr, cs_, c0, i, j, k, odt, ntr, ncl, nz) result(f)
    ! v face j between the columns cs_ and c0
    real(rp), value :: vo, odt
    integer(ip), value :: itr, cs_, c0, i, j, k, ntr, ncl, nz
    real(rp), intent(in) :: ta(ntr, 0:ncl, nz)
    real(rp) :: f
    f = (max(vo, 0.0_rp) * ta(itr, cs_, k) + min(vo, 0.0_rp) * ta(itr, c0, k)) &
        * odt * dn_v(i, j) * 0.5_rp * (hzx_tile(i, j, k) + hzx_tile(i, j - 1, k)) * dm_v(i, j)
  end function md_fea

  DEVICE_ATTR
  function md_fca(ta, wo, itr, c0, i, j, k, odt, ntr, ncl, nz) result(f)
    ! w face above level k of column c0
    real(rp), value :: wo, odt
    integer(ip), value :: itr, c0, i, j, k, ntr, ncl, nz
    real(rp), intent(in) :: ta(ntr, 0:ncl, nz)
    real(rp) :: f
    f = (max(wo, 0.0_rp) * ta(itr, c0, k) + min(wo, 0.0_rp) * ta(itr, c0, k + 1)) &
        * odt * dm_r(i, j) * dn_r(i, j) * (z_r(i, j, k + 1) - z_r(i, j, k))
  end function md_fca

  DEVICE_ATTR
  subroutine md_flux_col(adv, itr, c, i, j, k0, k1, ntr, ncl, nz, nx, ny, dtp, ta, tb, uo, vo, wo, fl)
    ! adiff_fluxes of the six faces of the interior wet column c (the shared faces are formed by both neighbours
    ! from identical operands): the west, south and top faces are added into the stored totals (also the east and
    ! north faces at i = nx, j = ny, into the halo column), and with adv Ta is advanced into tb:
    ! ta - dt*pm*pn*(divergence of this pass's fluxes)/hzx.
    logical, intent(in) :: adv
    integer(ip), intent(in) :: itr, c, i, j, k0, k1, ntr, ncl, nz, nx, ny
    real(rp), intent(in) :: dtp
    real(rp), intent(in) :: ta(ntr, 0:ncl, nz), uo(ntr, 0:ncl, nz), vo(ntr, 0:ncl, nz), wo(ntr, 0:ncl, nz)
    real(rp), intent(inout) :: tb(ntr, 0:ncl, nz), fl(ntr, 0:ncl, nz, 3)
    integer(ip) :: k, cw, ce, cs, cn
    real(rp) :: odt, cff, fxw, fxe, fes, fen, fct, fcb
    cw = tpcol(i - 1, j); ce = tpcol(i + 1, j); cs = tpcol(i, j - 1); cn = tpcol(i, j + 1)
    odt = 1.0_rp / dtp
    cff = dtp * pm(i, j) * pn(i, j)
    do k = k0, k1
      fxw = md_fxa(ta, uo(itr, c, k), itr, cw, c, i, j, k, odt, ntr, ncl, nz)
      fxe = md_fxa(ta, uo(itr, ce, k), itr, c, ce, i + 1, j, k, odt, ntr, ncl, nz)
      fes = md_fea(ta, vo(itr, c, k), itr, cs, c, i, j, k, odt, ntr, ncl, nz)
      fen = md_fea(ta, vo(itr, cn, k), itr, c, cn, i, j + 1, k, odt, ntr, ncl, nz)
      fct = 0.0_rp
      fcb = 0.0_rp
      if (k < nz) fct = md_fca(ta, wo(itr, c, k), itr, c, i, j, k, odt, ntr, ncl, nz)
      if (k > 1) fcb = md_fca(ta, wo(itr, c, k - 1), itr, c, i, j, k - 1, odt, ntr, ncl, nz)
      fl(itr, c, k, 1) = fl(itr, c, k, 1) + fxw
      fl(itr, c, k, 2) = fl(itr, c, k, 2) + fes
      if (k < nz) fl(itr, c, k, 3) = fl(itr, c, k, 3) + fct
      if (i == nx .and. ce > 0) fl(itr, ce, k, 1) = fl(itr, ce, k, 1) + fxe
      if (j == ny .and. cn > 0) fl(itr, cn, k, 2) = fl(itr, cn, k, 2) + fen
      if (adv) tb(itr, c, k) = ta(itr, c, k) - cff * (fxe - fxw + fen - fes + fct - fcb) / hzx_tile(i, j, k)
    enddo
  end subroutine md_flux_col

  DEVICE_ATTR
  subroutine md_apply_col(itr, c, i, j, k0, k1, ntr, ncl, nz, dtp, fl, tpn)
    ! t(nnew) -= dt*pm*pn*(the divergence of the stored total fluxes) (the unlimited update of finish_batch)
    integer(ip), intent(in) :: itr, c, i, j, k0, k1, ntr, ncl, nz
    real(rp), intent(in) :: dtp
    real(rp), intent(in) :: fl(ntr, 0:ncl, nz, 3)
    real(pp), intent(inout) :: tpn(ntr, 0:ncl, nz)
    integer(ip) :: k, ce, cn
    real(rp) :: dtpp, fct, fcb
    ce = tpcol(i + 1, j); cn = tpcol(i, j + 1)
    dtpp = dtp * pm(i, j) * pn(i, j)
    do k = k0, k1
      fct = 0.0_rp
      fcb = 0.0_rp
      if (k < nz) fct = fl(itr, c, k, 3)
      if (k > 1) fcb = fl(itr, c, k - 1, 3)
      tpn(itr, c, k) = real(real(tpn(itr, c, k), rp) - dtpp * (fl(itr, ce, k, 1) - fl(itr, c, k, 1) &
                       + fl(itr, cn, k, 2) - fl(itr, c, k, 2) + fct - fcb), pp)
    enddo
  end subroutine md_apply_col

  ! ------------------------------------------------------------------ kernels
#ifdef USE_CUDA
  attributes(global) launch_bounds(128, 2) subroutine md_donor_kernel(nlev, ncells, ntr, ncl, nz, nx, ny, dtp, &
                                                                       tps, tpn, ta, fl)
    integer(ip), value :: nlev, ncells, ntr, ncl, nz, nx, ny
    real(rp), value :: dtp
    real(pp), device, intent(in) :: tps(ntr, 0:ncl, nz), tpn(ntr, 0:ncl, nz)
    real(rp), device, intent(inout) :: ta(ntr, 0:ncl, nz), fl(ntr, 0:ncl, nz, 3)
    integer(ip) :: cc, k0, k1
    cc = (blockIdx%x - 1) * blockDim%y + threadIdx%y
    if (cc > ncells) return
    k0 = (blockIdx%y - 1) * nlev + 1
    k1 = min(k0 + nlev - 1, nz)
    call md_donor_col(threadIdx%x, cc, wet_i(cc), wet_j(cc), k0, k1, ntr, ncl, nz, nx, ny, dtp, tps, tpn, ta, fl)
  end subroutine md_donor_kernel

  attributes(global) launch_bounds(128, 2) subroutine md_vel_kernel(first, plain, nlev, ncells, ntr, ncl, nz, &
                                                                     ta, us, vs, ws, uo, vo, wo)
    logical, value :: first, plain
    integer(ip), value :: nlev, ncells, ntr, ncl, nz
    real(rp), device, intent(in) :: ta(ntr, 0:ncl, nz), us(ntr, 0:ncl, nz), vs(ntr, 0:ncl, nz), ws(ntr, 0:ncl, nz)
    real(rp), device, intent(inout) :: uo(ntr, 0:ncl, nz), vo(ntr, 0:ncl, nz), wo(ntr, 0:ncl, nz)
    integer(ip) :: cc, k0, k1
    cc = (blockIdx%x - 1) * blockDim%y + threadIdx%y
    if (cc > ncells) return
    k0 = (blockIdx%y - 1) * nlev + 1
    k1 = min(k0 + nlev - 1, nz)
    call md_vel_col(first, plain, threadIdx%x, cc, sc_i(cc), sc_j(cc), k0, k1, ntr, ncl, nz, ta, us, vs, ws, uo, vo, wo)
  end subroutine md_vel_kernel

  attributes(global) launch_bounds(128, 2) subroutine md_beta_kernel(nlev, ncells, ntr, ncl, nz, ta, tps, uo, vo, wo, bb)
    integer(ip), value :: nlev, ncells, ntr, ncl, nz
    real(rp), device, intent(in) :: ta(ntr, 0:ncl, nz), uo(ntr, 0:ncl, nz), vo(ntr, 0:ncl, nz), wo(ntr, 0:ncl, nz)
    real(pp), device, intent(in) :: tps(ntr, 0:ncl, nz)
    real(rp), device, intent(inout) :: bb(ntr, 0:ncl, nz, 2)
    integer(ip) :: cc, k0, k1
    cc = (blockIdx%x - 1) * blockDim%y + threadIdx%y
    if (cc > ncells) return
    k0 = (blockIdx%y - 1) * nlev + 1
    k1 = min(k0 + nlev - 1, nz)
    call md_beta_col(threadIdx%x, cc, sc_i(cc), sc_j(cc), k0, k1, ntr, ncl, nz, ta, tps, uo, vo, wo, bb)
  end subroutine md_beta_kernel

  attributes(global) launch_bounds(128, 2) subroutine md_limit_kernel(nlev, ncells, ntr, ncl, nz, bb, uo, vo, wo)
    integer(ip), value :: nlev, ncells, ntr, ncl, nz
    real(rp), device, intent(in) :: bb(ntr, 0:ncl, nz, 2)
    real(rp), device, intent(inout) :: uo(ntr, 0:ncl, nz), vo(ntr, 0:ncl, nz), wo(ntr, 0:ncl, nz)
    integer(ip) :: cc, k0, k1
    cc = (blockIdx%x - 1) * blockDim%y + threadIdx%y
    if (cc > ncells) return
    k0 = (blockIdx%y - 1) * nlev + 1
    k1 = min(k0 + nlev - 1, nz)
    call md_limit_col(threadIdx%x, cc, sc_i(cc), sc_j(cc), k0, k1, ntr, ncl, nz, bb, uo, vo, wo)
  end subroutine md_limit_kernel

  attributes(global) launch_bounds(128, 2) subroutine md_flux_kernel(adv, nlev, ncells, ntr, ncl, nz, nx, ny, dtp, &
                                                                      ta, tb, uo, vo, wo, fl)
    logical, value :: adv
    integer(ip), value :: nlev, ncells, ntr, ncl, nz, nx, ny
    real(rp), value :: dtp
    real(rp), device, intent(in) :: ta(ntr, 0:ncl, nz), uo(ntr, 0:ncl, nz), vo(ntr, 0:ncl, nz), wo(ntr, 0:ncl, nz)
    real(rp), device, intent(inout) :: tb(ntr, 0:ncl, nz), fl(ntr, 0:ncl, nz, 3)
    integer(ip) :: cc, k0, k1
    cc = (blockIdx%x - 1) * blockDim%y + threadIdx%y
    if (cc > ncells) return
    k0 = (blockIdx%y - 1) * nlev + 1
    k1 = min(k0 + nlev - 1, nz)
    call md_flux_col(adv, threadIdx%x, cc, wet_i(cc), wet_j(cc), k0, k1, ntr, ncl, nz, nx, ny, dtp, ta, tb, uo, vo, wo, fl)
  end subroutine md_flux_kernel

  attributes(global) launch_bounds(128, 2) subroutine md_apply_kernel(nlev, ncells, ntr, ncl, nz, dtp, fl, tpn)
    integer(ip), value :: nlev, ncells, ntr, ncl, nz
    real(rp), value :: dtp
    real(rp), device, intent(in) :: fl(ntr, 0:ncl, nz, 3)
    real(pp), device, intent(inout) :: tpn(ntr, 0:ncl, nz)
    integer(ip) :: cc, k0, k1
    cc = (blockIdx%x - 1) * blockDim%y + threadIdx%y
    if (cc > ncells) return
    k0 = (blockIdx%y - 1) * nlev + 1
    k1 = min(k0 + nlev - 1, nz)
    call md_apply_col(threadIdx%x, cc, wet_i(cc), wet_j(cc), k0, k1, ntr, ncl, nz, dtp, fl, tpn)
  end subroutine md_apply_kernel
#endif

  ! ------------------------------------------------------------------ launchers
  subroutine grid_dims(ntr, nz, ncells, grid, block)
#ifdef USE_CUDA
    integer(ip), intent(in) :: ntr, nz, ncells
    type(dim3), intent(out) :: grid, block
    integer(ip) :: ncb
    if (ntr > 128) error stop 'mpdata: ntr > 128 (kernel block size)'
    ncb = max(1_ip, 128_ip / ntr)
    block = dim3(ntr, ncb, 1)
    grid = dim3((max(ncells, 1_ip) + ncb - 1) / ncb, (nz + MDLEV - 1) / MDLEV, 1)
#else
    integer(ip), intent(in) :: ntr, nz, ncells
    integer, intent(out) :: grid, block
    grid = 0; block = 0
#endif
  end subroutine grid_dims

  subroutine mpdata_run(tp, ntr, ns, nn, dtp)
    ! Donor step, Ta and its exchange, mpdata_iters passes: leaves the total face fluxes in md_fl. t(nnew) (slot nn,
    ! holding Hz(n)*t(n) plus the CDR releases) is not changed. Collective (exchanges): every rank calls it.
    integer(ip), intent(in) :: ntr, ns, nn
    real(pp), WORK_ATTR intent(inout) :: tp(ntr, 0:ntpcol, decomp%nz, 3)
    real(rp), intent(in) :: dtp
    integer(ip) :: nx, ny, nz, ipass, cur, nxt, nn_exch
    logical :: first, adv
#ifdef USE_CUDA
    type(dim3) :: grid_w, block
    call grid_dims(ntr, decomp%nz, nwet, grid_w, block)
#else
    integer(ip) :: c, itr
#endif
    nx = decomp%nx; ny = decomp%ny; nz = decomp%nz

    ! 1. donor step: fluxes into md_fl, Ta into slot 1
    if (nwet > 0) then
#ifdef USE_CUDA
      call md_donor_kernel<<<grid_w, block>>>(MDLEV, nwet, ntr, ntpcol, nz, nx, ny, dtp, tp(1, 0, 1, ns), &
           tp(1, 0, 1, nn), md_ta(1, 0, 1, 1), md_fl)
#else
      do c = 1, nwet; do itr = 1, ntr
        call md_donor_col(itr, c, wet_i(c), wet_j(c), 1_ip, nz, ntr, ntpcol, nz, nx, ny, dtp, tp(1, 0, 1, ns), &
             tp(1, 0, 1, nn), md_ta(1, 0, 1, 1), md_fl)
      enddo; enddo
#endif
    endif
    if (river_on) call rivers_tp_ta(md_ta(1, 0, 1, 1), hzx_tile, ntr, RIV_COR, dtp)

    ! 2. domain-edge ghosts of Ta, then the exchange
    call edge_ghosts(tp, ntr, ns, md_ta(1, 0, 1, 1))
    call halo_fill_rlim(md_ta(1, 0, 1, 1), ntr)

    ! 3. passes: Ta in slot cur; velocity set a on odd passes, b on even ones
    cur = 1
    do ipass = 1, mpdata_npass
      first = (ipass == 1)
      adv = (ipass < mpdata_npass)
      nxt = 3 - cur
      ! one Ta slot: flux_launch's ta and tb are then the same array, which is safe only because tb is written
      ! with adv alone, and adv is false on the last (here the only) pass
      if (mpdata_npass == 1) nxt = cur
      if (first) then
        call pass_velocities(first, ntr, ns, tp, md_ta(1, 0, 1, cur), md_fl, md_va)
      elseif (mod(ipass, 2) == 0) then
        call pass_velocities(first, ntr, ns, tp, md_ta(1, 0, 1, cur), md_va, md_vb)
      else
        call pass_velocities(first, ntr, ns, tp, md_ta(1, 0, 1, cur), md_vb, md_va)
      endif
      if (nwet > 0) then
        if (mod(ipass, 2) == 1) then
          call flux_launch(adv, ntr, nx, ny, nz, dtp, md_ta(1, 0, 1, cur), md_ta(1, 0, 1, nxt), md_va)
        else
          call flux_launch(adv, ntr, nx, ny, nz, dtp, md_ta(1, 0, 1, cur), md_ta(1, 0, 1, nxt), md_vb)
        endif
      endif
      if (adv) then
        ! the non-interior columns of the new Ta (halo and edge ghosts: the exchange overwrites the halo)
        call copy_outer(ntr, cur, nxt, nz)
        call halo_fill_rlim(md_ta(1, 0, 1, nxt), ntr)
        do nn_exch = 1, 3
          if (mod(ipass, 2) == 1) then
            call halo_fill_rlim(md_va(1, 0, 1, nn_exch), ntr)
          else
            call halo_fill_rlim(md_vb(1, 0, 1, nn_exch), ntr)
          endif
        enddo
        cur = nxt
      endif
    enddo
  end subroutine mpdata_run

  subroutine pass_velocities(first, ntr, ns, tp, ta, vin, vout)
    ! The antidiffusive velocities of one pass into vout (3 slots: u, v, w) from Ta and the pseudo-velocity set vin
    ! (unused on pass 1: the Courant numbers cu0.. are read); the beta ratios and limited velocities unless plain
    logical, intent(in) :: first
    integer(ip), intent(in) :: ntr, ns
    real(pp), WORK_ATTR intent(inout) :: tp(ntr, 0:ntpcol, decomp%nz, 3)
    real(rp), WORK_ATTR intent(inout) :: ta(ntr, 0:ntpcol, decomp%nz)
    real(rp), WORK_ATTR intent(inout) :: vin(ntr, 0:ntpcol, decomp%nz, 3), vout(ntr, 0:ntpcol, decomp%nz, 3)
    integer(ip) :: nz
    logical :: plain
#ifdef USE_CUDA
    type(dim3) :: grid_s, block
#else
    integer(ip) :: c, itr
#endif
    nz = decomp%nz
    plain = mpdata_plain_on
    if (ntpcol <= 0) return
#ifdef USE_CUDA
    call grid_dims(ntr, nz, ntpcol, grid_s, block)
    call md_vel_kernel<<<grid_s, block>>>(first, plain, MDLEV, ntpcol, ntr, ntpcol, nz, ta, vin(1, 0, 1, 1), &
         vin(1, 0, 1, 2), vin(1, 0, 1, 3), vout(1, 0, 1, 1), vout(1, 0, 1, 2), vout(1, 0, 1, 3))
    if (.not. plain) then
      call md_beta_kernel<<<grid_s, block>>>(MDLEV, ntpcol, ntr, ntpcol, nz, ta, tp(1, 0, 1, ns), vout(1, 0, 1, 1), &
           vout(1, 0, 1, 2), vout(1, 0, 1, 3), md_bb)
      call md_limit_kernel<<<grid_s, block>>>(MDLEV, ntpcol, ntr, ntpcol, nz, md_bb, vout(1, 0, 1, 1), &
           vout(1, 0, 1, 2), vout(1, 0, 1, 3))
    endif
#else
    do c = 1, ntpcol; do itr = 1, ntr
      call md_vel_col(first, plain, itr, c, sc_i(c), sc_j(c), 1_ip, nz, ntr, ntpcol, nz, ta, vin(1, 0, 1, 1), &
           vin(1, 0, 1, 2), vin(1, 0, 1, 3), vout(1, 0, 1, 1), vout(1, 0, 1, 2), vout(1, 0, 1, 3))
    enddo; enddo
    if (.not. plain) then
      do c = 1, ntpcol; do itr = 1, ntr
        call md_beta_col(itr, c, sc_i(c), sc_j(c), 1_ip, nz, ntr, ntpcol, nz, ta, tp(1, 0, 1, ns), vout(1, 0, 1, 1), &
             vout(1, 0, 1, 2), vout(1, 0, 1, 3), md_bb)
      enddo; enddo
      do c = 1, ntpcol; do itr = 1, ntr
        call md_limit_col(itr, c, sc_i(c), sc_j(c), 1_ip, nz, ntr, ntpcol, nz, md_bb, vout(1, 0, 1, 1), &
             vout(1, 0, 1, 2), vout(1, 0, 1, 3))
      enddo; enddo
    endif
#endif
  end subroutine pass_velocities

  subroutine flux_launch(adv, ntr, nx, ny, nz, dtp, ta, tb, v)
    ! The antidiffusive fluxes of velocity set v added to md_fl; with adv also Ta advanced into tb
    logical, intent(in) :: adv
    integer(ip), intent(in) :: ntr, nx, ny, nz
    real(rp), intent(in) :: dtp
    real(rp), WORK_ATTR intent(inout) :: ta(ntr, 0:ntpcol, nz), tb(ntr, 0:ntpcol, nz)
    real(rp), WORK_ATTR intent(inout) :: v(ntr, 0:ntpcol, nz, 3)
#ifdef USE_CUDA
    type(dim3) :: grid_w, block
    call grid_dims(ntr, nz, nwet, grid_w, block)
    call md_flux_kernel<<<grid_w, block>>>(adv, MDLEV, nwet, ntr, ntpcol, nz, nx, ny, dtp, ta, tb, &
         v(1, 0, 1, 1), v(1, 0, 1, 2), v(1, 0, 1, 3), md_fl)
#else
    integer(ip) :: c, itr
    do c = 1, nwet; do itr = 1, ntr
      call md_flux_col(adv, itr, c, wet_i(c), wet_j(c), 1_ip, nz, ntr, ntpcol, nz, nx, ny, dtp, ta, tb, &
           v(1, 0, 1, 1), v(1, 0, 1, 2), v(1, 0, 1, 3), md_fl)
    enddo; enddo
#endif
  end subroutine flux_launch

  subroutine copy_outer(ntr, cur, nxt, nz)
    ! columns nwet+1..ntpcol (halo and physical-edge ghosts) of Ta, from slot cur into slot nxt
    integer(ip), intent(in) :: ntr, cur, nxt, nz
    integer(ip) :: itr, c, k, n0, n1
    n0 = nwet + 1; n1 = ntpcol
    if (n1 < n0) return
    CUF_DO3
    do k = 1, nz
      do c = n0, n1
        do itr = 1, ntr
          md_ta(itr, c, k, nxt) = md_ta(itr, c, k, cur)
        enddo
      enddo
    enddo
  end subroutine copy_outer

  subroutine edge_ghosts(tp, ntr, ns, ta)
    ! set_edge_ghosts: Ta at the ghost cells of the domain edges = rmask*t(nstp), corners the mean of their two edge
    ! neighbours (the edges first)
    integer(ip), intent(in) :: ntr, ns
    real(pp), WORK_ATTR intent(inout) :: tp(ntr, 0:ntpcol, decomp%nz, 3)
    real(rp), WORK_ATTR intent(inout) :: ta(ntr, 0:ntpcol, decomp%nz)
    integer(ip) :: g, k, itr, nz, c, i, j, kd
    nz = decomp%nz
    if (ng1 > 0) then
      CUF_DO3
      do k = 1, nz
        do g = 1, ng1
          do itr = 1, ntr
            c = g1_c(g); i = g1_i(g); j = g1_j(g)
            ta(itr, c, k) = rmask(i, j) * real(tp(itr, c, k, ns), rp)
          enddo
        enddo
      enddo
    endif
    if (ng2 > 0) then
      CUF_DO3
      do k = 1, nz
        do g = 1, ng2
          do itr = 1, ntr
            c = g2_c(g); i = g2_i(g); j = g2_j(g); kd = g2_k(g)
            if (kd == 1) then
              ta(itr, c, k) = 0.5_rp * (ta(itr, tpcol(i + 1, j), k) + ta(itr, tpcol(i, j + 1), k))
            elseif (kd == 2) then
              ta(itr, c, k) = 0.5_rp * (ta(itr, tpcol(i - 1, j), k) + ta(itr, tpcol(i, j + 1), k))
            elseif (kd == 3) then
              ta(itr, c, k) = 0.5_rp * (ta(itr, tpcol(i + 1, j), k) + ta(itr, tpcol(i, j - 1), k))
            else
              ta(itr, c, k) = 0.5_rp * (ta(itr, tpcol(i - 1, j), k) + ta(itr, tpcol(i, j - 1), k))
            endif
          enddo
        enddo
      enddo
    endif
  end subroutine edge_ghosts

  subroutine mpdata_apply(tp, ntr, nn, dtp)
    ! The unlimited update of finish_batch: t(nnew) -= dt*pm*pn*(divergence of the stored total fluxes)
    integer(ip), intent(in) :: ntr, nn
    real(pp), WORK_ATTR intent(inout) :: tp(ntr, 0:ntpcol, decomp%nz, 3)
    real(rp), intent(in) :: dtp
    integer(ip) :: nz
#ifdef USE_CUDA
    type(dim3) :: grid_w, block
#else
    integer(ip) :: c, itr
#endif
    nz = decomp%nz
    if (nwet <= 0) return
#ifdef USE_CUDA
    call grid_dims(ntr, nz, nwet, grid_w, block)
    call md_apply_kernel<<<grid_w, block>>>(MDLEV, nwet, ntr, ntpcol, nz, dtp, md_fl, tp(1, 0, 1, nn))
#else
    do c = 1, nwet; do itr = 1, ntr
      call md_apply_col(itr, c, wet_i(c), wet_j(c), 1_ip, nz, ntr, ntpcol, nz, dtp, md_fl, tp(1, 0, 1, nn))
    enddo; enddo
#endif
  end subroutine mpdata_apply

end module mpdata_mod
