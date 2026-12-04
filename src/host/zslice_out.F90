#include "mem_attr.inc"
module zslice_out
  ! The CPU's zslice_output module (ucla-roms dev 334bf29b,
  ! src/zslice_output.F90; &zslice_settings: do_zslice, output_period_zslice,
  ! nrpf_zslice, ndep, vecdep, nt_zslice, trc2zsc, wrt_T_zslice,
  ! wrt_U_zslice, wrt_V_zslice, zslice_avg). Every output_period_zslice
  ! seconds after the step (the CPU's wrt_zslice) one record of tracers and
  ! velocities interpolated to the depths vecdep is written to
  ! <root>_zsl.<date>.nc (his_io output_fname), nrpf_zslice records per file.
  !
  ! As the CPU:
  ! - vecdep(1:ndep) are depths relative to the free surface, in m, negative
  !   down (z - zeta; the CPU's zz = z_r - z_w(N)). 0 is the surface.
  ! - Linear interpolation between the two levels that bracket the depth;
  !   between the top level z_r(N) and the surface, and between the bottom
  !   level z_r(1) and the bottom, linear extrapolation from the two nearest
  !   levels. Land (rmask = 0, also for u and v: the rho cell (i, j)), depths
  !   below the bottom and above the surface (vecdep > 0) are written as 0.
  ! - Interior points only (rho 1..nx, u 1..nx, v 1..ny of each tile): the
  !   physical boundary rows and columns of the file (rho 0 and gnx+1, u gnx+1,
  !   v gny+1) hold 0, as the CPU's arrays, which calc_zslice never fills there.
  ! - u (v) uses the mean of z_r and z_w of the rho cells i-1 and i (j-1 and j).
  ! - trc2zsc are indices in the CPU's tracer order (1 temp, 2 salt, generic
  !   passives, CDR_LITE, MARBL; passive_mod cpu_tracer_index); the file
  !   variables carry the CPU's tracer names.
  ! - Fields and depth are double; ocean_time is the model time at the end of
  !   the step, as in the history file.
  ! Not on the GPU: zslice_avg = .true. (averaged slices) stops at start-up.
  ! GPU extension: wrt_W_zslice (default .false.; not a UCLA ROMS key) slices
  ! the true vertical velocity w at rho points, the history file's w
  ! (wvlcty_compute, the CPU's wvlcty, at time slot nnew), with the rho rule.
  !
  ! On the GPU: the levels are found and the fields interpolated in CUF
  ! kernels on the work stream; only the (tile, ndep) slices are staged
  ! (io_stage8_3d) and written by the writer ranks (IO_KIND_ZSL). The fixed
  ! variable depth is written with every record by the writers (a time-less
  ! variable in the fixed-size section), or at file creation when there is
  ! no writer rank.
  use kinds
  use his_io, only: output_fname, refdatestr, wrt_file_rst, output_period_rst
  use decomp_mod, only: decomp
  use gpu_state, only: u, v, t, z_r, z_w, rmask, tpcol
  use time_state, only: dt, iic, ntstart, start_time, nnew
  use nc_io
  use implicit_fs_gpu, only: fs_global_atts
  use sponge_io, only: sponge_global_atts
  use io_server, only: IO_KIND_ZSL, io_init, io_init8, io_stage8_begin, io_stage8_3d, io_stage8_vec, io_stage8_end
  use comm_mod, only: comm_rank, compute_barrier, have_io_server
  use passive_mod, only: ntp, tp, n_marbl, n_generic, passive_name, cpu_tracer_index
  use wvlcty_mod, only: wvlcty_compute
#ifdef USE_CUDA
  use arch_mod, only: work_stream
#endif
  implicit none
  private
  public :: read_zslice_namelist, set_zslice_output_root, init_zslice_output, wrt_zslice

  integer, parameter :: max_ndep = 20, max_nt_z = 10       ! the CPU's array sizes
  real(8)  :: output_period_zslice = 1200.0d0
  integer  :: nrpf_zslice = 72
  integer  :: ndep = 6
  real(8)  :: vecdep(max_ndep) = 0.0d0
  integer  :: nt_zslice = 2
  integer  :: trc2zsc(max_nt_z) = 0
  logical  :: do_zslice = .false., zslice_avg = .false.
  logical  :: wrt_T_zslice = .false., wrt_U_zslice = .false., wrt_V_zslice = .false.
  logical  :: wrt_W_zslice = .false.            ! GPU extension: w (true vertical velocity, rho points)
  namelist /zslice_settings/ output_period_zslice, nrpf_zslice, ndep, vecdep, nt_zslice, trc2zsc, &
                             zslice_avg, wrt_T_zslice, wrt_U_zslice, wrt_V_zslice, do_zslice, wrt_W_zslice

  logical :: on = .false.
  character(len=512) :: root = './output', fname = ''
  integer :: record = 0, nfile = 0
  real(rp) :: output_time = 0.0_rp
  ! per sliced tracer: 0 = T/S slot of t (itr = itemp/isalt), else tp index
  integer :: tr_t(max_nt_z) = 0, tr_p(max_nt_z) = 0
  character(len=32) :: tr_name(max_nt_z) = ''
  character(len=64) :: tr_lname(max_nt_z) = ''
  character(len=32) :: tr_units(max_nt_z) = ''
  real(rp), WORK_ATTR allocatable :: zz3(:,:,:)    ! (is:ie, js:je, 0:nz+1) level depths below the surface
  real(rp), WORK_ATTR allocatable :: var3(:,:,:)   ! (is:ie, js:je, nz) the field being sliced
  real(rp), WORK_ATTR allocatable :: zsl(:,:,:)    ! (is:ie, js:je, ndep) its slices (staged)
  real(rp), WORK_ATTR allocatable :: vdep(:)       ! (ndep) vecdep
  integer :: ir0, ir1, jr0, jr1, iu0, iu1, jv0, jv1
  integer :: gxi, geta, gxi_u, geta_v

contains

  subroutine read_zslice_namelist(unit)
    integer, intent(in) :: unit
    integer :: ios
    character(len=256) :: msg
    rewind(unit)
    read(unit, nml=zslice_settings, iostat=ios, iomsg=msg)
    if (ios > 0) then
      write(*,*) 'ZSLICE_SETTINGS: ', trim(iomsg_text(msg))
      error stop 'read_zslice_namelist'
    endif
    if (ios < 0) do_zslice = .false.
  end subroutine read_zslice_namelist

  subroutine set_zslice_output_root(out_root)
    character(len=*), intent(in) :: out_root
    root = trim(out_root)
    if (len_trim(root) == 0) root = './output'
  end subroutine set_zslice_output_root

  subroutine init_zslice_output()
    ! After init_output (history and restart staging are sized), before the
    ! outputs that write a double record at start-up (io_init8 capacity).
    integer :: m, k, itp, nxy, nfld
    on = .false.
    if (.not. do_zslice) return
    if (zslice_avg) error stop 'init_zslice_output: &zslice_settings zslice_avg = .true. (averaged z-slices) '// &
         'is not on the GPU yet; set it to .false. (instantaneous slices)'
    if (ndep < 1 .or. ndep > max_ndep) error stop 'init_zslice_output: ndep must be 1..20'
    if (nrpf_zslice < 1) error stop 'init_zslice_output: nrpf_zslice must be >= 1'
    if (output_period_zslice <= 0.0d0) error stop 'init_zslice_output: output_period_zslice must be > 0'
    call check_zslice_divides_rst()
    if (wrt_T_zslice) then
      if (nt_zslice < 1 .or. nt_zslice > max_nt_z) error stop 'init_zslice_output: nt_zslice must be 1..10'
      do m = 1, nt_zslice
        k = trc2zsc(m)
        tr_t(m) = 0; tr_p(m) = 0
        if (k == itemp) then
          tr_t(m) = itemp; tr_name(m) = 'temp'; tr_lname(m) = 'potential temperature'; tr_units(m) = 'Celsius'
        elseif (k == isalt) then
          tr_t(m) = isalt; tr_name(m) = 'salt'; tr_lname(m) = 'salinity'; tr_units(m) = 'PSU'
        else
          do itp = 1, int(ntp)
            if (cpu_tracer_index(int(itp, ip), .true.) == k) tr_p(m) = itp
          enddo
          if (tr_p(m) == 0) then
            if (comm_rank() == 0) write(*,'(a,i0,a,i0,a)') 'ERROR: &zslice_settings trc2zsc(', m, ') = ', k, &
                 ' is not a tracer of this run (1 temp, 2 salt, then the passive, CDR_LITE and MARBL tracers)'
            error stop 'init_zslice_output: trc2zsc entries must be tracer indices of this run'
          endif
          tr_name(m) = passive_name(int(tr_p(m), ip))
          if (tr_p(m) > n_marbl .and. tr_p(m) <= n_marbl + n_generic) then
            tr_lname(m) = 'passive tracer'//tr_name(m)(15:); tr_units(m) = 'mMol m-3'   ! the CPU's names
          else
            tr_lname(m) = tr_name(m); tr_units(m) = ''
          endif
        endif
      enddo
    endif
    ! the points this tile writes (as his_io)
    ir0 = merge(0, 1, decomp%edge_w); ir1 = merge(decomp%nx + 1, decomp%nx, decomp%edge_e)
    iu0 = 1;                          iu1 = merge(decomp%nx + 1, decomp%nx, decomp%edge_e)
    jr0 = merge(0, 1, decomp%edge_s); jr1 = merge(decomp%ny + 1, decomp%ny, decomp%edge_n)
    jv0 = 1;                          jv1 = merge(decomp%ny + 1, decomp%ny, decomp%edge_n)
    gxi = merge(int(decomp%gnx), int(decomp%gnx) + 2, decomp%periodic_x)
    gxi_u = merge(int(decomp%gnx), int(decomp%gnx) + 1, decomp%periodic_x)
    geta = merge(int(decomp%gny), int(decomp%gny) + 2, decomp%periodic_y)
    geta_v = merge(int(decomp%gny), int(decomp%gny) + 1, decomp%periodic_y)
    allocate(zz3(decomp%is:decomp%ie, decomp%js:decomp%je, 0:decomp%nz + 1))
    allocate(var3(decomp%is:decomp%ie, decomp%js:decomp%je, decomp%nz))
    allocate(zsl(decomp%is:decomp%ie, decomp%js:decomp%je, ndep))
    allocate(vdep(ndep))
    zz3 = 0.0_rp; var3 = 0.0_rp
    zsl = 0.0_rp                     ! the boundary ring and halo stay 0 (only the interior is computed)
    do m = 1, ndep
      vdep(m) = real(vecdep(m), rp)
    enddo
    nfld = 0
    if (wrt_T_zslice) nfld = nfld + nt_zslice
    if (wrt_U_zslice) nfld = nfld + 1
    if (wrt_V_zslice) nfld = nfld + 1
    if (wrt_W_zslice) nfld = nfld + 1
    nxy = (ir1 - ir0 + 1) * (jr1 - jr0 + 1)    ! the largest of the rho, u and v slabs
    call io_init(1, 1)               ! no-op when history or restarts are on
    call io_init8(max(nfld, 1) * nxy * ndep + ndep, nxy * ndep)
    record = nrpf_zslice; nfile = 0; output_time = 0.0_rp
    on = .true.
    if (comm_rank() == 0) then
      write(*,'(a,es12.4,a,i0,a,i0,a,4l2)') 'zslice output: every ', output_period_zslice, ' s, ', nrpf_zslice, &
           ' records per file, ', ndep, ' depths; T, U, V, W =', wrt_T_zslice, wrt_U_zslice, wrt_V_zslice, &
           wrt_W_zslice
      do m = 1, ndep
        write(*,'(7x,a,i2,a,f8.2)') 'depth(', m, ')=', vecdep(m)
      enddo
      if (wrt_T_zslice) then
        do m = 1, nt_zslice
          write(*,'(7x,a,i2,2a)') 'tracers(', trc2zsc(m), ')=', trim(tr_name(m))
        enddo
      endif
    endif
  end subroutine init_zslice_output

  subroutine check_zslice_divides_rst()
    ! The CPU's precheck check_output_divides_rst(do_zslice, output_period_zslice,
    ! nrpf_zslice, 'zslice'): with restarts on, nrpf_zslice * output_period_zslice
    ! must evenly divide output_period_rst. Same condition; stops.
    real(8) :: newfile_freq
    if (.not. wrt_file_rst) return
    newfile_freq = real(nrpf_zslice, 8) * output_period_zslice
    if (newfile_freq > 0.0d0) then
      if (mod(real(output_period_rst, 8), newfile_freq) == 0.0d0) return
    endif
    if (comm_rank() == 0) then
      write(*,'(a)') 'ERROR [precheck/check_output_divides_rst]:'
      write(*,*) 'zslice frequency = ', newfile_freq, '. Restart frequency = ', real(output_period_rst, 8), &
           '. The frequency of writing the zslice file must be positive and evenly divide the restart', &
           ' frequency (this prevents writing partial zslice files).'
      flush(6)
    endif
    error stop 'zslice_out: nrpf_zslice * output_period_zslice must divide output_period_rst (see above)'
  end subroutine check_zslice_divides_rst

  subroutine wrt_zslice()
    ! Every step, after the step (the CPU's wrt_zslice).
    real(rp) :: tnow
    if (.not. on) return
    output_time = output_time + dt
    if (output_time >= output_period_zslice) then
      tnow = start_time + dt * real(iic - ntstart + 1, rp)
      call write_record(tnow)
      output_time = 0.0_rp
    endif
  end subroutine wrt_zslice

  subroutine write_record(tnow)
    real(rp), intent(in) :: tnow
    character(len=512) :: open_path
    integer :: m, is, js
    open_path = ''
    if (record >= nrpf_zslice) then
      nfile = nfile + 1
      record = 0
      call output_fname(root, 'zsl', tnow, fname)
      if (comm_rank() == 0) call create_file(fname)
      call compute_barrier()
      open_path = fname
    endif
    record = record + 1
    is = decomp%is; js = decomp%js
    call io_stage8_begin(IO_KIND_ZSL, record, nfile, tnow, open_path)
    if (have_io_server()) call io_stage8_vec('depth', vecdep(1:ndep))
    ! One field at a time through var3 and zsl (stream order: each kernel
    ! follows the staging of the field before it).
    if (wrt_T_zslice) then
      call set_zz(STAGGER_RHO)
      do m = 1, nt_zslice
        call gather_tracer(m)
        call interp_field()
        call io_stage8_3d(trim(tr_name(m)), zsl(is, js, 1), 1, ndep, ir0, ir1, jr0, jr1, ir0, jr0)
      enddo
    endif
    if (wrt_W_zslice) then
      ! the history file's w (his_io wrt_W): wvlcty_compute at time slot nnew, into var3
      call set_zz(STAGGER_RHO)
      call wvlcty_compute(var3, int(nnew, ip))
      call interp_field()
      call io_stage8_3d('w', zsl(is, js, 1), 1, ndep, ir0, ir1, jr0, jr1, ir0, jr0)
    endif
    if (wrt_U_zslice) then
      call set_zz(STAGGER_U)
      call gather_uv(STAGGER_U)
      call interp_field()
      call io_stage8_3d('u', zsl(is, js, 1), 1, ndep, iu0, iu1, jr0, jr1, 0, jr0)
    endif
    if (wrt_V_zslice) then
      call set_zz(STAGGER_V)
      call gather_uv(STAGGER_V)
      call interp_field()
      call io_stage8_3d('v', zsl(is, js, 1), 1, ndep, ir0, ir1, jv0, jv1, ir0, 0)
    endif
    call io_stage8_end()
    if (comm_rank() == 0) write(*,'(a,es14.6,a,i0,a,i0)') 'staged zslice t = ', tnow, '  rec = ', record, &
         '  file ', nfile
  end subroutine write_record

  subroutine set_zz(stagger)
    ! zz3(:,:,0:nz+1): the CPU's zz of calc_zslice for the interior points of
    ! the stagger: level depths relative to the free surface, 0 = bottom,
    ! 1..nz = z_r, nz+1 = surface (same expressions and operand order).
    integer, intent(in) :: stagger
    integer :: i, j, k, nx, ny, nz
    nx = decomp%nx; ny = decomp%ny; nz = decomp%nz
    if (stagger == STAGGER_RHO) then
#ifdef USE_CUDA
      !$cuf kernel do(2) <<<*, *, 0, work_stream>>>
#endif
      do j = 1, ny
        do i = 1, nx
          do k = 1, nz
            zz3(i, j, k) = z_r(i, j, k) - z_w(i, j, nz)
          enddo
          zz3(i, j, nz + 1) = z_w(i, j, nz) - z_w(i, j, nz)
          zz3(i, j, 0) = z_w(i, j, 0) - z_w(i, j, nz)
        enddo
      enddo
    elseif (stagger == STAGGER_U) then
#ifdef USE_CUDA
      !$cuf kernel do(2) <<<*, *, 0, work_stream>>>
#endif
      do j = 1, ny
        do i = 1, nx
          do k = 1, nz
            zz3(i, j, k) = 0.5_rp * (z_r(i, j, k) + z_r(i - 1, j, k)) - 0.5_rp * (z_w(i - 1, j, nz) + z_w(i, j, nz))
          enddo
          zz3(i, j, nz + 1) = 0.5_rp * (z_w(i - 1, j, nz) + z_w(i, j, nz)) - 0.5_rp * (z_w(i - 1, j, nz) + z_w(i, j, nz))
          zz3(i, j, 0) = 0.5_rp * (z_w(i - 1, j, 0) + z_w(i, j, 0)) - 0.5_rp * (z_w(i - 1, j, nz) + z_w(i, j, nz))
        enddo
      enddo
    else
#ifdef USE_CUDA
      !$cuf kernel do(2) <<<*, *, 0, work_stream>>>
#endif
      do j = 1, ny
        do i = 1, nx
          do k = 1, nz
            zz3(i, j, k) = 0.5_rp * (z_r(i, j, k) + z_r(i, j - 1, k)) - 0.5_rp * (z_w(i, j, nz) + z_w(i, j - 1, nz))
          enddo
          zz3(i, j, nz + 1) = 0.5_rp * (z_w(i, j, nz) + z_w(i, j - 1, nz)) - 0.5_rp * (z_w(i, j, nz) + z_w(i, j - 1, nz))
          zz3(i, j, 0) = 0.5_rp * (z_w(i, j, 0) + z_w(i, j - 1, 0)) - 0.5_rp * (z_w(i, j, nz) + z_w(i, j - 1, nz))
        enddo
      enddo
    endif
  end subroutine set_zz

  subroutine gather_tracer(m)
    ! var3 = sliced tracer m at time slot nnew (interior points).
    integer, intent(in) :: m
    integer :: i, j, k, nx, ny, nz, n, itr, itp
    nx = decomp%nx; ny = decomp%ny; nz = decomp%nz; n = nnew
    itr = tr_t(m); itp = tr_p(m)
    if (itr > 0) then
#ifdef USE_CUDA
      !$cuf kernel do(3) <<<*, *, 0, work_stream>>>
#endif
      do k = 1, nz
        do j = 1, ny
          do i = 1, nx
            var3(i, j, k) = t(i, j, k, n, itr)
          enddo
        enddo
      enddo
    else
#ifdef USE_CUDA
      !$cuf kernel do(3) <<<*, *, 0, work_stream>>>
#endif
      do k = 1, nz
        do j = 1, ny
          do i = 1, nx
            var3(i, j, k) = real(tp(itp, tpcol(i, j), k, n), rp)
          enddo
        enddo
      enddo
    endif
  end subroutine gather_tracer

  subroutine gather_uv(stagger)
    ! var3 = u or v at time slot nnew (interior points).
    integer, intent(in) :: stagger
    integer :: i, j, k, nx, ny, nz, n
    nx = decomp%nx; ny = decomp%ny; nz = decomp%nz; n = nnew
    if (stagger == STAGGER_U) then
#ifdef USE_CUDA
      !$cuf kernel do(3) <<<*, *, 0, work_stream>>>
#endif
      do k = 1, nz
        do j = 1, ny
          do i = 1, nx
            var3(i, j, k) = u(i, j, k, n)
          enddo
        enddo
      enddo
    else
#ifdef USE_CUDA
      !$cuf kernel do(3) <<<*, *, 0, work_stream>>>
#endif
      do k = 1, nz
        do j = 1, ny
          do i = 1, nx
            var3(i, j, k) = v(i, j, k, n)
          enddo
        enddo
      enddo
    endif
  end subroutine gather_uv

  subroutine interp_field()
    ! zsl(:,:,m) = var3 at depth vdep(m) below the surface: the CPU's
    ! zslice_levels (bracketing level or flag) and zslice_interp, per point
    ! (interior points; same tests, order and expressions).
    integer :: i, j, k, m, kk, nx, ny, nz, nd
    real(rp) :: zlev, dpth, val
    nx = decomp%nx; ny = decomp%ny; nz = decomp%nz; nd = ndep
#ifdef USE_CUDA
    !$cuf kernel do(2) <<<*, *, 0, work_stream>>>
#endif
    do j = 1, ny
      do i = 1, nx
        do m = 1, nd
          zlev = vdep(m)
          dpth = zz3(i, j, nz + 1) - zz3(i, j, 0)
          if (rmask(i, j) < 0.5_rp) then
            kk = -3                                       ! masked out
          elseif (dpth * (zlev - zz3(i, j, nz + 1)) > 0.0_rp) then
            kk = nz + 2                                   ! above surface
          elseif (dpth * (zlev - zz3(i, j, nz)) > 0.0_rp) then
            kk = nz                                       ! below surface, but above z_r(N)
          elseif (dpth * (zz3(i, j, 0) - zlev) > 0.0_rp) then
            kk = -2                                       ! below bottom
          elseif (dpth * (zz3(i, j, 1) - zlev) > 0.0_rp) then
            kk = 0                                        ! above bottom, but below z_r(1)
          else
            kk = -1                                       ! to search
          endif
          if (kk == -1) then
            do k = nz - 1, 1, -1
              if (kk == -1) then
                if ((zz3(i, j, k + 1) - zlev) * (zlev - zz3(i, j, k)) >= 0.0_rp) kk = k
              endif
            enddo
          endif
          if (kk == -3 .or. kk == -2 .or. kk == nz + 2 .or. kk == -1) then
            val = 0.0_rp
          elseif (kk == nz) then
            val = var3(i, j, nz) &
                 + (zlev - zz3(i, j, nz)) * (var3(i, j, nz) - var3(i, j, nz - 1)) &
                 / (zz3(i, j, nz) - zz3(i, j, nz - 1))
          elseif (kk == 0) then
            val = var3(i, j, 1) &
                 - (zz3(i, j, 1) - zlev) * (var3(i, j, 2) - var3(i, j, 1)) &
                 / (zz3(i, j, 2) - zz3(i, j, 1))
          else
            val = (var3(i, j, kk) * (zz3(i, j, kk + 1) - zlev) &
                 + var3(i, j, kk + 1) * (zlev - zz3(i, j, kk)) &
                 ) / (zz3(i, j, kk + 1) - zz3(i, j, kk))
          endif
          zsl(i, j, m) = val
        enddo
      enddo
    enddo
  end subroutine interp_field

  subroutine create_file(path)
    ! The CPU's def_vars_zslice: depth(depth); tracers (xi_rho, eta_rho, depth,
    ! time), u (xi_u, eta_rho, depth, time), v (xi_rho, eta_v, depth, time), double.
    character(len=*), intent(in) :: path
    integer :: ncid, d_t, d_xi, d_eta, d_xiu, d_etav, d_dep, id, n, m
    real(rp) :: dep(max_ndep)
    n = index(path, '/', back=.true.)
    if (n > 1) call execute_command_line('mkdir -p "'//path(1:n-1)//'"', wait=.true.)
    call nc_create(trim(path), ncid)
    d_t = nc_def_dim(ncid, 'time', 0)
    d_xi = nc_def_dim(ncid, 'xi_rho', gxi)
    d_xiu = nc_def_dim(ncid, 'xi_u', gxi_u)
    d_eta = nc_def_dim(ncid, 'eta_rho', geta)
    d_etav = nc_def_dim(ncid, 'eta_v', geta_v)
    d_dep = nc_def_dim(ncid, 'depth', ndep)
    id = nc_def_var(ncid, 'ocean_time', (/d_t/))
    call nc_put_att_text(ncid, 'ocean_time', 'long_name', refdatestr)
    call nc_put_att_text(ncid, 'ocean_time', 'units', 'second')
    id = nc_def_var(ncid, 'depth', (/d_dep/))
    call nc_put_att_text(ncid, 'depth', 'long_name', 'depth of the slice relative to the free surface (z - zeta)')
    call nc_put_att_text(ncid, 'depth', 'units', 'meter')
    if (wrt_T_zslice) then
      do m = 1, nt_zslice
        id = nc_def_var(ncid, trim(tr_name(m)), (/d_xi, d_eta, d_dep, d_t/))
        call nc_put_att_text(ncid, trim(tr_name(m)), 'long_name', trim(tr_lname(m)))
        call nc_put_att_text(ncid, trim(tr_name(m)), 'units', trim(tr_units(m)))
      enddo
    endif
    if (wrt_W_zslice) then
      id = nc_def_var(ncid, 'w', (/d_xi, d_eta, d_dep, d_t/))
      call nc_put_att_text(ncid, 'w', 'long_name', 'vertical velocity')
      call nc_put_att_text(ncid, 'w', 'units', 'meter second-1')
    endif
    if (wrt_U_zslice) then
      id = nc_def_var(ncid, 'u', (/d_xiu, d_eta, d_dep, d_t/))
      call nc_put_att_text(ncid, 'u', 'long_name', 'u-momentum component')
      call nc_put_att_text(ncid, 'u', 'units', 'meter second-1')
    endif
    if (wrt_V_zslice) then
      id = nc_def_var(ncid, 'v', (/d_xi, d_etav, d_dep, d_t/))
      call nc_put_att_text(ncid, 'v', 'long_name', 'v-momentum component')
      call nc_put_att_text(ncid, 'v', 'units', 'meter second-1')
    endif
    call nc_put_att_text(ncid, '', 'title', 'roms_gpu z-slice output')
    call nc_put_att_text(ncid, '', 'zslice_rule', 'linear in z between levels; linear extrapolation above '// &
         'z_r(N) and below z_r(1); 0 on land, below the bottom and above the surface; 0 on the boundary rows')
    call fs_global_atts(ncid)   ! barotropic scheme (&implicit_fs)
    call sponge_global_atts(ncid)   ! sponge layer (&v_sponge_settings)
    call nc_enddef(ncid)
    if (.not. have_io_server()) then
      ! the compute rank writes the file itself (netCDF): depth now
      dep(1:ndep) = real(vecdep(1:ndep), rp)
      call nc_put_1d(ncid, 'depth', dep(1:ndep))
    endif
    call nc_close(ncid)
    write(*,'(a,a)') 'created zslice file: ', trim(path)
  end subroutine create_file

end module zslice_out
