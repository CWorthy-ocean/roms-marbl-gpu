module namelist_scan
  ! Start-up scan of the namelist file as text, for what the readers of the
  ! individual groups cannot see: a group no reader knows (a misspelled name
  ! is otherwise skipped without a word) and a group or key that a release
  ! retired (an old namelist then stops with the new name, instead of a bare
  ! "could not read" or no message at all). The tables are those of ucla-roms
  ! (src/namelist_scan_mod.F90), with a few GPU-only entries at the end of
  ! `retired`; the text comes from namelist_text, whose lexer strips comments
  ! and masks strings.
  !
  ! To retire a key or a group, add one line to `retired`. To add a group
  ! that the model reads, add its name to `known_groups`.
  !
  ! Every rank scans the file (a few kB), so all ranks, writers included,
  ! stop together; world rank 0 prints the report.
  use comm_mod, only: comm_world_rank
  use namelist_text, only: txt, txt_raw, load_text, unload_text
  implicit none
  private

  public :: scan_namelist

  integer, parameter :: name_len = 32
  character(len=*), parameter :: convert_hint = 'Tools-Roms/convert_cppdefs.py converts old namelists.'

  !-----------------------------------------------------------------------
  ! Retired groups and keys: (old group, old key or blank for the whole
  ! group, what replaces it). The message for a group reads "<old> has moved to
  ! <new>". For a key it reads "<key> has moved to <where>" when <new> is the same
  ! key "in <where>", "<key> is now named <new>" otherwise, and "<key> is gone:
  ! <new>" when `gone` is set (a key with no replacement key).
  !-----------------------------------------------------------------------
  type :: retired_t
    character(len=name_len) :: group
    character(len=name_len) :: key
    character(len=96)       :: new
    logical                 :: gone = .false.
  end type retired_t

  type(retired_t), parameter :: retired(*) = [ &
  & retired_t('SPONGE_TUNE_SETTINGS', 'UB_TUNE', 'apply_sponge_tune in SPONGE_TUNE_SETTINGS'), &
  & retired_t('TIDES_SETTINGS', '', 'TIDAL_FRC_SETTINGS'), &
  & retired_t('PERIODIC_SETTINGS', '', 'BOUNDARY_SETTINGS (with the same keys)'), &
  & retired_t('OPEN_BOUNDARY_SETTINGS', '', 'BOUNDARY_SETTINGS (with the same keys)'), &
  & retired_t('UBIND_SETTINGS', '', 'BOUNDARY_SETTINGS (with the same key, ubind)'), &
  & retired_t('SSS_CORRECTION', '', 'SURFACE_RESTORING_SETTINGS (dSSSdt, with restore_sss)'), &
  & retired_t('SST_CORRECTION', '', 'SURFACE_RESTORING_SETTINGS (dSSTdt, with restore_sst)'), &
  & retired_t('DIC_ALK_CORRECTION', '', 'SURFACE_RESTORING_SETTINGS (dCdt, with restore_dic_alk)'), &
  & retired_t('RHO0_SETTINGS', '', 'EOS_SETTINGS (with the same key, rho0)'), &
  & retired_t('LIN_RHO_EOS_SETTINGS', '', 'EOS_SETTINGS (with the same keys)'), &
  & retired_t('SURF_FRC_SETTINGS', 'SFLX_CORR', 'restore_sss in SURFACE_RESTORING_SETTINGS'), &
  & retired_t('SURF_FRC_SETTINGS', 'QCORRECTION', 'restore_sst in SURFACE_RESTORING_SETTINGS'), &
  & retired_t('SURF_FRC_SETTINGS', 'CFLX_CORR', 'restore_dic_alk in SURFACE_RESTORING_SETTINGS'), &
  & retired_t('NUMERICS_SETTINGS', 'EOS', 'eos in EOS_SETTINGS'), &
  & retired_t('BGC_SETTINGS', 'USE_XCO2AIR_FORCING', 'use_xco2air_forcing in MARBL_BIOGEOCHEMISTRY_SETTINGS'), &
  & retired_t('BGC_SETTINGS', 'USE_NOX_FORCING', 'use_nox_forcing in MARBL_BIOGEOCHEMISTRY_SETTINGS'), &
  & retired_t('BGC_SETTINGS', 'USE_NHY_FORCING', 'use_nhy_forcing in MARBL_BIOGEOCHEMISTRY_SETTINGS'), &
  & retired_t('BGC_SETTINGS', 'XCO2AIR_DEFAULT', 'xco2air_default in MARBL_BIOGEOCHEMISTRY_SETTINGS'), &
  & retired_t('BGC_SETTINGS', 'INTERP_BGC_FRC', 'interp_bgc_frc in MARBL_BIOGEOCHEMISTRY_SETTINGS'), &
  & retired_t('CDR_FRC_SETTINGS', 'CDR_FORCING_PARAMETERIZED', 'cdr_forcing_type in CDR_FRC_SETTINGS'), &
  & retired_t('CDR_FRC_SETTINGS', 'CDR_FORCING_DEPTH_PROFILES', 'cdr_forcing_type in CDR_FRC_SETTINGS'), &
  & retired_t('CDR_FRC_SETTINGS', 'CDR_FORCING_3D', 'cdr_forcing_type in CDR_FRC_SETTINGS'), &
  & retired_t('VERTICAL_MIXING_SETTINGS', 'LMD_MIXING', 'vmix_scheme in VERTICAL_MIXING_SETTINGS'), &
  & retired_t('VERTICAL_MIXING_SETTINGS', 'ANA_VMIX', 'vmix_scheme in VERTICAL_MIXING_SETTINGS'), &
  & retired_t('V_SPONGE_SETTINGS', 'USE_BOUNDARY_SPONGE', 'v_sponge = 0 (and v_sponge_trc = 0) means no sponge', .true.), &
  & retired_t('PIO_SETTINGS', 'PARALLEL_IO', 'parallel I/O is decided by the build (make PIO=yes), not the namelist', &
  & .true.), &
  & retired_t('BGC_SETTINGS', 'OUTPUT_PERIOD_BGC_HIS_DIA', 'output_period_bgc_dia_his in BGC_SETTINGS'), &
  & retired_t('BGC_SETTINGS', 'NRPF_BGC_HIS_DIA', 'nrpf_bgc_dia_his in BGC_SETTINGS'), &
  & retired_t('BGC_SETTINGS', 'OUTPUT_PERIOD_BGC_AVG_DIA', 'output_period_bgc_dia_avg in BGC_SETTINGS'), &
  & retired_t('BGC_SETTINGS', 'NRPF_BGC_AVG_DIA', 'nrpf_bgc_dia_avg in BGC_SETTINGS'), &
  & retired_t('UPSCALE_SETTINGS', 'OUTPUT_PERIOD_USCL', 'output_period_upscale in UPSCALE_SETTINGS'), &
  & retired_t('UPSCALE_SETTINGS', 'NRPF_USCL', 'nrpf_upscale in UPSCALE_SETTINGS'), &
  & retired_t('REFERENCE_DATE_SETTINGS', '', 'TIME_STEPPING (with the same key, reference_date)'), &
  & retired_t('STDOUT_DIAG_SETTINGS', '', 'TIME_STEPPING (with the same key, code_check_mode)'), &
  & retired_t('LATERAL_VISC_SETTINGS', '', 'HORIZONTAL_MIXING_SETTINGS (with the same key, visc2)'), &
  & retired_t('TRACER_DIFF2', '', 'HORIZONTAL_MIXING_SETTINGS (with the same key, tnu2)'), &
  & retired_t('GAMMA2_SETTINGS', '', 'HORIZONTAL_MIXING_SETTINGS (with the same key, gamma2)'), &
  ! GPU-ONLY RETIRED ENTRIES: names of earlier releases that the GPU model no longer reads. This block
  ! ends the table; tools/check_namelist_template.py compares the entries above it with ucla-roms.
  & retired_t('PARAM_SETTINGS', 'N', 'nz in PARAM_SETTINGS'), &
  & retired_t('INITIAL_CONDITIONS', 'ININAME', 'inifile in INITIAL_CONDITIONS'), &
  & retired_t('INITIAL_CONDITIONS', 'NRREC', 'a run starts from the last record of inifile', .true.), &
  & retired_t('FORCING_FILES', 'FRCFILE', 'frcfiles in FORCING_FILES'), &
  & retired_t('PASSIVE_TRACERS', 'N_PASSIVE', 'nt_passive in PARAM_SETTINGS'), &
  & retired_t('PASSIVE_TRACERS', 'WRITE_PASSIVE', 'wrt_passive in TS_OUTPUT_SETTINGS') &
  & ]

  !-----------------------------------------------------------------------
  ! The groups of the ucla-roms namelist, then the groups that only the GPU
  ! model reads (TILE_SETTINGS, PASSIVE_TRACERS) and one that ucla-roms
  ! accepts without a reader (ERROR_HANDLING_SETTINGS). Every present group
  ! is read: the GPU reads each one with the key list of ucla-roms.
  !-----------------------------------------------------------------------
  character(len=name_len), parameter :: known_groups(*) = [character(len=name_len) :: &
  & 'PARAM_SETTINGS', 'GRID_SETTINGS', 'S_COORD', 'TIME_STEPPING', 'INITIAL_CONDITIONS', &
  & 'SIMULATION_NAME_SETTINGS', 'FORCING_FILES', 'EOS_SETTINGS', 'BOTTOM_DRAG_SETTINGS', &
  & 'HORIZONTAL_MIXING_SETTINGS', 'VERTICAL_MIXING_SETTINGS', 'V_SPONGE_SETTINGS', &
  & 'BOUNDARY_SETTINGS', 'NUMERICS_SETTINGS', 'TRACER_ADVECTION_SETTINGS', &
  & 'IMPLICIT_FS', 'NHMG_SETTINGS', 'PIO_SETTINGS', &
  & 'SURF_FRC_SETTINGS', 'SURF_FLX_OUTPUT_SETTINGS', 'SURFACE_RESTORING_SETTINGS', &
  & 'BASIC_OUTPUT_SETTINGS', 'TS_OUTPUT_SETTINGS', 'FRC_OUTPUT_SETTINGS', &
  & 'DIAGNOSTICS_SETTINGS', 'RANDOM_OUTPUT_SETTINGS', &
  & 'EXTRACT_DATA_SETTINGS', 'CALC_PFLX_SETTINGS', 'SPONGE_TUNE_SETTINGS', 'ZSLICE_SETTINGS', &
  & 'UPSCALE_SETTINGS', 'PARTICLES_SETTINGS', 'RIVER_FRC_SETTINGS', 'TIDAL_FRC_SETTINGS', &
  & 'PIPE_FRC_SETTINGS', 'MARBL_BIOGEOCHEMISTRY_SETTINGS', 'BGC_SETTINGS', &
  & 'CDR_FRC_SETTINGS', 'CDR_OUTPUT_SETTINGS', 'CDR_LITE_SETTINGS', 'CDR_LITE_OUTPUT_SETTINGS', &
  & 'CDR_GAS_EXCH_OUTPUT_SETTINGS', &
  & 'TILE_SETTINGS', 'PASSIVE_TRACERS', 'ERROR_HANDLING_SETTINGS' ]


  integer :: nerr = 0
  logical :: talk = .false.

contains

  subroutine scan_namelist(path)
    ! Walks the text for groups ("&name" up to "/" or "&end") and the keys in
    ! them (the identifier before each "="; values never hold "=", and strings
    ! are masked), reports every retired or unknown name, then stops the run.
    character(len=*), intent(in) :: path
    integer :: i, j, n
    logical :: in_group
    character(len=name_len) :: group

    if (.not. load_text(path)) return   ! a missing namelist is reported by load_case
    talk = (comm_world_rank() == 0)
    nerr = 0
    n = len(txt)
    in_group = .false.
    group = ''
    i = 1
    do while (i <= n)
      if (.not. in_group) then
        if (txt(i:i) == '&' .or. txt(i:i) == '$') then
          j = i + 1
          do while (j <= n)
            if (.not. is_name_char(txt(j:j))) exit
            j = j + 1
          end do
          if (j > i + 1) then
            group = to_upper(txt(i+1:j-1))
            call check_group(txt_raw(i+1:j-1), group)
            in_group = group /= 'END'
          end if
          i = j
        else
          i = i + 1
        end if
      else
        select case (txt(i:i))
        case ('=')
          call check_key(group, txt(1:i-1))
          i = i + 1
        case ('/')
          in_group = .false.
          i = i + 1
        case ('&', '$')
          if (i + 3 <= n) then
            if (txt(i+1:i+3) == 'end') in_group = .false.
          end if
          i = i + 1
        case default
          i = i + 1
        end select
      end if
    end do
    call unload_text()

    if (nerr > 0) then
      if (talk) then
        write(*,'(a,i0,a)') 'namelist_scan: ', nerr, ' problem(s) in the namelist file; stopping.'
        flush(6)
      endif
      error stop 'namelist_scan: retired or unknown namelist names (see above)'
    endif
  end subroutine scan_namelist

  subroutine report(info)
    character(len=*), intent(in) :: info
    nerr = nerr + 1
    if (talk) write(*,'(2a)') 'ERROR [namelist_scan/scan_namelist]: ', info
  end subroutine report

  subroutine check_group(typed, group)
    ! `typed`: the group name as written, `group`: in upper case
    character(len=*), intent(in) :: typed
    character(len=*), intent(in) :: group
    integer :: k

    do k = 1, size(retired)
      if (retired(k)%key /= '') cycle
      if (retired(k)%group == group) then
        call report('namelist section &'//trim(typed)//' has moved to '//trim(retired(k)%new)//'. '//convert_hint)
        return
      end if
    end do
    if (any(known_groups == group)) return
    if (group == 'END') return
    call report('unknown namelist section &'//trim(typed)//' (misspelled?)')
  end subroutine check_group

  subroutine check_key(group, before)
    ! `before`: the text up to an "=" outside a string
    character(len=*), intent(in) :: group, before
    character(len=name_len) :: key
    character(len=len(retired(1)%new)) :: new
    character(len=256) :: text
    integer :: k, sp
    logical :: moved

    call key_before(before, key)
    if (key == '') return
    do k = 1, size(retired)
      if (retired(k)%key == '') cycle
      if (retired(k)%group == group .and. retired(k)%key == to_upper(key)) then
        new = retired(k)%new
        sp = index(new, ' ')             ! the first word of `new` ends here
        moved = .false.
        if (sp > 1 .and. sp + 3 <= len(new)) then
          moved = to_upper(new(1:sp-1)) == retired(k)%key .and. new(sp:sp+3) == ' in '
        end if
        if (retired(k)%gone) then
          text = ' is gone: '//trim(new)
        else if (moved) then
          text = ' has moved to '//trim(new(sp+4:))
        else
          text = ' is now named '//trim(new)
        end if
        call report('namelist section &'//trim(group)//': '//trim(to_lower(retired(k)%key))// &
        & trim(text)//'. '//convert_hint)
      end if
    end do
  end subroutine check_key

  subroutine key_before(before, key)
    ! The key name that ends `before`: the leftmost identifier of
    ! name, name(...), name%part, name(...)%part ... (blank if there is none)
    character(len=*), intent(in) :: before
    character(len=*), intent(out) :: key
    integer :: e, b, depth

    key = ''
    e = len_trim(before)
    do
      if (e < 1) return
      if (before(e:e) == ')') then       ! subscript: skip back to its "("
        depth = 0
        do while (e >= 1)
          if (before(e:e) == ')') depth = depth + 1
          if (before(e:e) == '(') depth = depth - 1
          e = e - 1
          if (depth == 0) exit
        end do
        e = len_trim(before(1:e))
        if (e < 1) return
      end if
      b = e
      do while (b >= 1)
        if (.not. is_name_char(before(b:b))) exit
        b = b - 1
      end do
      if (b == e) return                 ! no identifier here
      key = before(b+1:e)
      e = len_trim(before(1:b))
      if (e < 1) return
      if (before(e:e) /= '%') return
      e = len_trim(before(1:e-1))
    end do
  end subroutine key_before

  logical function is_name_char(c)
    character(len=1), intent(in) :: c
    is_name_char = (c >= 'a' .and. c <= 'z') .or. (c >= 'A' .and. c <= 'Z') .or. &
    &              (c >= '0' .and. c <= '9') .or. c == '_'
  end function is_name_char

  function to_upper(s) result(u)
    character(len=*), intent(in) :: s
    character(len=len(s)) :: u
    integer :: k
    u = s
    do k = 1, len(s)
      if (s(k:k) >= 'a' .and. s(k:k) <= 'z') u(k:k) = achar(iachar(s(k:k)) - 32)
    end do
  end function to_upper

  function to_lower(s) result(l)
    character(len=*), intent(in) :: s
    character(len=len(s)) :: l
    integer :: k
    l = s
    do k = 1, len(s)
      if (s(k:k) >= 'A' .and. s(k:k) <= 'Z') l(k:k) = achar(iachar(s(k:k)) + 32)
    end do
  end function to_lower

end module namelist_scan
