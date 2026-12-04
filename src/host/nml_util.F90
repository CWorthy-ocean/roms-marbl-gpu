module nml_util
  ! Helpers shared by the namelist readers: the "not set" markers of required
  ! keys, the stop after a failed group read, and the stop on a setting that
  ! the GPU model cannot honour. Messages follow ucla-roms.
  use kinds
  use nc_io, only: iomsg_text
  implicit none
  private
  public :: nml_unset, nml_unset_int
  public :: nml_stop, nml_stop_required, nml_off, nml_not_gpu, nml_require_real, nml_require_int

  ! a required key that is still one of these after its group was read was left out
  real(rp), parameter :: nml_unset = -9.99e33_rp
  integer(ip), parameter :: nml_unset_int = -huge(1_ip)

contains

  subroutine nml_stop(ios, msg, group)
    ! After the read of an optional group: absent (end of file, ios < 0) is
    ! fine; present but unreadable (ios > 0: an unknown key, a bad value)
    ! stops, since the rest of the group would silently keep its defaults.
    integer, intent(in) :: ios
    character(len=*), intent(in) :: msg, group
    if (ios <= 0) return
    write(*,'(4a)') 'ERROR: could not read ', group, ' section of namelist file: ', trim(iomsg_text(msg))
    error stop 'read_namelist: unreadable namelist group (see above)'
  end subroutine nml_stop

  subroutine nml_stop_required(ios, msg, group)
    ! After the read of a required group: absent or unreadable stops.
    integer, intent(in) :: ios
    character(len=*), intent(in) :: msg, group
    if (ios == 0) return
    if (ios < 0) then
      write(*,'(3a)') 'ERROR: the ', group, ' section is required in the namelist file, but it is missing'
      error stop 'read_namelist: required namelist group missing (see above)'
    endif
    call nml_stop(ios, msg, group)
  end subroutine nml_stop_required

  subroutine nml_off(group, key, on, what)
    ! Stops when the logical `key` of `group` is .true. for a feature `what`
    ! that the GPU model does not have.
    character(len=*), intent(in) :: group, key, what
    logical, intent(in) :: on
    if (.not. on) return
    write(*,'(7a)') 'ERROR: ', group, ' ', key, ' = .true.: ', what, ' is not available on the GPU model.'
    error stop 'read_namelist: setting not available on the GPU model (see above)'
  end subroutine nml_off

  subroutine nml_not_gpu(group, key, value, what)
    ! Stops on a value of `key` that the GPU model does not have.
    character(len=*), intent(in) :: group, key, value, what
    write(*,'(8a)') 'ERROR: ', group, ' ', key, ' = ', value, ': ', what
    error stop 'read_namelist: setting not available on the GPU model (see above)'
  end subroutine nml_not_gpu

  subroutine nml_require_real(group, key, value)
    character(len=*), intent(in) :: group, key
    real(rp), intent(in) :: value
    if (value /= nml_unset) return
    write(*,'(4a)') 'ERROR: ', group, ' ', key // ' is required (no default)'
    error stop 'read_namelist: required namelist key missing (see above)'
  end subroutine nml_require_real

  subroutine nml_require_int(group, key, value)
    character(len=*), intent(in) :: group, key
    integer(ip), intent(in) :: value
    if (value /= nml_unset_int) return
    write(*,'(4a)') 'ERROR: ', group, ' ', key // ' is required (no default)'
    error stop 'read_namelist: required namelist key missing (see above)'
  end subroutine nml_require_int

end module nml_util
