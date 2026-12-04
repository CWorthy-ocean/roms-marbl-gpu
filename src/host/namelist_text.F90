module namelist_text
  ! The namelist file as one string, for the start-up scan that must see
  ! more than the namelist readers do (namelist_scan). Comments
  ! are removed, the contents of quoted strings are replaced by '_' so that a
  ! '/' or '&' in a file path cannot end or start a group, and lines are
  ! joined with one blank; a tab outside a string becomes a blank. txt is lower case; txt_raw has the same length and
  ! keeps the case of the names (for messages).
  implicit none
  private
  public :: txt, txt_raw, load_text, unload_text

  character(len=:), allocatable :: txt, txt_raw

contains

  logical function load_text(path) result(ok)
    ! Reads the namelist into txt and txt_raw; .false. if it cannot be opened.
    character(len=*), intent(in) :: path
    character(len=4096) :: line, raw
    character(len=1) :: q
    integer :: unit, ios, i, n
    logical :: inq
    ok = .false.
    open(newunit=unit, file=trim(path), status='old', action='read', iostat=ios)
    if (ios /= 0) return
    txt = ''
    txt_raw = ''
    inq = .false.; q = ' '
    do
      read(unit, '(a)', iostat=ios) line
      if (ios /= 0) exit
      n = len_trim(line)
      do i = 1, n
        if (inq) then
          if (line(i:i) == q) then
            inq = .false.
          else
            line(i:i) = '_'
          endif
        elseif (line(i:i) == '''' .or. line(i:i) == '"') then
          inq = .true.; q = line(i:i)
        elseif (line(i:i) == '!') then
          line(i:n) = ' '
          exit
        elseif (line(i:i) == achar(9)) then
          line(i:i) = ' '          ! a tab is a blank (key<TAB>= must find the key; len_trim does not strip tabs)
        endif
      enddo
      raw = line
      do i = 1, n
        if (line(i:i) >= 'A' .and. line(i:i) <= 'Z') line(i:i) = achar(iachar(line(i:i)) + 32)
      enddo
      txt = txt // trim(line) // ' '
      txt_raw = txt_raw // trim(raw) // ' '
    enddo
    close(unit)
    ok = .true.
  end function load_text

  subroutine unload_text()
    if (allocated(txt)) deallocate(txt)
    if (allocated(txt_raw)) deallocate(txt_raw)
  end subroutine unload_text

end module namelist_text
