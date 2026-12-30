; Validation, upgrade/downgrade protection, running-app check, and safe uninstall helpers.

!ifndef INSTALLER_CHECKS_NSH
!define INSTALLER_CHECKS_NSH

!include "LogicLib.nsh"
!include "WordFunc.nsh"
!include "FileFunc.nsh"
!include "TextFunc.nsh"

; Abort cleanly if ConvFormer-Nano.exe is currently running (never kills unrelated processes).
!macro CHECK_APP_NOT_RUNNING UN_PREFIX
Function ${UN_PREFIX}CheckAppNotRunning
  Push $0
  Push $1
  ; Query only ConvFormer-Nano.exe via Windows built-in tasklist (no plugins, no kills).
  nsExec::ExecToStack '"$SYSDIR\tasklist.exe" /FI "IMAGENAME eq ${MAIN_EXE_NAME}" /NH'
  Pop $0
  Pop $1
  ${If} $0 == 0
    Push $2
    ${WordFind} "$1" "${MAIN_EXE_NAME}" "E+1{" $2
    IfErrors app_not_running
      Pop $2
      ${If} ${Silent}
        SetErrorLevel 5
        Abort
      ${Else}
        MessageBox MB_OK|MB_ICONEXCLAMATION "${PRODUCT_NAME} is currently running.$\r$\n$\r$\nPlease close ${PRODUCT_NAME} before continuing, then run this wizard again.$\r$\n$\r$\n(No unrelated Python, Streamlit, or browser processes will be terminated.)"
        Abort
      ${EndIf}
    app_not_running:
    Pop $2
  ${EndIf}
  Pop $1
  Pop $0
FunctionEnd
!macroend

!insertmacro CHECK_APP_NOT_RUNNING ""
!insertmacro CHECK_APP_NOT_RUNNING "un."

; Reject unsafe installation paths: drive roots, Windows/system dirs, user profile root,
; writable user data directory, source repository, or unrelated non-empty directories.
Function IsSafeInstallDir
  Exch $R0 ; candidate path
  Push $R1
  Push $R2
  Push $R3
  StrCpy $R3 "OK"

  ; Trim trailing backslash for comparison (except drive root check)
  StrLen $R1 $R0
  ${If} $R1 <= 3
    StrCpy $R3 "Installation directly into a drive root is not allowed."
    Goto done
  ${EndIf}

  ; Normalize without trailing backslash
  StrCpy $R2 $R0 1 -1
  ${If} $R2 == "\"
    StrCpy $R0 $R0 -1
  ${EndIf}

  ; Forbidden system / profile / data roots
  ${If} $R0 == $WINDIR
  ${OrIf} $R0 == $SYSDIR
  ${OrIf} $R0 == $PROFILE
  ${OrIf} $R0 == $LOCALAPPDATA
  ${OrIf} $R0 == $APPDATA
  ${OrIf} $R0 == $PROGRAMFILES
  ${OrIf} $R0 == $PROGRAMFILES64
  ${OrIf} $R0 == "${USER_DATA_DIR}"
    StrCpy $R3 "Selected folder is a protected system, profile, or user-data directory. Choose a dedicated subfolder such as ${DEFAULT_INSTALL_DIR}."
    Goto done
  ${EndIf}

  ; Reject installing directly into the source repository
  ${If} ${FileExists} "$R0\.git\HEAD"
    ${If} ${FileExists} "$R0\desktop\launcher.py"
      StrCpy $R3 "Cannot install directly into the source code repository."
      Goto done
    ${EndIf}
  ${EndIf}

  ; If directory exists, allow only if empty OR owned by ConvFormer-Nano
  ${If} ${FileExists} "$R0\*.*"
    ${IfNot} ${FileExists} "$R0\${OWNERSHIP_MARKER}"
      FindFirst $R1 $R2 "$R0\*.*"
      loop_check:
        StrCmp $R2 "" empty_dir
        StrCmp $R2 "." next_entry
        StrCmp $R2 ".." next_entry
          FindClose $R1
          StrCpy $R3 "The selected directory already contains unrelated files. Please choose an empty folder or the default location."
          Goto done
        next_entry:
          FindNext $R1 $R2
          Goto loop_check
      empty_dir:
      FindClose $R1
    ${EndIf}
  ${EndIf}

done:
  Pop $R2
  Pop $R1
  Exch $R3
FunctionEnd

Function ValidateInstallDirOnLeave
  Push $0
  Push $INSTDIR
  Call IsSafeInstallDir
  Pop $0
  ${If} $0 != "OK"
    MessageBox MB_OK|MB_ICONSTOP "$0"
    Pop $0
    Abort
  ${EndIf}

  ; Verify write permissions (creating parent if needed via a probe file)
  CreateDirectory "$INSTDIR"
  ClearErrors
  FileOpen $0 "$INSTDIR\.convformer_write_probe" w
  ${If} ${Errors}
    MessageBox MB_OK|MB_ICONSTOP "Cannot write to the selected directory:$\r$\n$INSTDIR$\r$\n$\r$\nPlease choose a folder writable by your Windows account."
    Pop $0
    Abort
  ${EndIf}
  FileClose $0
  Delete "$INSTDIR\.convformer_write_probe"
  Pop $0
FunctionEnd

; Check existing installation for fresh install / repair / upgrade / blocked downgrade.
Function CheckExistingInstallation
  Push $0
  Push $1
  ReadRegStr $0 HKCU "${REG_UNINSTALL_KEY}" "DisplayVersion"
  ${If} $0 != ""
    ${VersionCompare} "$0" "${PRODUCT_VERSION}" $1
    ${If} $1 == 1
      ; Installed version is NEWER than this installer -> block downgrade
      ${If} ${Silent}
        SetErrorLevel 4
        Abort
      ${Else}
        MessageBox MB_OK|MB_ICONSTOP "A newer version of ${PRODUCT_NAME} ($0) is already installed.$\r$\n$\r$\nDowngrading to ${PRODUCT_VERSION} is blocked to protect your application data."
        Abort
      ${EndIf}
    ${ElseIf} $1 == 2
      ; Older version -> upgrade while preserving user data
      ${IfNot} ${Silent}
        MessageBox MB_OKCANCEL|MB_ICONINFORMATION "An older version of ${PRODUCT_NAME} ($0) was detected.$\r$\n$\r$\nSetup will upgrade it to ${PRODUCT_VERSION} while preserving your scan history and reports under ${USER_DATA_DIR}." IDOK ok_upgrade
        Abort
        ok_upgrade:
      ${EndIf}
    ${ElseIf} $1 == 0
      ; Same version -> repair/reinstall
      ${IfNot} ${Silent}
        MessageBox MB_OKCANCEL|MB_ICONINFORMATION "${PRODUCT_NAME} ${PRODUCT_VERSION} is already installed.$\r$\n$\r$\nContinue to repair/reinstall application files? Your scan history and reports under ${USER_DATA_DIR} will be preserved." IDOK ok_repair
        Abort
        ok_repair:
      ${EndIf}
    ${EndIf}
  ${EndIf}
  Pop $1
  Pop $0
FunctionEnd

; Safe check whether a path is a reparse point / junction (returns 1 if junction/symlink).
Function un.IsReparsePoint
  Exch $R0
  Push $R1
  System::Call 'kernel32::GetFileAttributesW(w R0) i .R1'
  ${If} $R1 == -1
    StrCpy $R0 0
  ${Else}
    IntOp $R1 $R1 & 0x0400 ; FILE_ATTRIBUTE_REPARSE_POINT
    ${If} $R1 != 0
      StrCpy $R0 1
    ${Else}
      StrCpy $R0 0
    ${EndIf}
  ${EndIf}
  Pop $R1
  Exch $R0
FunctionEnd

; Delete ONLY owned files listed in .convformer_installed_files.txt (never RMDir /r).
Function un.RemoveOwnedFilesFromManifest
  Push $0
  Push $1
  Push $2
  ${IfNot} ${FileExists} "$INSTDIR\${OWNERSHIP_MARKER}"
    MessageBox MB_OK|MB_ICONSTOP "Ownership marker not found in $INSTDIR. Refusing to delete files automatically."
    Pop $2
    Pop $1
    Pop $0
    Abort
  ${EndIf}

  ClearErrors
  FileOpen $0 "$INSTDIR\${INSTALL_MANIFEST}" r
  ${If} ${Errors}
    Pop $2
    Pop $1
    Pop $0
    Return
  ${EndIf}

  loop_manifest:
    FileRead $0 $1
    ${If} ${Errors}
      Goto done_manifest
    ${EndIf}
    ; Trim CR/LF
    ${TrimNewLines} $1 $1
    ${If} $1 == ""
      Goto loop_manifest
    ${EndIf}
    ; Safety guard: reject traversal or absolute paths
    ${WordFind} "$1" ".." "E+1{" $2
    IfErrors +2
      Goto loop_manifest
    StrCpy $2 $1 1
    ${If} $2 == "\"
    ${OrIf} $2 == "/"
      Goto loop_manifest
    ${EndIf}
    StrCpy $2 $1 1 1
    ${If} $2 == ":"
      Goto loop_manifest
    ${EndIf}
    Delete "$INSTDIR\$1"
    Goto loop_manifest

  done_manifest:
  FileClose $0
  Delete "$INSTDIR\${INSTALL_MANIFEST}"
  Delete "$INSTDIR\${OWNERSHIP_MARKER}"
  Delete "$INSTDIR\${UNINSTALL_EXE_NAME}"
  Pop $2
  Pop $1
  Pop $0
FunctionEnd

!endif
