; ConvFormer-Nano v1.0.0 — Offline Windows x64 Installer (NSIS 3.13 + MUI2)
; Per-user installation, zero admin rights, zero internet downloads, safe manifest uninstall.

Unicode True
SetCompressor /SOLID lzma

!include "installer_config.nsh"
SetCompressorDictSize ${LZMA_DICT_MB}

Name "${PRODUCT_NAME} ${PRODUCT_VERSION}"
OutFile "${OUTPUT_DIR}\${INSTALLER_OUT_NAME}"
InstallDir "${DEFAULT_INSTALL_DIR}"
InstallDirRegKey HKCU "${REG_UNINSTALL_KEY}" "InstallLocation"
RequestExecutionLevel user
ShowInstDetails show
ShowUnInstDetails show
BrandingText "${PRODUCT_NAME} v${PRODUCT_VERSION}  |  Powered by ${ARCH_BRAND}"

; Honest Windows version metadata (no fabricated company, publisher, or signature)
VIProductVersion "${PRODUCT_FILE_VERSION}"
VIAddVersionKey "ProductName" "${PRODUCT_NAME}"
VIAddVersionKey "FileDescription" "${PRODUCT_NAME} Setup - ${PRODUCT_DESCRIPTION}"
VIAddVersionKey "FileVersion" "${PRODUCT_FILE_VERSION}"
VIAddVersionKey "ProductVersion" "${PRODUCT_VERSION}"
VIAddVersionKey "OriginalFilename" "${INSTALLER_OUT_NAME}"
VIAddVersionKey "InternalName" "${PRODUCT_NAME}-Setup"
VIAddVersionKey "CompanyName" ""
VIAddVersionKey "LegalCopyright" ""
VIAddVersionKey "Comments" "Powered by ${ARCH_BRAND}. ${PRODUCT_TAGLINE}"

!include "installer_checks.nsh"
!include "installer_pages.nsh"

Var InstalledSizeKB

Function .onInit
  SetRegView 64
  Call CheckAppNotRunning
  Call CheckExistingInstallation
FunctionEnd

Function un.onInit
  SetRegView 64
  StrCpy $UnRemoveUserData "0"
  Call un.CheckAppNotRunning
FunctionEnd

; ---------------------------------------------------------------------------
; INSTALLATION SECTIONS
; ---------------------------------------------------------------------------
Section "!ConvFormer-Nano Application (Required)" SecCore
  SectionIn RO

  ; Defense-in-depth: validate directory even in silent mode (/S /D=...)
  Push $INSTDIR
  Call IsSafeInstallDir
  Pop $0
  ${If} $0 != "OK"
    ${If} ${Silent}
      SetErrorLevel 3
      Abort
    ${Else}
      MessageBox MB_OK|MB_ICONSTOP "$0"
      Abort
    ${EndIf}
  ${EndIf}

  DetailPrint "Installing application runtime..."
  SetOutPath "$INSTDIR"

  ; Exact explicit file list generated from verified Phase 11B payload
  !include "${BUILD_INC_DIR}\nsis_payload_install.nsh"

  DetailPrint "Installing model resources..."
  DetailPrint "Writing ownership marker and installed file manifest..."
  FileOpen $0 "$INSTDIR\${OWNERSHIP_MARKER}" w
  FileWrite $0 "${PRODUCT_NAME}=${PRODUCT_VERSION}$\r$\n"
  FileClose $0

  SetOutPath "$INSTDIR"
  File "/oname=${INSTALL_MANIFEST}" "${BUILD_INC_DIR}\nsis_installed_manifest.txt"

  DetailPrint "Verifying installation..."
  ${IfNot} ${FileExists} "$INSTDIR\${MAIN_EXE_NAME}"
    MessageBox MB_OK|MB_ICONSTOP "Installation verification failed: ${MAIN_EXE_NAME} is missing."
    SetErrorLevel 2
    Abort
  ${EndIf}
  ${IfNot} ${FileExists} "$INSTDIR\_internal\checkpoints\onnx\mevit_int8.onnx"
    MessageBox MB_OK|MB_ICONSTOP "Installation verification failed: model resource mevit_int8.onnx is missing."
    SetErrorLevel 2
    Abort
  ${EndIf}

  DetailPrint "Configuring desktop application..."
  WriteUninstaller "$INSTDIR\${UNINSTALL_EXE_NAME}"

  ; Estimate installed size in KB
  ${GetSize} "$INSTDIR" "/S=0K" $InstalledSizeKB $1 $2

  ; Register HKCU x64 Installed Apps entry (per-user, no HKLM modifications)
  WriteRegStr HKCU "${REG_APP_KEY}" "Version" "${PRODUCT_VERSION}"
  WriteRegStr HKCU "${REG_APP_KEY}" "InstallLocation" "$INSTDIR"

  WriteRegStr HKCU "${REG_UNINSTALL_KEY}" "DisplayName" "${PRODUCT_NAME}"
  WriteRegStr HKCU "${REG_UNINSTALL_KEY}" "DisplayVersion" "${PRODUCT_VERSION}"
  WriteRegStr HKCU "${REG_UNINSTALL_KEY}" "DisplayIcon" "$INSTDIR\${MAIN_EXE_NAME},0"
  WriteRegStr HKCU "${REG_UNINSTALL_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${REG_UNINSTALL_KEY}" "UninstallString" '"$INSTDIR\${UNINSTALL_EXE_NAME}"'
  WriteRegStr HKCU "${REG_UNINSTALL_KEY}" "QuietUninstallString" '"$INSTDIR\${UNINSTALL_EXE_NAME}" /S'
  WriteRegDWORD HKCU "${REG_UNINSTALL_KEY}" "EstimatedSize" "$InstalledSizeKB"
  WriteRegDWORD HKCU "${REG_UNINSTALL_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${REG_UNINSTALL_KEY}" "NoRepair" 1
  WriteRegStr HKCU "${REG_UNINSTALL_KEY}" "Comments" "${PRODUCT_DESCRIPTION}"
SectionEnd

Section "Desktop shortcut" SecDesktop
  DetailPrint "Creating desktop shortcut..."
  SetOutPath "$INSTDIR"
  CreateShortcut "$DESKTOP\${PRODUCT_NAME}.lnk" "$INSTDIR\${MAIN_EXE_NAME}" "" "$INSTDIR\${MAIN_EXE_NAME}" 0 SW_SHOWNORMAL "" "${PRODUCT_NAME} v${PRODUCT_VERSION} - ${PRODUCT_DESCRIPTION}"
SectionEnd

Section "Start menu shortcut" SecStartMenu
  DetailPrint "Creating Start menu shortcut..."
  CreateDirectory "$SMPROGRAMS\${START_MENU_FOLDER}"
  SetOutPath "$INSTDIR"
  CreateShortcut "$SMPROGRAMS\${START_MENU_FOLDER}\${PRODUCT_NAME}.lnk" "$INSTDIR\${MAIN_EXE_NAME}" "" "$INSTDIR\${MAIN_EXE_NAME}" 0 SW_SHOWNORMAL "" "${PRODUCT_NAME} v${PRODUCT_VERSION} - ${PRODUCT_DESCRIPTION}"
  CreateShortcut "$SMPROGRAMS\${START_MENU_FOLDER}\Uninstall ${PRODUCT_NAME}.lnk" "$INSTDIR\${UNINSTALL_EXE_NAME}" "" "$INSTDIR\${UNINSTALL_EXE_NAME}" 0 SW_SHOWNORMAL "" "Uninstall ${PRODUCT_NAME}"
SectionEnd

!insertmacro MUI_FUNCTION_DESCRIPTION_BEGIN
  !insertmacro MUI_DESCRIPTION_TEXT ${SecCore} "Required ${PRODUCT_NAME} desktop application, embedded Python runtime, ONNX Runtime CPU inference engine, INT8 AI model, and dependencies."
  !insertmacro MUI_DESCRIPTION_TEXT ${SecDesktop} "Create a ${PRODUCT_NAME} shortcut on your Desktop."
  !insertmacro MUI_DESCRIPTION_TEXT ${SecStartMenu} "Create ${PRODUCT_NAME} shortcuts in your Start Menu."
!insertmacro MUI_FUNCTION_DESCRIPTION_END

; ---------------------------------------------------------------------------
; SAFE UNINSTALLER — removes ONLY owned files listed in manifest; preserves data
; ---------------------------------------------------------------------------
Section "Uninstall"
  DetailPrint "Removing shortcuts..."
  Delete "$DESKTOP\${PRODUCT_NAME}.lnk"
  Delete "$SMPROGRAMS\${START_MENU_FOLDER}\${PRODUCT_NAME}.lnk"
  Delete "$SMPROGRAMS\${START_MENU_FOLDER}\Uninstall ${PRODUCT_NAME}.lnk"
  RMDir "$SMPROGRAMS\${START_MENU_FOLDER}"

  DetailPrint "Removing owned ${PRODUCT_NAME} files..."
  Call un.RemoveOwnedFilesFromManifest

  ; Remove only EMPTY owned subdirectories (NO RMDir /r!)
  !include "${BUILD_INC_DIR}\nsis_payload_dirs.nsh"
  RMDir "$INSTDIR"

  DetailPrint "Removing Installed Apps registration..."
  DeleteRegKey HKCU "${REG_UNINSTALL_KEY}"
  DeleteRegKey HKCU "${REG_APP_KEY}"

  ; Optional explicit user-confirmed data cleanup (NEVER executed in silent mode)
  ${IfNot} ${Silent}
    ${If} $UnRemoveUserData == "1"
      Push "${USER_DATA_DIR}"
      Call un.IsReparsePoint
      Pop $0
      ${If} $0 == 0
        ${If} ${FileExists} "${USER_DATA_DIR}\data\local_outputs.db"
          Delete "${USER_DATA_DIR}\data\local_outputs.db"
        ${EndIf}
        RMDir /r "${USER_DATA_DIR}\outputs"
        RMDir /r "${USER_DATA_DIR}\logs"
        RMDir /r "${USER_DATA_DIR}\settings"
        RMDir "${USER_DATA_DIR}\data"
        RMDir "${USER_DATA_DIR}"
      ${Else}
        MessageBox MB_OK|MB_ICONEXCLAMATION "User data path is a symlink/junction; skipping automatic deletion for safety."
      ${EndIf}
    ${EndIf}
  ${EndIf}
SectionEnd
