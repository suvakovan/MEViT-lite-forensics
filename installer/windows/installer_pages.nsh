; NSIS Modern UI 2 page definitions for ConvFormer-Nano v1.0.0 installer & uninstaller.

!ifndef INSTALLER_PAGES_NSH
!define INSTALLER_PAGES_NSH

!include "MUI2.nsh"
!include "nsDialogs.nsh"

; Accessible dark-branded MUI2 graphics (uses standard readable Windows controls)
!define MUI_ABORTWARNING
!define MUI_ICON "assets\installer.ico"
!define MUI_UNICON "assets\uninstaller.ico"
!define MUI_HEADERIMAGE
!define MUI_HEADERIMAGE_RIGHT
!define MUI_HEADERIMAGE_BITMAP "assets\header.bmp"
!define MUI_HEADERIMAGE_UNBITMAP "assets\header.bmp"
!define MUI_WELCOMEFINISHPAGE_BITMAP "assets\welcome.bmp"
!define MUI_UNWELCOMEFINISHPAGE_BITMAP "assets\welcome.bmp"
!define MUI_HEADERIMAGE_BITMAP_STRETCH AspectFitHeight
!define MUI_WELCOMEFINISHPAGE_BITMAP_STRETCH AspectFitHeight

; ---------------------------------------------------------------------------
; PAGE 1 — WELCOME
; ---------------------------------------------------------------------------
!define MUI_WELCOMEPAGE_TITLE "Welcome to ${PRODUCT_NAME} Setup"
!define MUI_WELCOMEPAGE_TEXT "${PRODUCT_NAME} is an offline AI-powered facial forensics application designed to assist with deepfake and AI-generated face detection.$\r$\n$\r$\nPowered by ${ARCH_BRAND}.$\r$\n$\r$\nVersion ${PRODUCT_VERSION}  |  Offline CPU Processing  |  Windows x64$\r$\n$\r$\nClick Next to continue."
!insertmacro MUI_PAGE_WELCOME

; ---------------------------------------------------------------------------
; PAGE 2 — ACADEMIC AND PRIVACY NOTICE (informational acknowledgement, no EULA)
; ---------------------------------------------------------------------------
!define MUI_PAGE_HEADER_TEXT "Academic and Privacy Notice"
!define MUI_PAGE_HEADER_SUBTEXT "Please review the academic demonstration status and offline privacy notice."
!define MUI_LICENSEPAGE_TEXT_TOP "This is an informational notice (not a commercial software license agreement)."
!define MUI_LICENSEPAGE_TEXT_BOTTOM "By continuing, you acknowledge the limitations above and agree to analyze only authorized media."
!define MUI_LICENSEPAGE_BUTTON "I Understand"
!insertmacro MUI_PAGE_LICENSE "NOTICE.txt"

; ---------------------------------------------------------------------------
; PAGE 3 — INSTALLATION OPTIONS
; ---------------------------------------------------------------------------
!define MUI_COMPONENTSPAGE_SMALLDESC
!insertmacro MUI_PAGE_COMPONENTS

; ---------------------------------------------------------------------------
; PAGE 4 — INSTALLATION DIRECTORY (per-user, validated)
; ---------------------------------------------------------------------------
!define MUI_PAGE_CUSTOMFUNCTION_LEAVE ValidateInstallDirOnLeave
!define MUI_DIRECTORYPAGE_TEXT_TOP "Setup will install ${PRODUCT_NAME} ${PRODUCT_VERSION} for your Windows account (no administrator rights required). Your scan history and reports remain safely separate in ${USER_DATA_DIR}."
!insertmacro MUI_PAGE_DIRECTORY

; ---------------------------------------------------------------------------
; PAGE 5 — INSTALLATION PROGRESS
; ---------------------------------------------------------------------------
!insertmacro MUI_PAGE_INSTFILES

; ---------------------------------------------------------------------------
; PAGE 6 — FINISH (launch checkbox skipped automatically during silent install)
; ---------------------------------------------------------------------------
!define MUI_FINISHPAGE_TITLE "${PRODUCT_NAME} Setup Complete"
!define MUI_FINISHPAGE_TEXT "${PRODUCT_NAME} has been successfully installed.$\r$\n$\r$\nClick Finish to close Setup."
!define MUI_FINISHPAGE_RUN "$INSTDIR\${MAIN_EXE_NAME}"
!define MUI_FINISHPAGE_RUN_TEXT "Launch ${PRODUCT_NAME}"
!define MUI_FINISHPAGE_NOAUTOCLOSE
!insertmacro MUI_PAGE_FINISH

; ---------------------------------------------------------------------------
; UNINSTALLER PAGES — explicit opt-in data removal (unchecked by default)
; ---------------------------------------------------------------------------
Var UnRemoveDataCheckbox
Var UnRemoveUserData

Function un.DataOptionsCreate
  nsDialogs::Create 1018
  Pop $0
  ${If} $0 == error
    Abort
  ${EndIf}

  !insertmacro MUI_HEADER_TEXT "User Data Options" "Choose whether to keep or remove your local scan history and reports."

  ${NSD_CreateLabel} 0 0 100% 42u "By default, uninstalling removes only ${PRODUCT_NAME} application files and PRESERVES your local scan history, preferences, heatmaps, ELA images, and exported PDF reports under:$\r$\n${USER_DATA_DIR}"
  Pop $0

  ${NSD_CreateCheckbox} 0 54u 100% 14u "Also remove local scan history and application data"
  Pop $UnRemoveDataCheckbox
  ${NSD_SetState} $UnRemoveDataCheckbox ${BST_UNCHECKED}

  ${NSD_CreateLabel} 0 76u 100% 24u "Note: Silent uninstall always preserves user data."
  Pop $0

  nsDialogs::Show
FunctionEnd

Function un.DataOptionsLeave
  ${NSD_GetState} $UnRemoveDataCheckbox $0
  ${If} $0 == ${BST_CHECKED}
    MessageBox MB_YESNO|MB_ICONEXCLAMATION "Are you sure you want to permanently delete all local scan history, preferences, and exported reports in:$\r$\n${USER_DATA_DIR}?" IDYES confirm_del
    StrCpy $UnRemoveUserData "0"
    Return
    confirm_del:
    StrCpy $UnRemoveUserData "1"
  ${Else}
    StrCpy $UnRemoveUserData "0"
  ${EndIf}
FunctionEnd

!insertmacro MUI_UNPAGE_WELCOME
!insertmacro MUI_UNPAGE_CONFIRM
UninstPage custom un.DataOptionsCreate un.DataOptionsLeave
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_UNPAGE_FINISH

!insertmacro MUI_LANGUAGE "English"

!endif
