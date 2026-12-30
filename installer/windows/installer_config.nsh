; Central configuration constants for ConvFormer-Nano v1.0.0 NSIS Installer (Phase 11C)
; Intentionally omits fabricated Publisher/Company/Copyright ownership or signing claims.

!ifndef INSTALLER_CONFIG_NSH
!define INSTALLER_CONFIG_NSH

!define PRODUCT_NAME "ConvFormer-Nano"
!ifndef PRODUCT_VERSION
!define PRODUCT_VERSION "1.0.0"
!endif
!ifndef PRODUCT_FILE_VERSION
!define PRODUCT_FILE_VERSION "1.0.0.0"
!endif
!define ARCH_BRAND "QuantaConvViT"
!define PRODUCT_DESCRIPTION "Offline Deepfake and AI-Generated Face Detection"
!define PRODUCT_TAGLINE "Attention Alone Is Not Enough."
!define MAIN_EXE_NAME "ConvFormer-Nano.exe"
!define UNINSTALL_EXE_NAME "Uninstall.exe"

!ifndef INSTALLER_OUT_NAME
!define INSTALLER_OUT_NAME "ConvFormer-Nano-Setup-v1.0.0-x64.exe"
!endif
!define DEFAULT_INSTALL_DIR "$LOCALAPPDATA\Programs\ConvFormer-Nano"
!define USER_DATA_DIR "$LOCALAPPDATA\ConvFormer-Nano"
!define START_MENU_FOLDER "ConvFormer-Nano"

!define REG_UNINSTALL_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\ConvFormer-Nano"
!define REG_APP_KEY "Software\ConvFormer-Nano"

!define OWNERSHIP_MARKER ".convformer_install_owner"
!define INSTALL_MANIFEST ".convformer_installed_files.txt"
!define EXPECTED_INT8_SHA256 "49ec8c908866813741263b62126cb49e2aea19abc841be2c6c0b2ece9d08f240"

!ifndef LZMA_DICT_MB
!define LZMA_DICT_MB 64
!endif

!ifndef PAYLOAD_ROOT
!define PAYLOAD_ROOT "..\..\dist\ConvFormer-Nano"
!endif

!ifndef OUTPUT_DIR
!define OUTPUT_DIR "..\..\dist\installer"
!endif

!ifndef BUILD_INC_DIR
!define BUILD_INC_DIR "..\..\build"
!endif

!endif
