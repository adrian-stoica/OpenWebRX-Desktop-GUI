; NSIS Modern UI2 Installer Script for OpenWebRX+ Desktop GUI (YO3IWA)
; Build from source/ directory:
;   makensis installer\OpenWebRX-GUI.nsi
; Optional overrides:
;   makensis /DAPP_DIR=..\..\compiled\app /DOUT_FILE=..\..\compiled\OpenWebRX-GUI-Setup.exe installer\OpenWebRX-GUI.nsi

!include "MUI2.nsh"

!ifndef APP_VERSION
  !define APP_VERSION "1.5.0"
!endif

!ifndef APP_DIR
  !define APP_DIR "..\dist\OpenWebRX-GUI"
!endif

!ifndef OUT_FILE
  !define OUT_FILE "..\dist\OpenWebRX-GUI-Setup.exe"
!endif

!define APP_NAME "OpenWebRX+ Desktop GUI"
!define APP_EXE "OpenWebRX-GUI.exe"
!define APP_PUBLISHER "YO3IWA"
!define UNINST_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\OpenWebRX-GUI"

Name "${APP_NAME} ${APP_VERSION}"
OutFile "${OUT_FILE}"
Unicode True
InstallDir "$LOCALAPPDATA\Programs\OpenWebRX-GUI"
InstallDirRegKey HKCU "${UNINST_KEY}" "InstallLocation"
RequestExecutionLevel user
SetCompressor /SOLID lzma

; Icons & UI appearance
!define MUI_ICON "..\assets\yo3iwa.ico"
!define MUI_UNICON "..\assets\yo3iwa.ico"
!define MUI_ABORTWARNING
!define MUI_FINISHPAGE_RUN "$INSTDIR\${APP_EXE}"
!define MUI_FINISHPAGE_RUN_TEXT "Launch ${APP_NAME}"

; Installer pages
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "..\LICENSE"
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

; Uninstaller pages
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "English"

Section "OpenWebRX+ Desktop GUI (required)" SecMain
  SectionIn RO
  SetOutPath "$INSTDIR"

  ; Install main executable and _internal runtime directory
  File "${APP_DIR}\${APP_EXE}"
  SetOutPath "$INSTDIR\_internal"
  File /r "${APP_DIR}\_internal\*.*"

  ; Create uninstaller & Add/Remove Programs entry (per-user HKCU)
  SetOutPath "$INSTDIR"
  WriteUninstaller "$INSTDIR\Uninstall.exe"

  WriteRegStr HKCU "${UNINST_KEY}" "DisplayName" "${APP_NAME}"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayVersion" "${APP_VERSION}"
  WriteRegStr HKCU "${UNINST_KEY}" "Publisher" "${APP_PUBLISHER}"
  WriteRegStr HKCU "${UNINST_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayIcon" "$INSTDIR\${APP_EXE},0"
  WriteRegStr HKCU "${UNINST_KEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegDWORD HKCU "${UNINST_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINST_KEY}" "NoRepair" 1

  ; Start Menu shortcuts
  CreateDirectory "$SMPROGRAMS\${APP_NAME}"
  CreateShortcut "$SMPROGRAMS\${APP_NAME}\${APP_NAME}.lnk" "$INSTDIR\${APP_EXE}" "" "$INSTDIR\${APP_EXE}" 0
  CreateShortcut "$SMPROGRAMS\${APP_NAME}\Uninstall ${APP_NAME}.lnk" "$INSTDIR\Uninstall.exe"
SectionEnd

Section "Desktop Shortcut" SecDesktop
  CreateShortcut "$DESKTOP\${APP_NAME}.lnk" "$INSTDIR\${APP_EXE}" "" "$INSTDIR\${APP_EXE}" 0
SectionEnd

!insertmacro MUI_FUNCTION_DESCRIPTION_BEGIN
  !insertmacro MUI_DESCRIPTION_TEXT ${SecMain} "Core OpenWebRX+ Desktop GUI application with local PC Audio DSP and digital mode decoders."
  !insertmacro MUI_DESCRIPTION_TEXT ${SecDesktop} "Create a shortcut on your Desktop."
!insertmacro MUI_FUNCTION_DESCRIPTION_END

Section "Uninstall"
  ; Remove shortcuts
  Delete "$DESKTOP\${APP_NAME}.lnk"
  Delete "$SMPROGRAMS\${APP_NAME}\${APP_NAME}.lnk"
  Delete "$SMPROGRAMS\${APP_NAME}\Uninstall ${APP_NAME}.lnk"
  RMDir "$SMPROGRAMS\${APP_NAME}"

  ; Remove installed binaries (keep user's recordings/ folder if non-empty)
  Delete "$INSTDIR\${APP_EXE}"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir /r "$INSTDIR\_internal"
  RMDir "$INSTDIR"

  ; Remove Add/Remove Programs registration
  DeleteRegKey HKCU "${UNINST_KEY}"
SectionEnd
