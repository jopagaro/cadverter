; What Tauri's installer doesn't do for us. (Its template calls the NSIS_HOOK_ macros.)
;
; Adds CADVERT to Explorer's "Open with" list for the files it reads. It doesn't take them over:
; engineers usually have a CAD program set to open them, and that stays as it is.

!macro CadvertFileType EXT
  WriteRegStr SHCTX "Software\Classes\.${EXT}\OpenWithProgids" "CADVERT.Part" ""
!macroend

!macro CadvertForgetFileType EXT
  DeleteRegValue SHCTX "Software\Classes\.${EXT}\OpenWithProgids" "CADVERT.Part"
!macroend

!macro CadvertEachFileType ACTION
  !insertmacro ${ACTION} "step"
  !insertmacro ${ACTION} "stp"
  !insertmacro ${ACTION} "iges"
  !insertmacro ${ACTION} "igs"
  !insertmacro ${ACTION} "brep"
  !insertmacro ${ACTION} "stl"
  !insertmacro ${ACTION} "obj"
  !insertmacro ${ACTION} "dxf"
!macroend

!macro CadvertRefreshExplorer
  ; SHChangeNotify(SHCNE_ASSOCCHANGED)
  System::Call 'shell32::SHChangeNotify(i 0x08000000, i 0, p 0, p 0)'
!macroend

; Close the app if it's open (asking first, unless the install is silent), and give its engine,
; which ends when the app does, a moment to let go of its files.
!macro CadvertClose
  !insertmacro CheckIfAppIsRunning "$INSTDIR\${MAINBINARYNAME}.exe" "${PRODUCTNAME}"
  Sleep 2000
!macroend

!macro NSIS_HOOK_PREINSTALL
  ; An older engine goes entirely, so none of its modules are left among the new ones.
  ${If} ${FileExists} "$INSTDIR\engine\python.exe"
    !insertmacro CadvertClose
    RMDir /r "$INSTDIR\engine"
  ${EndIf}
!macroend

!macro NSIS_HOOK_POSTINSTALL
  WriteRegStr SHCTX "Software\Classes\CADVERT.Part" "" "CAD part"
  WriteRegStr SHCTX "Software\Classes\CADVERT.Part" "FriendlyTypeName" "CAD part"
  WriteRegStr SHCTX "Software\Classes\CADVERT.Part\Application" "ApplicationName" "${PRODUCTNAME}"
  WriteRegStr SHCTX "Software\Classes\CADVERT.Part\DefaultIcon" "" "$INSTDIR\${MAINBINARYNAME}.exe,0"
  WriteRegStr SHCTX "Software\Classes\CADVERT.Part\shell\open\command" "" '"$INSTDIR\${MAINBINARYNAME}.exe" "%1"'
  !insertmacro CadvertEachFileType CadvertFileType
  !insertmacro CadvertRefreshExplorer
!macroend

!macro NSIS_HOOK_PREUNINSTALL
  !insertmacro CadvertClose
  !insertmacro CadvertEachFileType CadvertForgetFileType
  DeleteRegKey SHCTX "Software\Classes\CADVERT.Part"
  !insertmacro CadvertRefreshExplorer
!macroend
