[Setup]
AppName=Kotoha
AppVersion=0.1.0
DefaultDirName={localappdata}\kotoha
DefaultGroupName=Kotoha
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=admin
OutputDir=..\..\dist
OutputBaseFilename=Kotoha-Setup-x64
Compression=lzma2
SolidCompression=yes

[Files]
Source: "..\..\dist\kotoha-windows-x64\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs
Source: "..\..\dist\kotoha-windows-x64\config.json.example"; DestDir: "{userappdata}\kotoha"; DestName: "config.json"; Flags: onlyifdoesntexist uninsneveruninstall
#ifexist "..\..\data\mozc.kdict"
Source: "..\..\data\mozc.kdict"; DestDir: "{app}"; Flags: ignoreversion
#endif

[Icons]
Name: "{group}\Kotoha Settings"; Filename: "{app}\kotoha-settings.exe"

[Run]
Filename: "{sys}\regsvr32.exe"; Parameters: "/s ""{app}\kotoha_tsf.dll"""; Flags: runhidden waituntilterminated

[UninstallRun]
Filename: "{sys}\regsvr32.exe"; Parameters: "/u /s ""{app}\kotoha_tsf.dll"""; Flags: runhidden waituntilterminated; RunOnceId: "UnregisterKotohaTSF"
