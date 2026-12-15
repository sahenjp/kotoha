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

[Icons]
Name: "{group}\Kotoha Settings"; Filename: "{app}\kotoha-settings.exe"

[Code]
var
  CustomExitCode: Integer;
  ConfigExistedBeforeInstall: Boolean;

function InitializeSetup: Boolean;
begin
  ConfigExistedBeforeInstall := FileExists(ExpandConstant('{userappdata}\kotoha\config.json'));
  Result := True;
end;

function JsonPath(const Path: String): String;
var
  Escaped: String;
begin
  Escaped := Path;
  StringChangeEx(Escaped, '\', '\\', True);
  Result := Escaped;
end;

procedure WriteInstallConfig;
var
  ConfigPath: String;
  DictPath: String;
  ModelPath: String;
  Json: String;
  FindRec: TFindRec;
begin
  ConfigPath := ExpandConstant('{userappdata}\kotoha\config.json');
  if ConfigExistedBeforeInstall or not FileExists(ConfigPath) or
    SameText(ExpandConstant('{app}'), ExpandConstant('{localappdata}\kotoha')) then
    Exit;

  DictPath := JsonPath(ExpandConstant('{app}\mozc.kdict'));
  ModelPath := '';
  if FindFirst(ExpandConstant('{app}\*.gguf'), FindRec) then
  begin
    ModelPath := JsonPath(ExpandConstant('{app}\') + FindRec.Name);
    FindClose(FindRec);
  end;

  Json := '{' + #13#10 +
    '  "dict_path": "' + DictPath + '",' + #13#10;
  if ModelPath <> '' then
    Json := Json + '  "model_path": "' + ModelPath + '",' + #13#10
  else
    Json := Json + '  "model_path": null,' + #13#10;
  Json := Json +
    '  "prompt_format": "auto",' + #13#10 +
    '  "ngl": 99,' + #13#10 +
    '  "threads": 4,' + #13#10 +
    '  "enable_neural": false,' + #13#10 +
    '  "enable_clipboard_rag": false,' + #13#10 +
    '  "history_db_path": null,' + #13#10 +
    '  "composition_style": "live"' + #13#10 +
    '}' + #13#10;
  if not SaveStringToFile(ConfigPath, Utf8Encode(Json), False) then
    Log('Could not write the install-specific Kotoha configuration to ' + ConfigPath);
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  ResultCode: Integer;
  DllPath: String;
  Params: String;
begin
  if CurStep = ssPostInstall then
  begin
    WriteInstallConfig;
    DllPath := ExpandConstant('{app}\kotoha_tsf.dll');
    Params := '/s "' + DllPath + '"';
    if Exec(ExpandConstant('{sys}\regsvr32.exe'), Params, '', SW_HIDE,
      ewWaitUntilTerminated, ResultCode) then
    begin
      if ResultCode <> 0 then
      begin
        CustomExitCode := ResultCode;
        Log('Kotoha TSF registration failed with regsvr32 exit code ' + IntToStr(ResultCode));
        MsgBox('Kotoha TSF registration failed with regsvr32 exit code ' + IntToStr(ResultCode) + '.' + #13#10 +
          'Run regsvr32.exe without /s against ' + DllPath + ' for the system error details.', mbError, MB_OK);
      end;
    end
    else
    begin
      CustomExitCode := 1;
      Log('Kotoha TSF registration could not start: ' + SysErrorMessage(ResultCode));
      MsgBox('Kotoha TSF registration could not start: ' + SysErrorMessage(ResultCode), mbError, MB_OK);
    end;
  end;
end;

function GetCustomSetupExitCode: Integer;
begin
  Result := CustomExitCode;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  ResultCode: Integer;
  DllPath: String;
  Params: String;
begin
  if CurUninstallStep = usUninstall then
  begin
    DllPath := ExpandConstant('{app}\kotoha_tsf.dll');
    if FileExists(DllPath) then
    begin
      Params := '/u /s "' + DllPath + '"';
      if Exec(ExpandConstant('{sys}\regsvr32.exe'), Params, '', SW_HIDE,
        ewWaitUntilTerminated, ResultCode) then
      begin
        if ResultCode <> 0 then
        begin
          Log('Kotoha TSF unregistration failed with regsvr32 exit code ' + IntToStr(ResultCode));
          MsgBox('Kotoha TSF unregistration failed with regsvr32 exit code ' + IntToStr(ResultCode) + '.' + #13#10 +
            'Run regsvr32.exe /u without /s against ' + DllPath + ' for the system error details.', mbError, MB_OK);
        end;
      end
      else
      begin
        Log('Kotoha TSF unregistration could not start: ' + SysErrorMessage(ResultCode));
        MsgBox('Kotoha TSF unregistration could not start: ' + SysErrorMessage(ResultCode), mbError, MB_OK);
      end;
    end;
  end;
end;
