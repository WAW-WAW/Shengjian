@echo off
setlocal
set "APP=%~dp0"
set "CSC=%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if not exist "%APP%.launcher" mkdir "%APP%.launcher"
"%CSC%" /nologo /codepage:65001 /platform:x64 /target:exe /optimize+ /r:System.IO.Compression.dll /r:System.Windows.Forms.dll "/out:%APP%.launcher\Shengjian.exe" "%APP%tools\windows\Gpu.cs" "%APP%tools\windows\Shengjian.cs"
if errorlevel 1 (
  echo Could not build the launcher. Download Shengjian.exe from the GitHub release.
  pause
  exit /b 1
)
"%APP%.launcher\Shengjian.exe" --source "%APP%." --home "%APP%Shengjian-GPU" %*
exit /b %ERRORLEVEL%
