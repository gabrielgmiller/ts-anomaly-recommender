@echo off
rem Gera AbrirTCC.exe e PararTCC.exe na pasta TCC.
set CSC=C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe
set DESTINO=%~dp0..\..\..
cd /d "%~dp0"
"%CSC%" /nologo /target:winexe /win32icon:gm.ico /out:"%DESTINO%\AbrirTCC.exe" AbrirTCC.cs
"%CSC%" /nologo /target:winexe /r:System.Management.dll /out:"%DESTINO%\PararTCC.exe" PararTCC.cs
