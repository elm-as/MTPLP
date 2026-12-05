$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
Set-Location $ScriptDir
$PythonExe = "C:\Users\elmas\AppData\Local\Programs\Python\Python310\python.exe"
& $PythonExe -u main.py @args
