@echo off
call "%~dp002-demo.cmd" --vision rendered --camera-window %*
exit /b %errorlevel%
