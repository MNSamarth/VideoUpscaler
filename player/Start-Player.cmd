@echo off
setlocal
cd /d "%~dp0"
where npm >nul 2>&1
if errorlevel 1 (
  echo Install Node.js 22.12 or newer, then open this launcher again.
  pause
  exit /b 1
)
if not exist node_modules\vite\package.json (
  call npm ci
  if errorlevel 1 goto error
)
call npm run build
if errorlevel 1 goto error
call npm run start
if errorlevel 1 goto error
exit /b 0

:error
echo Video Upscaler could not start. Check the error above.
pause
exit /b 1
