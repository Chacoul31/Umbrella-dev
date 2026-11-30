
@echo off
setlocal EnableExtensions
title Umbrella ☺️
cd /d "%~dp0"

echo.
echo          ==========================
echo                 Umbrella ☺️
echo          ==========================
echo.

:: ==========================================
:: 1. VERIFICATION DE NODE.JS
:: ==========================================

where node >nul 2>&1

if not errorlevel 1 (
    echo [OK] Node.js deja installe.
    goto CHECK_PROJECT
)

:: ==========================================
:: 2. INSTALLATION DE NODE.JS
:: ==========================================

echo [INFO] Node.js absent.
echo [INFO] Ouverture de l'installateur...

if not exist "%~dp0node\node-v26.13.1-x64.msi" (
    echo [ERREUR] Installateur Node.js introuvable !
    pause
    exit /b 1
)

echo [INFO] Installation de Node.js avec les privileges administrateur...

powershell -NoProfile -Command "Start-Process msiexec.exe -ArgumentList '/i ""%~dp0node\node-v26.13.1-x64.msi"" /passive /norestart' -Verb RunAs -Wait"

if errorlevel 1 (
    echo [ERREUR] Installation echouee ou annulee.
    pause
    exit /b 1
)

:: Actualisation du PATH
set "PATH=%PATH%;C:\Program Files\nodejs"

:: Verification apres installation
where node >nul 2>&1

if errorlevel 1 (
    echo [ERREUR] Node.js introuvable apres installation.
    echo [INFO] Redemarrez le terminal et reessayez.
    pause
    exit /b 1
)

echo [OK] Node.js installe avec succes.

:: ==========================================
:: 3. VERIFICATION DU PROJET
:: ==========================================

:CHECK_PROJECT

echo.
echo [INFO] Verification du projet...

if not exist "%~dp0package.json" (
    echo [ERREUR] package.json introuvable !
    pause
    exit /b 1
)

where npm >nul 2>&1

if errorlevel 1 (
    echo [ERREUR] npm introuvable !
    pause
    exit /b 1
)

echo [OK] Configuration valide.

:: ==========================================
:: 4. INSTALLATION DES DEPENDANCES
:: ==========================================

if not exist "%~dp0node_modules" (
    echo.
    echo [INFO] Installation des dependances...

    call npm install

    if errorlevel 1 (
        echo [ERREUR] Echec de npm install.
        pause
        exit /b 1
    )
) else (
    echo [OK] Dependances deja installees.
)

:: ==========================================
:: 5. DEMARRAGE D'Umbrella ☺️
:: ==========================================

echo.
echo          ==========================
echo             DEMARRAGE Umbrella ☺️
echo          ==========================
echo.

:: Attendre que Vite soit disponible puis ouvrir le navigateur
start "" /b powershell -NoProfile -Command "$url='http://localhost:5173'; for($i=0; $i -lt 60; $i++){try{$r=Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 2; if($r.StatusCode -eq 200){Start-Process $url; exit 0}}catch{}; Start-Sleep -Seconds 1}; Write-Host 'Serveur non disponible.'"

:: Lancement du serveur
call npm run dev

echo.
echo          ==========================
echo               Umbrella ☺️ ARRETEE
echo          ==========================

pause