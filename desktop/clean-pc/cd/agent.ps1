# Plays the user inside the VM. Runs at every sign-in without administrator rights.
$ProgressPreference = 'SilentlyContinue'; $env:WSL_UTF8 = '1'
$h = 'http://10.0.2.2:8080'; $exe = "$env:USERPROFILE\Downloads\ruskin-setup.exe"; $dir = "$env:LOCALAPPDATA\Ruskin"
function Tell($path, $text) { try { Invoke-WebRequest "$h/$path" -Method Post -Body ([Text.Encoding]::UTF8.GetBytes("$text")) -UseBasicParsing -TimeoutSec 60 | Out-Null } catch {} }
function Say($text) { Tell 'say' (($text | Out-String).TrimEnd()) }
function Check($name, $ok) { Tell 'check' "$(if ($ok) {'PASS'} else {'FAIL'}) $name" }
while ($true) { try { Invoke-WebRequest "$h/ping" -UseBasicParsing -TimeoutSec 5 | Out-Null; break } catch { Start-Sleep 2 } }

# Run setup; answer a permission prompt with $key; give back exit code and number of prompts.
function Setup($arguments, $key, $minutes) {
  $p = Start-Process $exe -ArgumentList $arguments -PassThru -NoNewWindow -RedirectStandardOutput C:\t\out.txt -RedirectStandardError C:\t\err.txt
  $null = $p.Handle; $prompts = 0; $end = (Get-Date).AddMinutes($minutes)
  while (-not $p.HasExited -and (Get-Date) -lt $end) {
    if (Get-Process consent -ErrorAction Ignore) {
      $prompts++; Start-Sleep 4; Tell 'shot' "permission-$key"; Tell 'press' $key
      foreach ($i in 1..30) { if (-not (Get-Process consent -ErrorAction Ignore)) { break }; Start-Sleep 1 }
    }
    Start-Sleep -Milliseconds 300
  }
  $code = if ($p.HasExited) { $p.ExitCode } else { 'still running' }
  Say "setup $arguments -> exit $code, prompts $prompts"; Say (Get-Content C:\t\out.txt, C:\t\err.txt)
  @{ code = $code; prompts = $prompts }
}

$phase = if (Test-Path C:\t\phase) { [int](Get-Content C:\t\phase) } else { 0 }
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole('Administrators')
$cs = Get-CimInstance Win32_ComputerSystem
Say "signed in, phase $phase, admin $admin, hypervisor $($cs.HypervisorPresent), $((Get-CimInstance Win32_OperatingSystem).Caption) $([Environment]::OSVersion.Version)"

if ($phase -eq 0) {
  Check 'running as a normal user' (-not $admin)
  $feature = (Get-CimInstance Win32_OptionalFeature -Filter "Name='VirtualMachinePlatform'").InstallState
  Say "VirtualMachinePlatform state $feature (1 on, 2 off)"
  Check 'WSL was never enabled here' ($feature -eq 2)
  Say (wsl.exe --version 2>&1 | Select-Object -First 4)
  New-Item -ItemType Directory -Force (Split-Path $exe) | Out-Null
  Invoke-WebRequest "$h/ruskin-setup.exe" -OutFile $exe -UseBasicParsing

  $r = Setup 'install --no-gpu' 'esc' 5
  Check 'declining: one prompt' ($r.prompts -eq 1)
  Check 'declining: clear error' ($r.code -eq 1 -and (Get-Content C:\t\out.txt -Raw) -match '"error":"permission"')

  $r = Setup 'install --no-gpu' 'alt-y' 25
  Say (Get-Content "$dir\enable-wsl.log" -ErrorAction Ignore)
  Check 'accepting: one prompt' ($r.prompts -eq 1)
  Check 'accepting: asks for a restart' ($r.code -eq 3010)
  $once = (Get-ItemProperty HKCU:\Software\Microsoft\Windows\CurrentVersion\RunOnce -ErrorAction Ignore).RuskinSetup
  Say "RunOnce: $once"
  Check 'resume is registered' ([bool]$once)
  Remove-Item $exe   # the user may delete the download before restarting
  Set-Content C:\t\phase 1; Tell 'shot' 'before-restart'
  shutdown /r /t 3
  exit
}

if ($phase -eq 1) {
  Set-Content C:\t\phase 2
  $seen = $false
  foreach ($i in 1..90) { if (Get-Process ruskin-setup -ErrorAction Ignore) { $seen = $true; break }; Start-Sleep 1 }
  $log = { Get-Content "$dir\events.log" -Raw -ErrorAction Ignore }
  Tell 'shot' 'after-restart'
  $end = (Get-Date).AddMinutes(30)
  while ((Get-Process ruskin-setup -ErrorAction Ignore) -and (Get-Date) -lt $end) { Start-Sleep 5; Tell 'say' '' }
  Say (& $log); Say (Get-Content "$dir\setup.log" -Tail 15 -ErrorAction Ignore)
  $resumed = $seen -or ((& $log) -split '"restart":true')[-1] -match '"step"'
  Check 'setup continued by itself after the restart' $resumed
  Check 'the Windows feature is on' ((Get-CimInstance Win32_OptionalFeature -Filter "Name='VirtualMachinePlatform'").InstallState -eq 1)
  Say (wsl.exe --version 2>&1); Say (wsl.exe --status 2>&1); Say (wsl.exe --list --verbose 2>&1)
  $done = ((& $log) -split '"restart":true')[-1] -match '"done":true'
  # WSL2 is a VM inside this VM inside GitHub's VM. If the host cannot nest that deep it says nothing about setup.
  Check 'LINUX everything installed' $done
  Check 'installed, or says virtualization is missing' ($done -or ((& $log) -split '"restart":true')[-1] -match '"error":"virtualization"')
  $exe = "$dir\ruskin-setup.exe"
  if ($done) {
    $r = Setup 'smoke' 'esc' 5; Check 'LINUX engine runs' ($r.code -eq 0)
    $r = Setup 'install --no-gpu' 'esc' 10; Check 'LINUX installing again asks nothing' ($r.code -eq 0 -and $r.prompts -eq 0)
  }
  # What a browser download of an unsigned exe looks like
  $web = "$env:USERPROFILE\Downloads\from-the-web.exe"
  Copy-Item $exe $web
  Set-Content $web -Stream Zone.Identifier -Value "[ZoneTransfer]`r`nZoneId=3`r`nHostUrl=https://github.com/"
  Start-Process explorer.exe $web; Start-Sleep 20; Tell 'shot' 'download-warning'
  Get-Process from-the-web -ErrorAction Ignore | Stop-Process
  Tell 'end' ''
}
