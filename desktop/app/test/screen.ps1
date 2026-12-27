# What the window test saw when it failed
Get-CimInstance Win32_Process -Filter "Name='Ruskin.exe' or Name='msedgewebview2.exe'" | ForEach-Object { "$($_.ProcessId) $($_.CommandLine)" }
Get-NetTCPConnection -State Listen -LocalPort 9333 -ErrorAction Ignore | Format-Table
Get-WinEvent -FilterHashtable @{ LogName = 'Application'; StartTime = (Get-Date).AddMinutes(-15) } -ErrorAction Ignore | Where-Object Message -match 'Ruskin|webview' | Select-Object -First 5 | Format-List TimeCreated, Message
Get-ItemProperty 'HKLM:\SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}' -ErrorAction Ignore | Select-Object pv
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
$b = [Windows.Forms.SystemInformation]::VirtualScreen; $m = New-Object Drawing.Bitmap $b.Width, $b.Height
[Drawing.Graphics]::FromImage($m).CopyFromScreen($b.Location, [Drawing.Point]::Empty, $b.Size)
$f = "$env:TEMP\s.jpg"; $m.Save($f, [Drawing.Imaging.ImageFormat]::Jpeg)
'PICTURE desktop'; [Convert]::ToBase64String([IO.File]::ReadAllBytes($f)) -split '(.{4000})' | Where-Object { $_ } | ForEach-Object { "B64 $_" }
