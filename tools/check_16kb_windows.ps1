# Run in PowerShell AFTER building app-debug.apk (Windows 11).
# Validates BOTH APK ZIP alignment and ELF LOAD alignment. Exits nonzero on failure.
param(
  [string]$Apk = "$PSScriptRoot\..\app\build\outputs\apk\debug\app-debug.apk",
  [string]$Sdk = "$env:LOCALAPPDATA\Android\Sdk"
)
$ErrorActionPreference = 'Stop'
$apkFull = (Resolve-Path $Apk).Path
if (!(Test-Path $Sdk)) { throw "Android SDK not found at $Sdk" }
$zipalign = Get-ChildItem (Join-Path $Sdk 'build-tools') -Filter zipalign.exe -Recurse |
  Sort-Object -Property FullName -Descending | Select-Object -First 1
if (!$zipalign) { throw 'zipalign.exe not found. Install SDK Build Tools (35.0.0+).' }
Write-Host "1/2 APK ZIP 16 KB alignment: $($zipalign.FullName)"
& $zipalign.FullName -v -c -P 16 4 $apkFull
if ($LASTEXITCODE -ne 0) { throw 'ZIP alignment verification FAILED' }

$ndkBin = Get-ChildItem (Join-Path $Sdk 'ndk') -Filter llvm-objdump.exe -Recurse -ErrorAction SilentlyContinue |
  Where-Object { $_.FullName -match 'windows-x86_64' } |
  Sort-Object -Property FullName -Descending | Select-Object -First 1
if (!$ndkBin) {
  throw 'Cannot finish ELF test: install Android NDK r28+ in SDK Manager to get llvm-objdump.exe.'
}
Add-Type -AssemblyName System.IO.Compression.FileSystem
$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("emoji-16kb-" + [guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $tmp | Out-Null
try {
  [System.IO.Compression.ZipFile]::ExtractToDirectory($apkFull, $tmp)
  $libs = @(Get-ChildItem $tmp -Recurse -Filter *.so)
  if ($libs.Count -eq 0) { throw 'No native .so files found; inspect the APK dependencies.' }
  Write-Host "2/2 Checking $($libs.Count) ELF libraries with $($ndkBin.FullName)"
  foreach ($lib in $libs) {
    $load = @(& $ndkBin.FullName -p $lib.FullName | Select-String -Pattern '^\s*LOAD\s')
    if ($load.Count -eq 0) { throw "Missing LOAD data for $($lib.Name)" }
    foreach ($line in $load) {
      $s = $line.ToString()
      if ($s -notmatch 'align 2\*\*(\d+)') { throw "Unrecognized LOAD alignment: $s" }
      if ([int]$Matches[1] -lt 14) { throw "16 KB ELF FAIL: $($lib.FullName): $s" }
    }
    Write-Host "  PASS: $($lib.FullName.Substring($tmp.Length + 1))"
  }
} finally {
  Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
Write-Host 'ZIP and ELF alignment VERIFIED for this APK. Still run on a 16 KB emulator/device.'
