$ErrorActionPreference = 'Stop'
$ProjectDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $ProjectDir

function Resolve-Python312 {
    $candidates = @(
        @{ Exe = 'py'; Prefix = @('-3') },
        @{ Exe = 'python'; Prefix = @() },
        @{ Exe = 'python3'; Prefix = @() }
    )
    foreach ($candidate in $candidates) {
        $cmd = Get-Command $candidate.Exe -ErrorAction SilentlyContinue
        if (-not $cmd) { continue }
        # Skip Microsoft Store App Execution Alias stubs that fail or open the Store.
        if ($cmd.Source -like '*\Microsoft\WindowsApps\*') { continue }
        try {
            $ok = & $cmd.Source @($candidate.Prefix + @('-c', 'import sys; print(sys.version_info >= (3, 12))')) 2>$null
            if ($LASTEXITCODE -eq 0 -and ($ok | Select-Object -Last 1).Trim() -eq 'True') {
                return @{ Exe = $cmd.Source; Prefix = $candidate.Prefix }
            }
        } catch {
            continue
        }
    }
    throw 'Python 3.12 or newer is required. Install Python 3.12+ from python.org (or winget install Python.Python.3.12) and ensure it is on PATH.'
}

$Py = Resolve-Python312
& $Py.Exe @($Py.Prefix + @('tools/release_installer.py') + $args)
if ($LASTEXITCODE -ne 0) { throw "Hearth setup failed with exit code $LASTEXITCODE." }
