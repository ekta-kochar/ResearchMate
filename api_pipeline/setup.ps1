<# One-time setup launcher for ResearchMate on Windows PowerShell. #>
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$pythonCmd = $null

if (Get-Command py -ErrorAction SilentlyContinue) {
    foreach ($ver in @("3.14", "3.13", "3.12", "3.11", "3.10")) {
        try {
            $out = & py "-$ver" -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $out) {
                $pythonCmd = @("py", "-$ver")
                break
            }
        } catch {}
    }
}

if (-not $pythonCmd -and (Get-Command python -ErrorAction SilentlyContinue)) {
    $verOk = & python -c "import sys; print((3,10) <= sys.version_info[:2] <= (3,14))" 2>$null
    if ($LASTEXITCODE -eq 0 -and $verOk -eq "True") {
        $pythonCmd = @("python")
    }
}

if (-not $pythonCmd) {
    Write-Error "Python 3.10-3.14 is required on Windows for ChromaDB/onnxruntime. Install Python 3.14 from python.org and re-run .\setup.ps1."
    exit 1
}

if ($pythonCmd.Length -gt 1) {
    & $pythonCmd[0] $pythonCmd[1] "setup_env.py" @ExtraArgs
} else {
    & $pythonCmd[0] "setup_env.py" @ExtraArgs
}
exit $LASTEXITCODE
