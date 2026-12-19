<#
.SYNOPSIS
    Runs InferenceLab's local validation checks with the project's .venv.

.DESCRIPTION
    quick     Ruff check, plus pytest without integration or slow tests.
    standard  Ruff check, Ruff format check, plus the full default pytest suite.
              Real-model tests stay skipped.
    hardware  The real-model integration tests, including the GPU tests. Loads the
              cached model and uses the GPU. Requires -AuthorizeHardware.

    Exit codes:
      0  every step passed and the test results are complete
      2  hardware mode was requested without -AuthorizeHardware; nothing was run
      3  no command failed, but the results are missing, incomplete or insufficient
      n  otherwise, the exit code of the first command that failed

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy RemoteSigned -File scripts\validate.ps1 -Mode quick
#>
[CmdletBinding()]
param(
    [ValidateSet('quick', 'standard', 'hardware')]
    [string]$Mode = 'quick',

    [switch]$AuthorizeHardware
)

if ($Mode -eq 'hardware' -and -not $AuthorizeHardware) {
    Write-Host 'REFUSED: hardware mode loads the real model and uses the GPU.'
    Write-Host 'Re-run with -AuthorizeHardware once the owner has approved the run. Nothing was run.'
    exit 2
}

# Every one of these must be present in the results and pass for hardware mode to
# succeed. Listed explicitly, so a renamed, deleted or unmarked test is noticed.
$requiredGpuTests = @(
    'tests.test_model_integration::test_cuda_placement_keeps_the_pinned_model'
    'tests.test_parity_integration::test_real_cpu_cuda_parity_batch_4_position_10'
    'tests.test_timing_integration::test_real_cuda_timing_smoke_batch_4'
    'tests.test_memory_integration::test_real_cuda_memory_profile_batch_4'
    'tests.test_benchmark_integration::test_real_cuda_benchmark_batch_1'
    'tests.test_timing_integration::test_cuda_synchronized_timing_is_not_dispatch_only'
)

$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
$ruff = Join-Path $root '.venv\Scripts\ruff.exe'

$steps = New-Object System.Collections.ArrayList
$problems = New-Object System.Collections.ArrayList
$gpuStatus = [ordered]@{}

function Add-Step([string]$Name, $Code) {
    if ($null -eq $Code) {
        [void]$problems.Add("$Name did not report an exit code")
        return
    }
    [void]$steps.Add([pscustomobject]@{ Name = $Name; ExitCode = [int]$Code })
}

function Invoke-Step([string]$Name, [string]$Exe, [string[]]$Arguments) {
    Write-Host ''
    Write-Host "==> $Name"
    $global:LASTEXITCODE = $null
    & $Exe @Arguments | Out-Host
    Add-Step $Name $global:LASTEXITCODE
}

function Invoke-Pytest([string[]]$Selection, [string]$ResultsPath) {
    # Collect first, so the results can be checked against what should have run.
    Write-Host ''
    Write-Host '==> pytest collection'
    $global:LASTEXITCODE = $null
    $listing = & $python -m pytest --collect-only -q @Selection
    $code = $global:LASTEXITCODE
    Add-Step 'pytest collection' $code
    if ($code -ne 0) {
        $listing | Out-Host
        [void]$problems.Add('pytest did not run because collection was unsuccessful')
        return
    }
    $expected = @($listing | Where-Object { $_ -match '^\S+\.py::' }).Count
    Write-Host "$expected tests selected"

    Invoke-Step 'pytest' $python (@('-m', 'pytest', '-v', '-ra', "--junitxml=$ResultsPath") + $Selection)

    if (-not (Test-Path -LiteralPath $ResultsPath -PathType Leaf)) {
        [void]$problems.Add('pytest produced no results file')
        return
    }
    try {
        $doc = New-Object System.Xml.XmlDocument
        $doc.Load($ResultsPath)
        $cases = @($doc.SelectNodes('//testcase'))
    }
    catch {
        [void]$problems.Add("pytest results could not be parsed: $($_.Exception.Message)")
        return
    }

    $count = @{ passed = 0; failed = 0; error = 0; skipped = 0 }
    $byId = @{}
    foreach ($case in $cases) {
        $outcome = 'passed'
        if ($case.SelectSingleNode('failure')) { $outcome = 'failed' }
        elseif ($case.SelectSingleNode('error')) { $outcome = 'error' }
        elseif ($case.SelectSingleNode('skipped')) { $outcome = 'skipped' }
        $count[$outcome]++
        $id = '{0}::{1}' -f $case.GetAttribute('classname'), $case.GetAttribute('name')
        if (-not $byId.ContainsKey($id)) { $byId[$id] = @() }
        $byId[$id] += $outcome
    }

    Write-Host ''
    Write-Host ('Test results: {0} passed, {1} failed, {2} errors, {3} skipped' -f `
            $count.passed, $count.failed, $count.error, $count.skipped)

    if ($expected -eq 0) { [void]$problems.Add('no tests were selected') }
    if ($byId.Count -ne $expected) {
        [void]$problems.Add("results are incomplete: $expected tests selected, $($byId.Count) reported")
    }
    if ($count.failed + $count.error -gt 0) {
        [void]$problems.Add("$($count.failed) failed and $($count.error) errored")
    }
    if ($count.passed -eq 0) { [void]$problems.Add('no test passed') }

    if ($Mode -eq 'hardware') {
        if ($count.skipped -gt 0) {
            [void]$problems.Add("$($count.skipped) tests were skipped; hardware mode allows no skips")
        }
        foreach ($id in $requiredGpuTests) {
            if (-not $byId.ContainsKey($id)) {
                $status = 'missing'
            }
            else {
                $notPassed = @($byId[$id] | Where-Object { $_ -ne 'passed' })
                $status = if ($notPassed.Count -gt 0) { $notPassed[0] } else { 'passed' }
            }
            $gpuStatus[$id] = $status
            if ($status -ne 'passed') {
                [void]$problems.Add("required GPU test ${status}: $id")
            }
        }
    }
}

# The integration run alone would still select a required test that lost its gpu
# marker, so the marker is checked against an independent `-m gpu` collection.
# Returns $true only if every required test is in that selection.
function Test-GpuMarkers {
    Write-Host ''
    Write-Host '==> pytest gpu marker check'
    $global:LASTEXITCODE = $null
    $listing = & $python -m pytest --collect-only -q -m gpu
    $code = $global:LASTEXITCODE
    Add-Step 'pytest gpu marker check' $code
    if ($code -ne 0) {
        $listing | Out-Host
        [void]$problems.Add('pytest did not run because collection was unsuccessful for -m gpu')
        return $false
    }

    $selected = @(
        foreach ($line in $listing) {
            if ($line -match '^(\S+)\.py::(.+)$') {
                '{0}::{1}' -f $Matches[1].Replace('/', '.'), $Matches[2]
            }
        }
    )
    if ($selected.Count -eq 0) {
        $listing | Out-Host
        [void]$problems.Add('pytest did not run because the -m gpu collection output could not be interpreted')
        return $false
    }

    $missing = @($requiredGpuTests | Where-Object { $selected -cnotcontains $_ })
    foreach ($id in $missing) {
        [void]$problems.Add("required GPU test missing from -m gpu selection (deleted, renamed or marker removed): $id")
    }
    if ($missing.Count -gt 0) {
        [void]$problems.Add('pytest did not run because the gpu marker check failed')
        return $false
    }
    Write-Host "all $($requiredGpuTests.Count) required GPU tests carry the gpu marker"
    return $true
}

$managedVars = @(
    'HF_HUB_OFFLINE'
    'TRANSFORMERS_OFFLINE'
    'INFERENCE_LAB_RUN_MODEL_INTEGRATION'
    'PYTEST_ADDOPTS'
)
$savedVars = @{}
foreach ($name in $managedVars) {
    $savedVars[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}

$tempDir = Join-Path ([IO.Path]::GetTempPath()) ('inference-lab-validate-' + [guid]::NewGuid())
$resultsPath = Join-Path $tempDir 'junit.xml'
$pushed = $false

try {
    foreach ($exe in $python, $ruff) {
        if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { throw "not found: $exe" }
    }
    Push-Location -LiteralPath $root -ErrorAction Stop
    $pushed = $true
    [void](New-Item -ItemType Directory -Path $tempDir -ErrorAction Stop)

    $env:HF_HUB_OFFLINE = '1'
    $env:TRANSFORMERS_OFFLINE = '1'
    # Extra pytest options from the shell could deselect tests.
    $env:PYTEST_ADDOPTS = $null
    # Never inherited: only an authorized hardware run turns the opt-in on.
    $env:INFERENCE_LAB_RUN_MODEL_INTEGRATION = if ($Mode -eq 'hardware') { '1' } else { $null }

    switch ($Mode) {
        'quick' {
            Invoke-Step 'ruff check' $ruff @('check', '.')
            Invoke-Pytest @('-m', 'not integration and not slow') $resultsPath
        }
        'standard' {
            Invoke-Step 'ruff check' $ruff @('check', '.')
            Invoke-Step 'ruff format --check' $ruff @('format', '--check', '.')
            Invoke-Pytest @() $resultsPath
        }
        'hardware' {
            if (Test-GpuMarkers) {
                Invoke-Pytest @('-m', 'integration or gpu', '-s') $resultsPath
            }
        }
    }
}
catch {
    [void]$problems.Add("validation script error: $($_.Exception.Message)")
}
finally {
    foreach ($name in $managedVars) {
        [Environment]::SetEnvironmentVariable($name, $savedVars[$name], 'Process')
    }
    if ($pushed) { Pop-Location }
    if (Test-Path -LiteralPath $resultsPath) { Remove-Item -LiteralPath $resultsPath -Force }
    if (Test-Path -LiteralPath $tempDir) { Remove-Item -LiteralPath $tempDir -Force }
}

Write-Host ''
Write-Host "==== Validation summary ($Mode) ===="
foreach ($step in $steps) {
    Write-Host ('  {0,-22} exit {1}' -f $step.Name, $step.ExitCode)
}
foreach ($problem in $problems) {
    Write-Host "  PROBLEM: $problem"
}

if ($Mode -ne 'hardware') {
    Write-Host "GPU tests: NOT VERIFIED ($Mode mode does not run them)."
}
else {
    foreach ($id in $gpuStatus.Keys) { Write-Host "  GPU test $($gpuStatus[$id]): $id" }
    $gpuNotPassed = @($gpuStatus.Values | Where-Object { $_ -ne 'passed' })
    if ($gpuStatus.Count -eq $requiredGpuTests.Count -and $gpuNotPassed.Count -eq 0) {
        Write-Host 'GPU tests: all required tests executed and passed.'
        Write-Host 'This is NOT complete M2 GPU acceptance (see docs/STATUS.md).'
    }
    else {
        Write-Host 'GPU tests: NOT VERIFIED.'
    }
}

$exitCode = 0
$firstFailure = $steps | Where-Object { $_.ExitCode -ne 0 } | Select-Object -First 1
if ($firstFailure) { $exitCode = $firstFailure.ExitCode }
elseif ($problems.Count -gt 0 -or $steps.Count -eq 0) { $exitCode = 3 }

if ($exitCode -eq 0) { Write-Host "RESULT: PASSED ($Mode)" }
else { Write-Host "RESULT: FAILED ($Mode), exit code $exitCode" }
exit $exitCode
