[CmdletBinding()]
param([switch]$Apply)

$ErrorActionPreference = 'Stop'
$workspace = (Resolve-Path -LiteralPath $PSScriptRoot).ProviderPath
$workspacePrefix = $workspace.TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar
$cachePaths = @('.pytest_cache', 'predictive_guard/__pycache__', 'tests/__pycache__', 'tools/__pycache__')
$targets = foreach ($relativePath in $cachePaths) {
    $path = $workspace
    foreach ($component in ($relativePath -split '/')) {
        $path = Join-Path $path $component
        if (-not (Test-Path -LiteralPath $path)) { break }
        $item = Get-Item -LiteralPath $path -Force
        if (-not $item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Expected an ordinary directory at $path"
        }
    }
    if (-not (Test-Path -LiteralPath (Join-Path $workspace $relativePath))) { continue }

    $resolved = (Resolve-Path -LiteralPath $path).ProviderPath
    if (-not $resolved.StartsWith($workspacePrefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Path is outside the project: $resolved"
    }
    $tracked = git -C $workspace ls-files -- $relativePath
    if ($LASTEXITCODE -ne 0 -or $tracked) { throw "Could not confirm that $relativePath is untracked." }

    $entries = @(Get-ChildItem -LiteralPath $resolved -Force -Recurse)
    if ($entries | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint } | Select-Object -First 1) {
        throw "Found a link in $resolved"
    }
    $bytes = ($entries | Where-Object { -not $_.PSIsContainer } | Measure-Object Length -Sum).Sum
    [pscustomobject]@{ Path = $resolved; Bytes = [long]$bytes }
}

if (-not $targets) {
    Write-Host 'No project caches found.'
    return
}

$targets | Format-Table -AutoSize
if (-not $Apply) {
    Write-Host 'Preview only. Run with -Apply to delete the listed caches.'
    return
}

foreach ($target in $targets) {
    Remove-Item -LiteralPath $target.Path -Recurse -Force
    Write-Host "Removed $($target.Path)"
}
