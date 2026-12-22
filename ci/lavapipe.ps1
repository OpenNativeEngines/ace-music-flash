# The hosted runner is disposable. Never register the test driver on a developer machine.
$ErrorActionPreference = 'Stop'
if ($env:GITHUB_ACTIONS -ne 'true' -or $env:ONE_RUNNER -ne 'github-hosted') {
    throw 'This script is for a GitHub-hosted runner only'
}
$version = '26.3.2'
$archive = "$env:RUNNER_TEMP\mesa.7z"
$driver = "$env:RUNNER_TEMP\lavapipe"
$url = "https://github.com/pal1000/mesa-dist-win/releases/download/$version/mesa3d-$version-release-msvc.7z"
curl.exe --fail --location --retry 3 $url -o $archive
if ((Get-FileHash $archive -Algorithm SHA256).Hash -ne 'c84f03ab5732298821e9d72c9d459f5301a1f1a98ce9a195f0e5fabfc8056d08') {
    throw 'Unexpected Mesa archive digest'
}
7z.exe e $archive "-o$driver" 'x64\lvp_icd.x86_64.json' 'x64\vulkan_lvp.dll' -y
if ($LASTEXITCODE) { throw 'Cannot extract the software driver' }
$manifest = (Get-Item "$driver\lvp_icd.x86_64.json").FullName
Get-Item "$driver\vulkan_lvp.dll"
$env:VK_DRIVER_FILES = $manifest
$env:GGML_VK_VISIBLE_DEVICES = '0'
# This driver returns wrong values at the edges of cooperative matrix products in some runs.
$env:GGML_VK_DISABLE_COOPMAT = '1'

# Elevated Windows processes ignore VK_DRIVER_FILES. Register only our checked, temporary manifest.
$drivers = 'HKLM:\SOFTWARE\Khronos\Vulkan\Drivers'
if (!(Test-Path $drivers)) { New-Item -Path $drivers -Force | Out-Null }
New-ItemProperty -Path $drivers -Name $manifest -Value 0 -PropertyType DWord | Out-Null
try {
    $result = .\out\one-ace-flash.exe check
    if ($LASTEXITCODE) {
        $env:VK_LOADER_DEBUG = 'error,warn,driver'
        & "$env:VULKAN_SDK\Bin\vulkaninfo.exe" --summary
        throw "Vulkan compute failed: $result"
    }
    if (($result | ConvertFrom-Json).description -notmatch 'llvmpipe') {
        throw "Expected the Mesa CPU driver, got $result"
    }
    $result
    ctest --test-dir build -R '.*-vulkan$' --no-tests=error --output-on-failure --timeout 420
    if ($LASTEXITCODE) { throw 'Vulkan integration tests failed' }
} finally {
    Remove-ItemProperty -Path $drivers -Name $manifest
}
