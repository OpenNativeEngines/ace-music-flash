# Use a private, process-scoped Vulkan ICD on the hosted Windows runner.
$ErrorActionPreference = 'Stop'
$version = '26.3.2'
$archive = "$env:RUNNER_TEMP\mesa.7z"
$driver = "$env:RUNNER_TEMP\lavapipe"
$url = "https://github.com/pal1000/mesa-dist-win/releases/download/$version/mesa3d-$version-release-msvc.7z"
curl.exe --fail --location --retry 3 $url -o $archive
if ((Get-FileHash $archive -Algorithm SHA256).Hash -ne 'c84f03ab5732298821e9d72c9d459f5301a1f1a98ce9a195f0e5fabfc8056d08') {
    throw 'Unexpected Mesa archive digest'
}
7z.exe e $archive -o"$driver" 'x64\lvp_icd.x86_64.json' 'x64\vulkan_lvp.dll' -y
if ($LASTEXITCODE) { throw 'Cannot extract the software driver' }
$env:VK_DRIVER_FILES = "$driver\lvp_icd.x86_64.json"
$env:GGML_VK_VISIBLE_DEVICES = '0'
$result = .\out\one-ace-flash.exe check
if ($LASTEXITCODE) { throw "Vulkan compute failed: $result" }
if (($result | ConvertFrom-Json).description -notmatch 'llvmpipe') {
    throw "Expected the Mesa CPU driver, got $result"
}
$result
ctest --test-dir build -R '-vulkan$' --output-on-failure --timeout 420
if ($LASTEXITCODE) { throw 'Vulkan integration tests failed' }
