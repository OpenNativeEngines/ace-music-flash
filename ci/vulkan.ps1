$ErrorActionPreference = 'Stop'
$version = '1.4.357.0'
$installer = "$env:RUNNER_TEMP\VulkanSDK.exe"
$root = "C:\VulkanSDK\$version"
curl.exe --fail --location --retry 3 "https://sdk.lunarg.com/sdk/download/$version/windows/vulkansdk-windows-X64-$version.exe" -o $installer
if ((Get-FileHash $installer -Algorithm SHA256).Hash -ne '81f474711e9042f4cd22b31b2f7a8870db2e428b21586fb43dd80150be97310d') {
    throw 'Unexpected Vulkan SDK digest'
}
$install = Start-Process $installer -ArgumentList "--root $root --accept-licenses --default-answer --confirm-command install" -Wait -PassThru
if ($install.ExitCode) { throw "SDK installer failed with $($install.ExitCode)" }
"VULKAN_SDK=$root" >> $env:GITHUB_ENV
"$root\Bin" >> $env:GITHUB_PATH
