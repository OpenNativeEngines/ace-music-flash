#!/usr/bin/env bash
set -euo pipefail

sudo apt-get update
sudo apt-get install -y libvulkan-dev spirv-headers mesa-vulkan-drivers ninja-build
driver=$(find /usr/share/vulkan/icd.d -name 'lvp*.json' -print -quit)
test -n "$driver"
echo "VK_DRIVER_FILES=$driver" >> "$GITHUB_ENV"

cd "$RUNNER_TEMP"
version=1.4.357.0
curl --fail --location --retry 3 "https://sdk.lunarg.com/sdk/download/$version/linux/vulkansdk-linux-x86_64-$version.tar.xz" -o sdk.tar.xz
echo "0f09bf6a0625e346bf004be70b92907e934a4c76606b323441b2baf3a5a0e66d  sdk.tar.xz" | sha256sum --check
tar -xf sdk.tar.xz "$version/x86_64"
echo "VULKAN_SDK=$RUNNER_TEMP/$version/x86_64" >> "$GITHUB_ENV"
echo "$RUNNER_TEMP/$version/x86_64/bin" >> "$GITHUB_PATH"
