#!/usr/bin/env bash
# Build the Linux image that ruskin-setup.exe embeds. Needs root (chroot). Usage: build.sh out.tar.gz
set -euo pipefail
out=$(realpath -m "$1"); here=$(cd "$(dirname "$0")" && pwd)
UBUNTU=24.04.5
UBUNTU_SHA=e77b6f10c2590cef872b33ee9f635a0e3fd1f57fb074c0e52b5c7f56147a0c86
work=$(mktemp -d); root=$work/root; mkdir "$root"
trap 'rm -rf "$work"' EXIT

curl -fsSL --retry 5 -o "$work/base.tgz" \
  "https://cdimage.ubuntu.com/ubuntu-base/releases/24.04/release/ubuntu-base-$UBUNTU-base-amd64.tar.gz"
echo "$UBUNTU_SHA  $work/base.tgz" | sha256sum -c -
tar -xzf "$work/base.tgz" -C "$root"

cp -L /etc/resolv.conf "$root/etc/resolv.conf"
# chroot apt needs no /proc, /sys or daemons for these packages
printf '#!/bin/sh\nexit 101\n' > "$root/usr/sbin/policy-rc.d"; chmod +x "$root/usr/sbin/policy-rc.d"
[ ! -r /dev/null ] || [ -e "$root/dev/null" ] || mknod -m 666 "$root/dev/null" c 1 3
run() { env -i PATH=/usr/sbin:/usr/bin:/sbin:/bin DEBIAN_FRONTEND=noninteractive \
  ${http_proxy:+http_proxy=$http_proxy} ${https_proxy:+https_proxy=$https_proxy} chroot "$root" "$@"; }
run apt-get update -q
# gcc and headers let ruskin build its io_uring and copy helpers
run apt-get install -qy --no-install-recommends ca-certificates python3 gcc libc6-dev
run apt-get clean
run useradd --create-home --shell /bin/bash ruskin

# uv, from its PyPI wheel (pip verifies the hash PyPI publishes)
python3 -m pip download -q --no-deps --only-binary :all: --platform manylinux_2_17_x86_64 -d "$work" uv
python3 -I -m zipfile -e "$work"/uv-*.whl "$work/uv"
install -m 755 "$work"/uv/uv-*.data/scripts/uv "$root/usr/local/bin/uv"

install -m 644 "$here/wsl.conf" "$root/etc/wsl.conf"
install -m 644 "$here/wsl-distribution.conf" "$root/etc/wsl-distribution.conf"
rm -rf "$root"/var/lib/apt/lists/* "$root"/var/log/* "$root"/usr/share/{doc,man,locale}/* "$root/usr/sbin/policy-rc.d"
rm -f "$root/etc/resolv.conf"   # WSL writes its own
mkdir -p "$(dirname "$out")"
tar --numeric-owner --xattrs -C "$root" -c . | gzip -9 > "$out"
ls -l "$out"
