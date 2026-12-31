#!/usr/bin/env bash
# Use the same BF16 bias epilogue as the reference build. Do not depend on
# Python, or on the host's unversioned symlinks, to select a runtime library.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
verify() (
    cd "$1"
    sha256sum --strict --quiet --check - <<'HASHES'
c8d378bf44c738938dc8a6878f3eb382fbe14f1c0d9e7ed91049b29ccd93f9ce  libcublas.so.13
feefd59a62efab458bc2217900bd946b3e369f41c82494590f041ad689b22581  libcublasLt.so.13
HASHES
)
if [[ -d build/blas ]] && verify build/blas; then
    exit 0
fi
temp=$(mktemp -d build/.blas.XXXXXXXX)
trap 'rm -rf -- "$temp"' EXIT
mkdir "$temp/lib"
if [[ -n "${KOTOWARI_CUBLAS_DIR:-}" ]]; then
    cp -L --reflink=auto -- "$KOTOWARI_CUBLAS_DIR"/{libcublas,libcublasLt}.so.13 "$temp/lib/"
else
    wheel=https://files.pythonhosted.org/packages/42/4c/88be5ab23a60197dce6c4af7098be80fde0bbd146186d4908e50cc5823ab/nvidia_cublas-13.4.3.11-py3-none-manylinux_2_27_x86_64.whl
    curl --fail --location --retry 3 --output "$temp/blas.whl" "$wheel"
    echo "56682374ec2a1c386b20308a834ebb346c438db29db143e6e75b70b1b0009eea  $temp/blas.whl" | sha256sum --strict --check
    unzip -jq "$temp/blas.whl" 'nvidia/cu13/lib/libcublas*.so.13' '*.dist-info/licenses/*' -d "$temp/lib"
fi
verify "$temp/lib"
mkdir -p build/blas
mv -- "$temp/lib/"* build/blas/
