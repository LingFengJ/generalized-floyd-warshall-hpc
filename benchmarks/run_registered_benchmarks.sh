#!/usr/bin/env bash
set -euo pipefail

BUILD_DIR="${BUILD_DIR:-cmake-build-release}"

cmake --build "${BUILD_DIR}" --target fw
"./${BUILD_DIR}/fw" "$@"
