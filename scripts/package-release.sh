#!/usr/bin/env bash
set -euo pipefail

# Build release binaries and package a standalone Rusty Warfare release archive
# into dist/rusty-warfare-<os>-<arch>.tar.gz (Linux/macOS) or .zip (Windows)
# alongside a .sha256 digest file.
#
# Environment overrides:
#   CARGO_TARGET_DIR      Custom Cargo target directory (defaults to target/).
#   RW_NATIVE_AUDIO=1|0   Force or disable Linux `native-audio` (cpal/ALSA) feature.
#                         Defaults to auto-detect via `pkg-config --exists alsa`.

if [[ $# -ne 0 ]]; then
  echo "usage: $0" >&2
  exit 2
fi

CALLER_PWD="$(pwd)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

RAW_OS="$(uname -s)"
case "${RAW_OS}" in
  Linux*) OS_NAME="linux" ;;
  Darwin*) OS_NAME="macos" ;;
  MINGW* | MSYS* | CYGWIN*) OS_NAME="windows" ;;
  *)
    echo "error: unsupported OS '${RAW_OS}'" >&2
    exit 1
    ;;
esac

RAW_ARCH="$(uname -m)"
if [[ "${OS_NAME}" == "windows" ]]; then
  WIN_ARCH="${PROCESSOR_ARCHITEW6432:-${PROCESSOR_ARCHITECTURE:-}}"
  case "${WIN_ARCH}" in
    ARM64 | arm64 | AARCH64 | aarch64) RAW_ARCH="aarch64" ;;
    AMD64 | amd64 | X86_64 | x86_64) RAW_ARCH="x86_64" ;;
  esac
fi
case "${RAW_ARCH}" in
  x86_64 | amd64 | AMD64) ARCH_NAME="x86_64" ;;
  aarch64 | arm64 | ARM64) ARCH_NAME="aarch64" ;;
  *) ARCH_NAME="${RAW_ARCH}" ;;
esac

EXE_SUFFIX=""
if [[ "${OS_NAME}" == "windows" ]]; then
  EXE_SUFFIX=".exe"
fi

if [[ -n "${CARGO_TARGET_DIR:-}" ]]; then
  if [[ "${CARGO_TARGET_DIR}" == /* || "${CARGO_TARGET_DIR}" =~ ^[A-Za-z]:[/\\] ]]; then
    TARGET_DIR="${CARGO_TARGET_DIR}"
  else
    TARGET_DIR="${CALLER_PWD}/${CARGO_TARGET_DIR}"
  fi
  export CARGO_TARGET_DIR="${TARGET_DIR}"
  TARGET_DIR_POSIX="${TARGET_DIR}"
  if [[ "${OS_NAME}" == "windows" ]] && command -v cygpath >/dev/null 2>&1; then
    TARGET_DIR_POSIX="$(cygpath -u "${TARGET_DIR}")"
  fi
else
  TARGET_DIR_POSIX="${REPO_ROOT}/target"
fi

if command -v mise >/dev/null 2>&1 && [[ -f "${REPO_ROOT}/mise.toml" ]]; then
  CARGO_CMD=(mise exec -- cargo)
elif command -v cargo >/dev/null 2>&1; then
  CARGO_CMD=(cargo)
elif command -v mise >/dev/null 2>&1; then
  CARGO_CMD=(mise exec -- cargo)
else
  echo "error: neither 'mise' nor 'cargo' found in PATH" >&2
  exit 1
fi

CLIENT_FEATURE_ARGS=()
if [[ "${OS_NAME}" == "linux" ]]; then
  NATIVE_AUDIO="${RW_NATIVE_AUDIO:-auto}"
  case "${NATIVE_AUDIO}" in
    1 | true | yes)
      CLIENT_FEATURE_ARGS=(--features native-audio)
      echo "[package] Linux audio backend: native-audio (cpal/ALSA forced via RW_NATIVE_AUDIO)"
      ;;
    0 | false | no)
      echo "[package] Linux audio backend: default persistent audio stream (RW_NATIVE_AUDIO=0)"
      ;;
    auto)
      if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists alsa; then
        CLIENT_FEATURE_ARGS=(--features native-audio)
        echo "[package] Linux audio backend: native-audio (cpal/ALSA detected via pkg-config)"
      else
        echo "[package] Linux audio backend: default persistent PipeWire/PulseAudio/ALSA stream (libasound2-dev not installed)"
      fi
      ;;
    *)
      echo "error: invalid RW_NATIVE_AUDIO='${NATIVE_AUDIO}' (expected 1, 0, or auto)" >&2
      exit 1
      ;;
  esac
fi

echo "[package] Building rw-client (release)..."
"${CARGO_CMD[@]}" build --locked --release -p rw-client ${CLIENT_FEATURE_ARGS[@]+"${CLIENT_FEATURE_ARGS[@]}"}
echo "[package] Building rw-headless (release)..."
"${CARGO_CMD[@]}" build --locked --release -p rw-headless

CLIENT_BIN="${TARGET_DIR_POSIX}/release/rw-client${EXE_SUFFIX}"
HEADLESS_BIN="${TARGET_DIR_POSIX}/release/rw-headless${EXE_SUFFIX}"

for bin in "${CLIENT_BIN}" "${HEADLESS_BIN}"; do
  if [[ ! -f "${bin}" ]]; then
    echo "error: expected release binary missing: ${bin}" >&2
    exit 1
  fi
done

WORK_DIR="$(mktemp -d)"
STAGE_DIR="${WORK_DIR}/stage"
mkdir "${STAGE_DIR}"
cleanup() {
  rm -rf "${WORK_DIR}"
}
trap cleanup EXIT

cp "${CLIENT_BIN}" "${STAGE_DIR}/rw-client${EXE_SUFFIX}"
cp "${HEADLESS_BIN}" "${STAGE_DIR}/rw-headless${EXE_SUFFIX}"
chmod +x "${STAGE_DIR}/rw-client${EXE_SUFFIX}" "${STAGE_DIR}/rw-headless${EXE_SUFFIX}"

cp -R "${REPO_ROOT}/mods" "${STAGE_DIR}/mods"
cp -R "${REPO_ROOT}/maps" "${STAGE_DIR}/maps"
rm -rf "${STAGE_DIR}/mods/.cache" "${STAGE_DIR}/maps/.cache"

cp "${REPO_ROOT}/README.md" "${STAGE_DIR}/README.md"
cp "${REPO_ROOT}/LICENSE-MIT" "${STAGE_DIR}/LICENSE-MIT"
cp "${REPO_ROOT}/LICENSE-APACHE" "${STAGE_DIR}/LICENSE-APACHE"
cp -R "${REPO_ROOT}/docs" "${STAGE_DIR}/docs"

mkdir -p "${STAGE_DIR}/packaging"
cp "${REPO_ROOT}/packaging/rusty-warfare.desktop" "${STAGE_DIR}/packaging/rusty-warfare.desktop"
cp "${REPO_ROOT}/packaging/rusty-warfare.svg" "${STAGE_DIR}/packaging/rusty-warfare.svg"

# Strip macOS/editor stray metadata if any exists inside staged trees
find "${STAGE_DIR}" -depth \( -name '.DS_Store' -o -name '._*' -o -name '__MACOSX' \) -exec rm -rf {} + 2>/dev/null || true

DIST_DIR="${REPO_ROOT}/dist"
mkdir -p "${DIST_DIR}"

ARCHIVE_BASE="rusty-warfare-${OS_NAME}-${ARCH_NAME}"
if [[ "${OS_NAME}" == "windows" ]]; then
  ARCHIVE_NAME="${ARCHIVE_BASE}.zip"
else
  ARCHIVE_NAME="${ARCHIVE_BASE}.tar.gz"
fi
ARCHIVE_PATH="${DIST_DIR}/${ARCHIVE_NAME}"
SHA_PATH="${ARCHIVE_PATH}.sha256"

if [[ "${OS_NAME}" == "windows" ]]; then
  rm -f "${ARCHIVE_PATH}"
  if command -v zip >/dev/null 2>&1; then
    (
      cd "${STAGE_DIR}"
      zip -qr "${ARCHIVE_PATH}" \
        "rw-client${EXE_SUFFIX}" \
        "rw-headless${EXE_SUFFIX}" \
        mods \
        maps \
        README.md \
        LICENSE-MIT \
        LICENSE-APACHE \
        docs \
        packaging
    )
  else
    PS_CMD=""
    for candidate in pwsh powershell.exe powershell; do
      if command -v "${candidate}" >/dev/null 2>&1; then
        PS_CMD="${candidate}"
        break
      fi
    done
    if [[ -z "${PS_CMD}" ]]; then
      echo "error: neither 'zip' nor PowerShell ('pwsh'/'powershell') found in PATH for Windows .zip archive" >&2
      exit 1
    fi
    PS_STAGE_DIR="${STAGE_DIR}"
    PS_ARCHIVE_PATH="${ARCHIVE_PATH}"
    if command -v cygpath >/dev/null 2>&1; then
      PS_STAGE_DIR="$(cygpath -w "${STAGE_DIR}")"
      PS_ARCHIVE_PATH="$(cygpath -w "${ARCHIVE_PATH}")"
    fi
    # shellcheck disable=SC2016
    RW_STAGE_DIR="${PS_STAGE_DIR}" RW_ARCHIVE_PATH="${PS_ARCHIVE_PATH}" \
      "${PS_CMD}" -NoProfile -Command 'Compress-Archive -Path (Join-Path $env:RW_STAGE_DIR "*") -DestinationPath $env:RW_ARCHIVE_PATH -Force'
  fi
else
  COPYFILE_DISABLE=1 tar -C "${STAGE_DIR}" -czf "${ARCHIVE_PATH}" \
    "rw-client${EXE_SUFFIX}" \
    "rw-headless${EXE_SUFFIX}" \
    mods \
    maps \
    README.md \
    LICENSE-MIT \
    LICENSE-APACHE \
    docs \
    packaging
fi

if command -v sha256sum >/dev/null 2>&1; then
  (cd "${DIST_DIR}" && sha256sum "${ARCHIVE_NAME}" >"${ARCHIVE_NAME}.sha256")
elif command -v shasum >/dev/null 2>&1; then
  (cd "${DIST_DIR}" && shasum -a 256 "${ARCHIVE_NAME}" >"${ARCHIVE_NAME}.sha256")
elif [[ "${OS_NAME}" == "windows" ]]; then
  PS_CMD=""
  for candidate in pwsh powershell.exe powershell; do
    if command -v "${candidate}" >/dev/null 2>&1; then
      PS_CMD="${candidate}"
      break
    fi
  done
  if [[ -z "${PS_CMD}" ]]; then
    echo "error: neither 'sha256sum', 'shasum', nor PowerShell found in PATH" >&2
    exit 1
  fi
  PS_ARCHIVE_PATH="${ARCHIVE_PATH}"
  PS_SHA_PATH="${SHA_PATH}"
  if command -v cygpath >/dev/null 2>&1; then
    PS_ARCHIVE_PATH="$(cygpath -w "${ARCHIVE_PATH}")"
    PS_SHA_PATH="$(cygpath -w "${SHA_PATH}")"
  fi
  # shellcheck disable=SC2016
  RW_ARCHIVE_PATH="${PS_ARCHIVE_PATH}" RW_ARCHIVE_NAME="${ARCHIVE_NAME}" RW_SHA_PATH="${PS_SHA_PATH}" \
    "${PS_CMD}" -NoProfile -Command '$hash = (Get-FileHash -Algorithm SHA256 $env:RW_ARCHIVE_PATH).Hash.ToLowerInvariant(); Set-Content -NoNewline -Path $env:RW_SHA_PATH -Value ($hash + "  " + $env:RW_ARCHIVE_NAME + "`n")'
else
  echo "error: neither 'sha256sum' nor 'shasum' found in PATH" >&2
  exit 1
fi

ARCHIVE_SIZE="$(du -h "${ARCHIVE_PATH}" | awk '{print $1}')"
echo "[package] Created ${ARCHIVE_PATH} (${ARCHIVE_SIZE})"
echo "[package] SHA-256: $(cat "${SHA_PATH}")"
