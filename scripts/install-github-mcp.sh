#!/usr/bin/env bash
# Install github-mcp-server into ./.bin so the agent can spawn it as a
# stdio subprocess. Idempotent: re-running with the pinned version is a no-op.
#
# Usage:
#   bash scripts/install-github-mcp.sh
#   export PATH="$PWD/.bin:$PATH"

set -euo pipefail

VERSION="${GITHUB_MCP_VERSION:-1.0.4}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="${REPO_ROOT}/.bin"
BIN_PATH="${BIN_DIR}/github-mcp-server"

if [[ -x "${BIN_PATH}" ]]; then
  installed="$("${BIN_PATH}" --version 2>/dev/null || true)"
  if [[ "${installed}" == *"${VERSION}"* ]]; then
    echo "github-mcp-server ${VERSION} already installed at ${BIN_PATH}"
    exit 0
  fi
fi

uname_s="$(uname -s)"
uname_m="$(uname -m)"

case "${uname_s}" in
  Darwin) os="Darwin" ;;
  Linux)  os="Linux" ;;
  *) echo "Unsupported OS: ${uname_s}" >&2; exit 1 ;;
esac

case "${uname_m}" in
  x86_64|amd64) arch="x86_64" ;;
  arm64|aarch64) arch="arm64" ;;
  *) echo "Unsupported arch: ${uname_m}" >&2; exit 1 ;;
esac

asset="github-mcp-server_${os}_${arch}.tar.gz"
url="https://github.com/github/github-mcp-server/releases/download/v${VERSION}/${asset}"

mkdir -p "${BIN_DIR}"
tmp="$(mktemp -d)"
trap 'rm -rf "${tmp}"' EXIT

echo "Downloading ${url}"
curl -fsSL "${url}" -o "${tmp}/${asset}"
tar -xzf "${tmp}/${asset}" -C "${tmp}"

# The archive layout has historically varied; locate the binary.
src="$(find "${tmp}" -type f -name github-mcp-server -perm -u+x | head -n1)"
if [[ -z "${src}" ]]; then
  src="$(find "${tmp}" -type f -name github-mcp-server | head -n1)"
fi
if [[ -z "${src}" ]]; then
  echo "github-mcp-server binary not found in archive" >&2
  exit 1
fi

install -m 0755 "${src}" "${BIN_PATH}"
echo "Installed github-mcp-server ${VERSION} to ${BIN_PATH}"
echo "Add to PATH:  export PATH=\"${BIN_DIR}:\$PATH\""
