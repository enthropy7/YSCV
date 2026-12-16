#!/usr/bin/env bash
set -euo pipefail

# Bump version across all workspace crates.
# Usage: ./scripts/bump-version.sh <new_version>
#
# Guards:
#   1. Version must be valid semver (X.Y.Z).
#   2. CHANGELOG.md must contain an entry for the new version.
#   3. After bumping, every crate Cargo.toml must match the workspace version.

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 <version>" >&2
    exit 1
fi

cd "$(dirname "$0")/.."
VERSION="$1"

# Validate semver format
if ! [[ "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "Error: Invalid version format: $VERSION (expected X.Y.Z)" >&2
    exit 1
fi

# Check CHANGELOG entry exists
if ! grep -Fq "## [$VERSION]" CHANGELOG.md && ! grep -q "## \[Unreleased\]" CHANGELOG.md; then
    echo "Error: CHANGELOG.md has no entry for [$VERSION] or [Unreleased]." >&2
    echo "Add a changelog entry before bumping." >&2
    exit 1
fi

# Updating the shared version alone breaks path dependencies on a minor
# bump. Resolve the entire graph and restore the old files on failure.
python3 - "$VERSION" <<'PY'
import json
from pathlib import Path
import re
import subprocess
import sys

version = sys.argv[1]
series = version.rsplit(".", 1)[0]
requirement = version if series == "0.0" else series
originals = {}


def update(path, pattern, value, *, required=False):
    text = path.read_text()
    new, count = re.subn(pattern, lambda m: m[1] + value + '"', text, flags=re.MULTILINE)
    if required and count != 1:
        raise SystemExit(f"Expected a single version in {path}")
    if new != text:
        originals[path] = text
        path.write_text(new)
    return count


try:
    update(Path("Cargo.toml"), r'(^version = ")[^"]+"', version, required=True)
    update(Path("scripts/check-doc-counts.sh"), r'(^EXPECTED_VERSION=")[^"]+"',
           version, required=True)
    # Match the workspace's inline dependency tables with a path and
    # version in either order. Leave external dependencies untouched.
    internal = (r'(^yscv(?:-[\w-]+)?\s*=\s*\{(?=[^}]*\bpath\s*=)'
                r'[^}]*?\bversion\s*=\s*")[^"]+"')
    manifests = [*Path("crates").glob("*/Cargo.toml"),
                 *Path("apps").glob("*/Cargo.toml"), Path("examples/Cargo.toml")]
    deps = sum(update(path, internal, requirement) for path in manifests)
    lock = Path("Cargo.lock")
    originals[lock] = lock.read_text()
    result = subprocess.run(["cargo", "metadata", "--format-version", "1"],
                            stdout=subprocess.PIPE)
    if result.returncode:
        raise SystemExit("Cargo resolution failed. Restoring version files.")
    graph = json.loads(result.stdout)
    members = set(graph["workspace_members"])
    for package in graph["packages"]:
        if package["id"] in members and package["version"] != version:
            raise SystemExit(f"Version mismatch in {package['manifest_path']}")
    print(f"Verified {len(members)} packages at {version} and {deps} internal version requirements.")
except BaseException:
    for path, text in originals.items():
        path.write_text(text)
    raise
PY
