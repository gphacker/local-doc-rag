#!/usr/bin/env bash
# Download the public NIOP documents published by IBTTA into data/.
# Only these public files are used by this project.
set -euo pipefail

DATA_DIR="${NIOP_DATA_DIR:-data}"
BASE="https://www.ibtta.org/sites/default/files/documents/Jobs"
mkdir -p "$DATA_DIR"

fetch() {
  local name="$1" url="$2"
  echo "Downloading $name"
  curl -fL --retry 2 -o "$DATA_DIR/$name" "$url"
}

fetch "NIOP_ICD_v2.0.pdf" \
  "$BASE/NIOP%20ICD%20Version%202.0%20RELEASED%2020230501.pdf"
fetch "NIOP_Business_Rules_AppA_v1.0.pdf" \
  "$BASE/NIOP%20Business%20Rules%20-%20Appendix%20A%20-%20VERSION%201.0%20FINAL%20RELEASED%2020230501.pdf"

sha256sum "$DATA_DIR"/*.pdf
