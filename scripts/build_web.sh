#!/usr/bin/env bash
# Run from any directory. Requires rustup + cargo; no npm dependencies.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
rustup target add wasm32-unknown-unknown
cargo build --locked --release --target wasm32-unknown-unknown \
  --manifest-path "$root/web/request-layout/Cargo.toml"
mkdir -p "$root/web/public/wasm"
cp "$root/web/request-layout/target/wasm32-unknown-unknown/release/request_layout.wasm" \
  "$root/web/public/wasm/request_layout.wasm"
