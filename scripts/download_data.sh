#!/usr/bin/env bash
# Downloads the SciFact release (Wadden et al., 2020) into ./data
set -euo pipefail
curl -sL https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz | tar xz
