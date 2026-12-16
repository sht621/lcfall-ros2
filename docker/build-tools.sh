#!/bin/bash

# Fetch the fixed driver commit directly into the image's source workspace.
fetch-driver() (
    set -euo pipefail
    local repository="$1" commit="$2" destination="$3"
    if [[ ! "$commit" =~ ^[0-9a-f]{40}$ ]]; then
        echo "Expected a full lowercase commit SHA for $repository" >&2
        exit 1
    fi

    git init --quiet "$destination"
    cd "$destination"
    git fetch --quiet --no-tags --depth 1 "$repository" "$commit"
    git checkout --quiet --detach FETCH_HEAD
)
