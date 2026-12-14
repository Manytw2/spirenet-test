#!/usr/bin/env bash
# Regenerates host/publicized/sts2.dll (compile-time reference only) from the pinned host/game/sts2.dll.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
expect_sha="ddceb87905b6096deb7be975922e24a53992453675df26df545b1c46b1826c5d"
if [ "$(uname -s)" = "Darwin" ]; then
  if [ "$(uname -m)" = "arm64" ]; then
    expect_sha="ae309f852fb69204a59c04b7b5af63acc839829c65c1349777621ce616e65310"
  else
    expect_sha="4ddce0785ee4486140b4689e1232fdb2dfa410ce24b400946dc6e947c8eadfab"
  fi
fi
dotnet run --project "$here/tools/Publicizer/Publicizer.csproj" -c Release -- \
  "$here/game/sts2.dll" "$here/publicized/sts2.dll" \
  --expect-sha256 "$expect_sha"
