#!/usr/bin/env bash
# MPFB (MakeHuman for Blender) + CC0 asset packs on titan.
# Run detached: nohup bash scripts/titan_fetch_mpfb.sh > logs/fetch_mpfb.log 2>&1 &
set -u
BLENDER="$HOME/tools/blender-5.1.1-linux-x64/blender"
DST="$HOME/LoopSprites/data/raw/mpfb"
mkdir -p "$DST/packs"
cd "$DST"

echo "=== [$(date)] MPFB extension"
MPFB_URL='https://extensions.blender.org/download/sha256:c075b3e9b94b8e5556a5f03f4653602d02ea306de08126e8f55ed6dee28a2dad/add-on-mpfb-v2.0.18.zip?repository=%2Fapi%2Fv1%2Fextensions%2F&blender_version_min=4.2.0'
[ -f mpfb-2.0.18.zip ] || curl -fL --retry 3 -o mpfb-2.0.18.zip "$MPFB_URL"
echo "sha256 expected c075b3e9b94b8e5556a5f03f4653602d02ea306de08126e8f55ed6dee28a2dad"
sha256sum mpfb-2.0.18.zip
"$BLENDER" -b --command extension install-file -r user_default --enable mpfb-2.0.18.zip
"$BLENDER" -b --command extension list 2>/dev/null | grep -i mpfb

echo "=== [$(date)] CC0 asset packs"
for p in makehuman_system_assets hair01 shirts01 pants01 shoes01 suits01 suits02 suits05 hats01 skins01 skins02 skins03 dress01 skirts01; do
  f="packs/${p}_cc0.zip"
  [ -f "$f" ] && { echo "have $p"; continue; }
  for host in files.makehumancommunity.org files2.makehumancommunity.org; do
    if curl -fsSL --retry 2 -o "$f.part" "https://$host/asset_packs/$p/${p}_cc0.zip"; then
      mv "$f.part" "$f"; echo "ok $p ($(du -h "$f" | cut -f1))"; break
    else
      rm -f "$f.part"; echo "fail $p @ $host"
    fi
  done
done

echo "=== [$(date)] ALL DONE"
ls -la packs
