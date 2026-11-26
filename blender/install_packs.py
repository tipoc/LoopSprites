"""Install MPFB asset packs (zip) into MPFB's user data dir — same as the
"Load pack from zip file" button, but headless.

blender -b --python blender/install_packs.py -- <dir with *.zip>
"""
import glob
import os
import sys
import zipfile

from bl_ext.user_default.mpfb.services import AssetService, LocationService

pack_dir = sys.argv[sys.argv.index("--") + 1]
data_dir = LocationService.get_user_data()
print("MPFB user data:", data_dir)

for zp in sorted(glob.glob(os.path.join(pack_dir, "*.zip"))):
    check = AssetService.check_asset_pack_zip(zp)
    if check is None:
        with zipfile.ZipFile(zp) as z:
            z.extractall(data_dir)
        print("installed", os.path.basename(zp))
    else:
        err = AssetService.fix_and_extract_asset_pack_zip(zp, data_dir)
        print("fixed+installed" if err is None else f"FAILED ({err})", os.path.basename(zp))

AssetService.update_all_asset_lists()
for sub in sorted(os.listdir(data_dir)):
    p = os.path.join(data_dir, sub)
    if os.path.isdir(p):
        print(f"  {sub}: {len(os.listdir(p))}")
