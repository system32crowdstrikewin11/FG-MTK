ui_print "- Installing FG-MTK ReZygisk Vulkan Layer Loader"
mkdir -p /data/adb/fgmtk
if [ ! -f /data/adb/fgmtk/targets.conf ]; then
  cat <<'CFG' > /data/adb/fgmtk/targets.conf
# Format: <package_name> enabled=1 preset=60to120 present=fifo backend=gpu sharpen=0.25 split=0
# git.artdeell.mojo enabled=1 preset=60to120 present=fifo backend=gpu sharpen=0.25 split=0
CFG
  chmod 0644 /data/adb/fgmtk/targets.conf
fi
set_perm_recursive "$MODPATH/system/lib64/fgmtk" 0 0 0755 0644 u:object_r:system_lib_file:s0
ui_print "- Config path: /data/adb/fgmtk/targets.conf"
