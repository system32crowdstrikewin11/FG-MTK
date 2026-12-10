ui_print "- Installing FG-MTK ReZygisk NPU Frame Gen Loader"
mkdir -p /data/adb/fgmtk /data/local/tmp/fgmtk_cache
chmod 0777 /data/local/tmp/fgmtk_cache 2>/dev/null || true
if [ ! -f /data/adb/fgmtk/targets.conf ]; then
  cat <<'CFG' > /data/adb/fgmtk/targets.conf
# Managed by FG-MTK Companion
# Format: <pkg|*> enabled=1 api=auto preset=60to120 present=fifo backend=npu sharpen=0.25 split=0 minfps=22 maxfps=105
CFG
  chmod 0644 /data/adb/fgmtk/targets.conf
fi
set_perm "$MODPATH/bin/fgmtkd" 0 0 0755
set_perm "$MODPATH/bin/ifnet_lite_480x270.fgbin" 0 0 0644
set_perm_recursive "$MODPATH/system/lib64/fgmtk" 0 0 0755 0644 u:object_r:system_lib_file:s0
ui_print "- Bundled MDLA 5.0 NPU daemon (fgmtkd) + IFNet model"
ui_print "- Config path: /data/adb/fgmtk/targets.conf"
