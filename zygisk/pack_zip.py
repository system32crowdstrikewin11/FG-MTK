import os
import zipfile

root = "build_ci/zygisk_mod"
out = "build_ci/fgmtk-zygisk-arm64.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
    for dp, _, files in os.walk(root):
        for fn in sorted(files):
            full = os.path.join(dp, fn)
            rel = os.path.relpath(full, root)
            zi = zipfile.ZipInfo(rel)
            mode = 0o755 if (fn.endswith(".sh") or fn in ("update-binary", "fgmtkd")) else 0o644
            zi.external_attr = mode << 16
            with open(full, "rb") as f:
                zf.writestr(zi, f.read(), compress_type=zipfile.ZIP_DEFLATED)
print(f"Packaged {out}")

with zipfile.ZipFile(out, "r") as zf:
    bad = zf.testzip()
    assert bad is None, f"Corrupt entry in {out}: {bad}"
print(f"Verified {out} OK")
