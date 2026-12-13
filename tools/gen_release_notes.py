#!/usr/bin/env python3
import argparse
import os
import re
import subprocess
import sys


def git(*args):
    res = subprocess.run(["git", *args], capture_output=True, text=True)
    return res.returncode, res.stdout.strip()


def find_prev_tag(tag):
    rc, _ = git("rev-parse", "-q", "--verify", f"refs/tags/{tag}")
    ref = f"{tag}^" if rc == 0 else "HEAD"
    rc, prev = git("describe", "--tags", "--abbrev=0", "--match", "v*", ref)
    if rc == 0 and prev and prev != tag:
        return prev
    rc, all_tags = git("tag", "--sort=-v:refname", "-l", "v*")
    if rc == 0:
        for t in all_tags.splitlines():
            if t and t != tag:
                return t
    return ""


def parse_commits(prev_tag, tag):
    rc, _ = git("rev-parse", "-q", "--verify", f"refs/tags/{tag}")
    end_ref = tag if rc == 0 else "HEAD"
    rng = f"{prev_tag}..{end_ref}" if prev_tag else end_ref
    rc, out = git("log", "--no-merges", "--format=%s", rng)
    if rc != 0 or not out:
        return [], [], []

    whats_new, whats_fixed, other = [], [], []
    conv_re = re.compile(r"^([a-zA-Z]+)(?:\(([^)]+)\))?(!)?:\s*(.+)$")
    skip_types = {"chore", "ci", "docs", "style", "test", "build"}

    for line in out.splitlines():
        subj = line.strip()
        if not subj:
            continue
        m = conv_re.match(subj)
        if m:
            ctype = m.group(1).lower()
            scope = m.group(2)
            desc = m.group(4).strip()
            if ctype in skip_types:
                continue
            desc = desc[0].upper() + desc[1:] if desc else desc
            bullet = f"- **{scope}:** {desc}" if scope else f"- {desc}"
            if ctype in ("feat", "perf"):
                whats_new.append(bullet)
            elif ctype == "fix":
                whats_fixed.append(bullet)
            else:
                other.append(bullet)
        else:
            other.append(f"- {subj}")

    return whats_new, whats_fixed, other


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--apk", required=True)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "system32crowdstrikewin11/FG-MTK"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    prev_tag = find_prev_tag(args.tag)
    sections = []

    # Optional manual override: release-notes/<tag>.md
    override_path = os.path.join("release-notes", f"{args.tag}.md")
    if os.path.isfile(override_path):
        sections.append(open(override_path).read().strip())
    else:
        whats_new, whats_fixed, other = parse_commits(prev_tag, args.tag)
        if whats_new:
            sections.append("### What's New\n" + "\n".join(whats_new))
        if whats_fixed:
            sections.append("### What's Fixed\n" + "\n".join(whats_fixed))
        if other:
            sections.append("### Other Changes\n" + "\n".join(other))

    sections.append(
        "### Assets\n"
        f"- **Companion App:** `{args.apk}` (Signed, R8-optimized, Java 11 bytecode, Android 16 / SDK 36)\n"
        f"- **ReZygisk Module:** `{args.zip}` (Includes `fgmtkd`, NPU model, and `libVkLayer_FGMTK_fsr3.so`)\n"
        "- **Checksums:** `SHA256SUMS.txt`"
    )

    sections.append(
        "### Install\n"
        f"1. Flash `{args.zip}` in **KernelSU Next** or **Magisk** (with **ReZygisk** active) and reboot.\n"
        f"2. Install `{args.apk}`, grant root and overlay permissions, enable your target games, and tap **Save & Apply**."
    )

    if prev_tag:
        sections.append(
            f"**Full Changelog**: https://github.com/{args.repo}/compare/{prev_tag}...{args.tag}"
        )

    body = "\n\n".join(sections) + "\n"
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    open(args.out, "w").write(body)


if __name__ == "__main__":
    main()
