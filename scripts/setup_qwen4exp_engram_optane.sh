#!/usr/bin/env bash
# Format the Intel Optane M10 as a dedicated engram (Qwen4-Exp PLE n-gram table)
# store and pack the table onto it.  Run as root:
#
#   sudo strata/scripts/setup_qwen4exp_engram_optane.sh [--yes]
#   strata/scripts/setup_qwen4exp_engram_optane.sh --check   # dry run, no root needed
#
# What it does:
#   1. finds the Optane by model string (MEMPEK1J...) - not by /dev name, which
#      can change between boots - and refuses if anything on it is mounted,
#      used as swap, or held by device-mapper;
#   2. wipes it, writes a GPT with one partition, and makes a lean ext4:
#      no root reserve, no journal, one inode per 4 MiB.  The table needs
#      28,800,138,240 of the device's 29,260,513,280 bytes, so a default
#      mkfs.ext4 (5 % reserve + inode tables) would not fit it;
#   3. mounts it at $MOUNT (noatime) and gives it to $OWNER;
#   4. as $OWNER, packs the table into $MOUNT/qwen4exp-ple/ple_rows.bin
#      (row-interleaved: 80 payload + 10 scale bytes per row) and verifies a
#      random sample of rows byte-for-byte against the checkpoint.
#
# Environment overrides: MOUNT, OWNER, MODEL, LABEL.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MOUNT="${MOUNT:-/mnt/engrams}"
OWNER="${OWNER:-${SUDO_USER:-callie}}"
MODEL="${MODEL:-$(cd "$HERE/../.." && pwd)/models/Qwen3.8-Flash-Next-FP4-Local}"
LABEL="${LABEL:-engrams}"
NEED_BYTES=28800138240
YES=0; CHECK=0
for a in "$@"; do
  case "$a" in --yes) YES=1 ;; --check) CHECK=1 ;; *) echo "usage: $0 [--yes|--check]" >&2; exit 2 ;; esac
done

die() { echo "error: $*" >&2; exit 1; }
(( CHECK )) || [[ $EUID -eq 0 ]] || die "run as root (sudo $0), or --check for a dry run"
[[ -f "$MODEL/model.safetensors.index.json" ]] || die "checkpoint not found at $MODEL (set MODEL=)"
id "$OWNER" >/dev/null 2>&1 || die "user $OWNER does not exist (set OWNER=)"

# --- tools (NixOS keeps mkfs.ext4 out of the default PATH) --------------------
MKFS="$(command -v mkfs.ext4 || true)"
if [[ -z "$MKFS" ]]; then
  for c in /nix/store/*-e2fsprogs-*-bin/bin/mkfs.ext4; do [[ -x "$c" ]] && MKFS="$c" && break; done
fi
[[ -n "$MKFS" ]] || die "mkfs.ext4 not found (nix-shell -p e2fsprogs, then rerun)"
PY="$(command -v python3 || true)"
if [[ -z "$PY" ]]; then
  for c in /nix/store/*-python3-3.1[1-9]*/bin/python3; do [[ -x "$c" ]] && PY="$c" && break; done
fi
[[ -n "$PY" ]] || die "python3 not found"
for t in sfdisk wipefs udevadm mount lsblk findmnt runuser; do
  command -v "$t" >/dev/null || die "$t not found"
done

# --- find the Optane ------------------------------------------------------------
DEV=""
for b in /sys/block/nvme*n1; do
  [[ -e "$b/device/model" ]] || continue
  if grep -q "MEMPEK1J" "$b/device/model"; then
    [[ -n "$DEV" ]] && die "more than one Optane M10 found; set it up by hand"
    DEV="/dev/$(basename "$b")"
  fi
done
[[ -n "$DEV" ]] || die "no Intel Optane M10 (MEMPEK1J*) found"
NAME="$(basename "$DEV")"
SIZE="$(lsblk -bdno SIZE "$DEV")"
(( SIZE > NEED_BYTES + 64*1024*1024 )) || die "$DEV is only $SIZE bytes; the table needs $NEED_BYTES"

# --- refuse if anything on it is in use -----------------------------------------
while read -r part; do
  p="/dev/$part"
  if findmnt -rno TARGET -S "$p" >/dev/null 2>&1; then die "$p is mounted at $(findmnt -rno TARGET -S "$p")"; fi
  if grep -q "^$p " /proc/swaps; then die "$p is active swap"; fi
  if [[ -n "$(ls -A "/sys/class/block/$part/holders" 2>/dev/null)" ]]; then die "$p is held by device-mapper/LUKS"; fi
done < <(lsblk -lno NAME "$DEV")
# never the device that holds / or /boot
for m in / /boot; do
  src="$(findmnt -rno SOURCE "$m" || true)"; src="${src%%[*}"   # btrfs: /dev/x[/subvol]
  [[ -n "$src" ]] && lsblk -slno NAME "$src" 2>/dev/null | grep -qx "$NAME" && die "$DEV backs $m"
done

echo "About to ERASE this device:"
lsblk -o NAME,SIZE,MODEL,FSTYPE,LABEL,MOUNTPOINT "$DEV"
echo "Then: GPT + one ext4 partition labelled '$LABEL', mounted at $MOUNT, owned by $OWNER,"
echo "and the engram table packed from $MODEL"
if (( CHECK )); then
  echo "(--check: all safety checks passed; nothing was changed)"; exit 0
fi
if (( ! YES )); then
  read -r -p "Type the device name ($NAME) to continue: " ans
  [[ "$ans" == "$NAME" ]] || die "aborted"
fi

# --- partition + filesystem -----------------------------------------------------
wipefs -a "$DEV"
printf 'label: gpt\nstart=2048, type=0FC63DAF-8483-4772-8E79-3D69D8477DE4, name=%s\n' "$LABEL" | sfdisk --quiet "$DEV"
udevadm settle
PART="$(lsblk -lnpo NAME,TYPE "$DEV" | awk '$2=="part"{print $1; exit}')"
[[ -b "$PART" ]] || die "partition did not appear"
"$MKFS" -F -q -L "$LABEL" -m 0 -T largefile4 -O ^has_journal \
  -E lazy_itable_init=0 "$PART"

mkdir -p "$MOUNT"
mount -o noatime "$PART" "$MOUNT"
chown "$OWNER": "$MOUNT"
df -B1 "$MOUNT"

# --- pack -----------------------------------------------------------------------
runuser -u "$OWNER" -- "$PY" "$HERE/pack_qwen4exp_engrams.py" "$MODEL" "$MOUNT/qwen4exp-ple"

cat <<EOF

Done. The table is at $MOUNT/qwen4exp-ple/ple_rows.bin.

This mount does not survive a reboot.  To make it permanent, add to your NixOS
configuration and rebuild:

  fileSystems."$MOUNT" = {
    device = "/dev/disk/by-label/$LABEL";
    fsType = "ext4";
    options = [ "noatime" "nofail" ];
  };
EOF
