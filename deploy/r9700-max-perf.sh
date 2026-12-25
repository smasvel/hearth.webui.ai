#!/usr/bin/env bash
# Set AMD Radeon AI PRO R9700 (PCI ID 0x7551) to max 300W power cap and COMPUTE profile.
set -euo pipefail

for card in /sys/class/drm/card[0-9]; do
  dev="$card/device"
  [ -f "$dev/device" ] || continue
  did="$(cat "$dev/device")"
  if [ "$did" = "0x7551" ]; then
    # Raise power cap to max (300W)
    for hw in "$dev"/hwmon/hwmon*; do
      if [ -r "$hw/power1_cap_max" ] && [ -w "$hw/power1_cap" ]; then
        cat "$hw/power1_cap_max" > "$hw/power1_cap"
      fi
    done
    # Switch to manual DPM + COMPUTE (5) power profile
    if [ -w "$dev/power_dpm_force_performance_level" ]; then
      echo manual > "$dev/power_dpm_force_performance_level"
    fi
    if [ -w "$dev/pp_power_profile_mode" ]; then
      echo 5 > "$dev/pp_power_profile_mode"
    fi
    echo "Applied max performance (300W + COMPUTE) to $card ($did)"
  fi
done
