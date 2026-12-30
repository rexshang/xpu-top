# Hardware facts — Intel Arc Pro B70 on ml-ds5

Measured/verified 2026-10-04 against the real cards. Consult this before touching a sysfs path.

## Cards

| | |
|---|---|
| GPU0 | `0000:05:00.0`, hwmon3, container `b70-sm1-card0` → `127.0.0.1:8001`, `ZE_AFFINITY_MASK=0` |
| GPU1 | `0000:09:00.0`, hwmon2, container `b70-sm1-card1` → `127.0.0.1:8002` |
| Spec | 32 GiB, PL1 230 W, PL2 460 W, 16 VRAM channels, tile0/gt0 |
| Driver | `xe`, kernel 7.0.14 (hand-built, final 7.0 patch; Ubuntu 26.04's 7.0.0-56 is the distro line) |

The two cards do **not** share an upstream bridge: `xe` logs "cannot be used for
peer-to-peer DMA" for every transfer between them. Unrelated to thermals.

## hwmon attributes (`/sys/class/drm/card<N>/device/hwmon/hwmon*`)

| file | meaning |
|---|---|
| `temp2_input` + `_label` = `pkg` | package; `_crit` 100 °C, `_emergency` 125 °C, **`temp2_max` = 60 °C advisory** |
| `temp3_*` = `vram` | crit 105 °C, emergency 120 °C |
| `temp4_*` = `mctrl` | memory controller; crit 100 °C, emergency 125 °C |
| `temp5_*` = `pcie` | crit 100 °C, emergency 125 °C |
| `temp6..21_*` = `vram_ch_0..15` | crit 105 °C, emergency 120 °C |
| `energy1_input` | card-domain energy, µJ (monotonic) |
| `power1_cap` / `power1_crit` | PL1 230 W / PL2 460 W |
| `fan1_input` | RPM |

Only `temp2_max` exists; `tempN_max` for N≠2 does not (probing it costs a failed open per tick).

## Clocks and throttle

`device/tile0/gt0/freq0/`: `act_freq`, `cur_freq`, `min_freq`, `max_freq`, `rpn_freq`,
`rp0_freq`, `power_profile`; `freq0/throttle/reasons` plus per-reason flags
(`reason_pl1`, `pl2`, `pl4`, `thermal`, `prochot`, `ratl`, `vr_tdc`, `vr_thermalert`).

Three measured anomalies to remember:
- **`act_freq` reads 0** on this driver even under load.
- **`cur_freq` pins to `rpn`** (400 MHz) under load, so it is the *requested* floor, not
  the running clock.
- **VRAM sensors (`temp3` + `temp6..21`) refresh only occasionally at driver level.** Measured 2026-12-28: over 180 s, `temp3` stayed at 80 °C (card0) / 68 °C (card1) and all 16 channels were unchanged (one channel blip), while `temp2`/`temp4`/`temp5` moved every few seconds. Fresh opens, retained fds and 20 ms burst-polling all returned the identical frozen values, and `xpu-smi` reported the same stale memory temperature — so xpu-top is faithfully showing what sysfs holds; it reads `temp3` every tick. When the driver does refresh, `temp3` equals the hottest channel. Expect `vram` to sit at a stale, often hotter value for many seconds while pkg/mctrl/pcie fall live; that is not a monitor bug.

`device/tile0/gt0/gtidle/gt0/idle_residency_ms` + `idle_status` (`gt-c6`) is the
unprivileged utilization fallback: `100 − Δidle_ms/Δt`.

## xe PMU

`/sys/bus/event_source/devices/xe_0000_{05,09}_00.0`, `type=36`, **cpumask = CPU 0**.

| event | id |
|---|---|
| `gt-c6-residency` | 0x01 |
| `engine-active-ticks` | 0x02 |
| `engine-total-ticks` | 0x03 |
| `gt-actual-frequency` | 0x04 |
| `gt-requested-frequency` | 0x05 |

Config layout: `event` bits 0–11, `engine_instance` 12–19, `engine_class` 20–27,
`function` 44–59, `gt` 60–63 → `event | (instance << 12) | (class << 20)`.

Valid `(engine_class, instance)`: **(0,0) rcs0, (1,0) bcs0, (4,0) ccs0** (UAPI
`DRM_XE_ENGINE_CLASS_*`; an earlier note had ccs and bcs swapped); every other
combination on gt0 returns `ENOENT`. `engine-total-ticks` advances at ≈19.2 M/s.
`perf_event_open` needs the **full 144-byte `perf_event_attr`** and root
(`perf_event_paranoid=4`). Under a vLLM request, ccs0 and bcs0 read 100 % busy while
rcs0 stays at 0.

An open engine event holds `xe_force_wake_get(XE_FW_GT)` and a runtime-PM
reference (`xe_pmu.c`), so C6 residency stops advancing. Perf counts start at 0
on open, but the `xe:xe_guc_engine_activity` tracepoint carries the cumulative
`active + total` and `quanta`. Sampling all three engines that way costs ≈0.8 ms
per card.

## Per-process accounting (`/proc/<pid>/fdinfo/<fd>`)

`drm-driver`, `drm-client-id`, `drm-pdev`, `drm-total/-resident-vram0`, `drm-*-gtt`,
`drm-cycles-{rcs,ccs,bcs,vcs}`, `drm-total-cycles-*`.

One process can hold several `/dev/dri` fds for the same `drm-client-id` — count
memory **once per client id**, or the process panel and the header bar disagree.

## Cost floors (why the sampler looks the way it does)

| operation | cost |
|---|---|
| hwmon/sysfs attribute read (retained fd + stat) | ~14–40 µs |
| `/proc/<pid>/fdinfo` read | **~450 µs** (driver-side per-client accounting; same for open or reused fd) |
| `os.listdir("/proc")` | ~215 µs |
| full readlink sweep of all pids/fds | ~50 ms |
| VRAM channel sweep (16 sensors) | ~0.7 ms |

Available in sysfs: nothing. **No** `gpu_busy_percent`, **no** `mem_info_vram_used`,
**no** VRAM total. `xpu-smi` reports `utilization.* = N/A` on this driver, so it is
only useful at startup, for the VRAM total.
