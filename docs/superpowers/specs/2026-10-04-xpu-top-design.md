# xpu-top — design spec

**Date:** 2026-10-04
**Status:** approved in chat, awaiting written-spec review
**Author:** pi (superpowers:brainstorming, with rshang)
**Project root:** `~/prj/xpu-top/`

## 1. Problem and intent

There is no good always-on viewer for Intel Arc Pro B70 GPUs on this machine. `xpu-smi watch`
exists but is unusable in practice: utilization fields come back `N/A` on this driver/box, and
each invocation costs 0.3–1 s, so it cannot sustain a short refresh loop. `nvidia-smi`-style tools
do not apply (xe, not nvidia). The existing `~/prj/local-computer/gpu_temps.py` prints a static
temperature snapshot and nothing else.

The motivating incident: a card was believed to be "running so hot", and the available tools could
not answer why. They could not show power, utilization, throttle reasons, fan state, VRAM, or which
process was responsible.

**Success criteria**

- A single command, `xpu-top`, gives a truthful live view of every Intel GPU on the box: power,
  utilization, temperatures, clocks, throttle reasons, fan, VRAM, and per-process attribution.
- Every number carries its provenance (`[util: pmu]` vs `[util: c6-derived]`, `Σ visible clients`),
  and anything unavailable is an explicit `—` with a reason — never a fabricated `0`.
- The monitor is provably cheap: < 0.05 % of one core, < 25 MiB RSS, and **zero** GPU bandwidth or
  VRAM footprint. `--selftest` proves non-perturbation by comparing GPU energy with the monitor on
  and off.
- Threshold crossings are recorded even when nobody is looking: append-only event log, sticky
  banner, nonzero exit codes for scripted use.
- Works unprivileged; gains fidelity (per-engine utilization, all processes) when run as root or via
  a passwordless `sudo -n` re-exec.

**Out of scope (v1):** alert transports (email/webhook), CSV (rider on `JsonRenderer`, add later),
per-tile breakdown (single-tile B70 today; `GpuSample` carries `tile` so it is additive), opening DRM
render nodes, Level Zero or sysman calls in the sampling loop.

## 2. Environment facts (verified on this machine, 2026-10-04)

Hardware and layout:

- Dell Precision T7910, Ubuntu 26.04, kernel 7.0.0, Python 3.14.4, hostname `ml-ds5`.
- 2 × Intel Arc Pro B70 (32 GiB, 230 W cap): `0000:05:00.0` and `0000:09:00.0`.
- Containers: `b70-sm1-card0` → `127.0.0.1:8001` → `ZE_AFFINITY_MASK=0` → `05:00.0`;
  `b70-sm1-card1` → `8002` → `09:00.0`. (No vLLM assumptions in the tool itself; this is only why
  the process panel is useful here.)

Data sources, all verified:

| source | detail |
|---|---|
| hwmon | `device/hwmon/hwmon*/temp{2,3,4,5}_input` = pkg/vram/mctrl/pcie; `temp[6-21]` = 16 vram channels; each has `_label`, `_crit`, `_emergency`; `fan1_input`; `energy1_input` (card domain), `energy2_input` (package); `power1_cap` = 230 W (PL1), `power1_crit` = 460 W (PL2) |
| thresholds | pkg crit 100 °C / emergency 125 °C, `temp2_max` 60 °C; vram + channels crit 105 °C / emergency 120 °C; mctrl & pcie crit 100 °C / 120–125 °C |
| clocks | `device/tile0/gt0/freq0/{act_freq,cur_freq,min_freq,max_freq,rp0_freq,rpn_freq,rpe_freq,rpa_freq,power_profile}`; note `act_freq` reads 0 on this box and `cur_freq` pins to `rpn` (400) under load |
| throttle | `device/tile0/gt0/freq0/throttle/reasons` plus per-reason flags: `reason_pl1`, `pl2`, `pl4`, `thermal`, `prochot`, `ratl`, `vr_tdc`, `vr_thermalert`, plus `status` |
| idle | `device/tile0/gt0/gtidle/gt0/idle_residency_ms` + `idle_status` (gt-c6) |
| PMU | `/sys/bus/event_source/devices/xe_0000_{05,09}_00.0`, `type=36`, **cpumask = CPU 0 only**. Events: `engine-active-ticks` = 0x02, `engine-total-ticks` = 0x03, `gt-actual-frequency` = 0x04, `gt-c6-residency` = 0x01, `gt-requested-frequency` = 0x05. Config layout: `event` bits 0–11, `engine_instance` 12–19, `engine_class` 20–27, `function` 44–59, `gt` 60–63. Valid (class, instance) pairs observed: **(0,0) = rcs0, (1,0) = ccs0, (4,0) = bcs0**; others return ENOENT. `total-ticks` rate ≈ 19.2 M/s. Verified: ccs0/bcs0 reach 100 % busy during a vLLM request while rcs0 stays 0. |
| fdinfo | `/proc/<pid>/fdinfo/<fd>` exposes `drm-driver`, `drm-client-id`, `drm-pdev`, `drm-total/resident/active-vram0` (≈ 29 GiB for the vLLM engine, matching `xpu-smi`'s 29 856 MiB), `drm-*-gtt`, `drm-cycles-{rcs,ccs,bcs,vcs}`, `drm-total-cycles-*` |
| unavailable | no `gpu_busy_percent`, no `mem_info_vram_used`, no VRAM total in sysfs, no PMU `gpu-util` aggregate, `xpu-smi` reports `utilization.* = N/A` |
| privileges | `perf_event_paranoid=4` → PMU needs root (`sudo -n` works passwordless here). `perf_event_open` **requires the full 144-byte `perf_event_attr`**; a truncated 112-byte struct fails. |

Measured cost of candidate implementations (Python 3.14, 369 processes, 2 cards):

| approach | cost/tick | % of one core @1 s |
|---|---|---|
| naive: read every `fdinfo` of every process (as root) | 33.3 ms | 3.3 % |
| full sysfs sweep (144 attributes) | 7.5 ms | 0.75 % |
| `readlink` sweep of all fds to find DRM clients | 4.9 ms | 0.5 % |
| `open`+read+close one sysfs attribute | ~40 µs | — |
| persistent fd + `os.read`, 6 hot attributes | 6 µs | 0.001 % |
| `os.listdir("/proc")` | 213 µs | 0.02 % |
| `os.pread` on sysfs attribute | fails (EAGAIN) | use `os.read` on a retained fd |

## 3. Architecture

One process, one loop, strictly layered; no layer knows about rendering.

```
sysfs (hwmon, tile0/gt0, throttle) ─┐
xe PMU (perf_event_open, optional) ──┼─> Sampler ─> Snapshot ─> renderers
/proc/*/fdinfo drm-* ─────────────────┘              (tui / watch / json / once)
ThresholdWatcher ──> EventLog (append-only JSONL) + sticky banner state
SelfCost (getrusage) ──> footer + --selftest accounting
```

- **Sampler** ticks at `--interval` (default 1.0 s, range 0.2–10 s) and emits an immutable
  `Snapshot`: per `GpuSample` — power watts + cap, utilization (`Optional[float]` + `UtilSource`),
  temps `{sensor: (celsius, crit, emergency)}`, clocks `{act, req, min, max, rpn, rp0}`, throttle
  reasons, fan RPM, VRAM `{used, total, provenance}`, C6 idle %, `tile` index; per `ProcSample` —
  pid, user, command, vram bytes, per-engine percent, card share. Top level: `degraded: list[str]`.
- **Rates come only from deltas**: `watts = Δenergy/Δt`, `util% = 100·Δactive/Δtotal`,
  `proc engine% = 100·Δcycles/Δtotal-cycles`. First tick yields `None` → rendered `—`.
- **One reader, one truth**: the VRAM *used* figure **is** the sum over fdinfo clients, so the
  header bar and the process rows cannot disagree. VRAM *total* is resolved once at startup
  (`xpu-smi`, cached under `~/.local/state/xpu-top/`) and is static.
- **Renderers are pure**: `(Snapshot, TerminalSize) -> str`. They never touch sysfs, never sleep,
  never log. `--once` is therefore script-safe and the TUI is testable.
- `ThresholdWatcher` is a pure function of consecutive snapshots, so `--once`, `--json` and the TUI
  agree on exit codes by construction.
- Nothing is cached across restarts except VRAM totals and the resolved card list.

## 4. Components

All in one executable file, top to bottom:

```
main()            CLI parsing, mode dispatch, signal handling
 ├ TuiRenderer   alternate screen, raw stdin, SIGWINCH resize, key loop
 ├ WatchRenderer streaming block printer (pipe/small-pane safe)
 └ JsonRenderer  --once/--json/--csv: Snapshot → stdout; exit code from watcher

Sampler           tick loop; owns caches (fds, dri-client list, previous counters)
 ├ SysfsSource    card discovery, persistent fds, per-tick attribute read
 ├ PmuSource      optional perf_event_open via ctypes; silent disable on EPERM/ENOENT
 └ FdinfoSource   cached (pid,fd) DRM clients → per-proc VRAM + engine cycles

Snapshot          frozen dataclasses: Snapshot, GpuSample, ProcSample, Temp
RateMeter         Δvalue/Δt from (prev, now, t) — the only place rates are computed
ThresholdWatcher  consecutive snapshots → events → EventLog writes + sticky banner
EventLog          append-only JSONL at ~/.local/state/xpu-top/events.log
SelfCost          getrusage → footer + --selftest accounting
```

Narrow, independently testable interfaces:

- `SysfsSource(root: Path) -> GpuSample` — all sysfs access through one injectable root, so tests
  build a fake tree in a tmpdir. Testable without root.
- `RateMeter.update(value, t) -> float | None` — `None` until a baseline exists.
- `PmuSource` exposes `.available: bool` and `.reason: str`; never raises into the sampler.
- `FdinfoSource.scan(force=False) -> list[ProcSample]` — cache amortization lives here.
- `ThresholdWatcher.evaluate(snapshot) -> list[Event]` — pure.

## 5. Rendering

At 100 columns (mockup approved in chat):

```
 GPU0  Intel Arc Pro B70   0000:05:00.0   xe 9913356b   uptime 27h14m          [util: pmu]
 ┌ POWER ─────────────────────────┐ ┌ UTIL ──────────────────────────┐ ┌ TEMP ─────────────────────────┐
 │38.4 W  ▕████████░░░░░░░░░░▏  │ │ 7% ▕█░░░░░░░░░░░░░░░░░░░▏    │ │ pkg  43°C  ▕██░░░░░░░░░░░░▏ 100°C │
 │  /230 W PL1 · 460 W PL2        │ │ rcs0 0% ccs0  7% bcs0  0%      │ │ vram 44°C  ▕██░░░░░░░░░░░░▏ 105°C │
 │ ▁▂▃▂▁▂▁▂▃▂▁▂▂▁▂▁▁▂▁▂▁▂▁▂▁▂▁▂▁  │ │ ▁▁▁▁▁▁▂▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▂▁▂▁▁▁▂▁▁▁▁  │ │ mctrl 33°C pcie 44°C ch14 44°C  │
 └────────────────────────────────┘ └────────────────────────────────┘ └────────────────────────────────┘
 clocks act 2800 / req 2800 MHz (400–2800, rpn400)   fan 673 RPM   ⚠ sticky: none
 vram  ▕████████████████████████▏ 29.0/31.9 GiB  (Σ visible clients, unprivileged — may be low)
 throttle: reasons=none [pl1·pl2·pl4·thermal·prochot·ratl·vr_tdc·vr_thermalert all clear]
 VRAM CH36 36 38 38 40 40 42 42 44 44 40 40 44 44 40 40 °C   (ch0→ch15, min/max of last 60s)

 GPU1  Intel Arc Pro B70   0000:09:00.0   xe 9913356b   uptime 27h14m          [util: c6-derived]

 PROCESSES  (top 5 by GPU share; Σ visible clients only — run as root to see all)
   PID     USER    GPU VRAM-MiB   rcs%   ccs%   bcs%  card%  COMMAND
 141102 root     GPU0   29680.0    0.0   99.8   0.1    99.8  VLLM::EngineCore
 142620   root     GPU1   29680.0    0.0   99.7   0.1    99.7  VLLM::EngineCore

 ⚠ banner (sticky, persists until cleared): GPU1 vram 96°C → 105°C crit
 mon 0.28 ms/tick · RSS 17 MiB · 0.03 % cpu · log ~/.local/state/xpu-top/events.log
 q quit · p pause · s sort · T theme · +/- interval · 1/2 pin card · r reset peaks · w watch · j json
```

Widget rules:

- Bars scale to the driver's own limits, not observed maxima: power → PL1 cap, temperature → that
  sensor's `_crit`, with a red zone for the last 15 % before crit and a tick at `_emergency`.
- Peak-hold markers (`^`) show maxima since start or `r`, so transients survive a repaint.
- Colour by fraction of limit consumed, so 60 °C of a 100 °C limit reads green.
- Provenance is always printed: `[util: pmu]` vs `[util: c6-derived]`, `Σ visible clients`,
  `degraded: [...]` with machine-readable reasons.
- Exactly two sparkline scales (power, util) for legibility; per-sensor history comes from peak-hold
  markers plus the VRAM channel row.
- Width-adaptive: ≥100 cols 3-across gauges; 80–99 power+util then temps; <80 drops the channel row.
  `--no-color` and `--ascii` for dumb terminals and CI.
- TUI keys: `q` quit, `p` pause, `s` cycle sort, `T` theme, `+`/`-` interval, `1`/`2` pin card,
  `r` reset peaks, `w` watch mode, `j` json.

## 6. Packaging and invocation

- Implementation file: `~/prj/xpu-top/xpu-top`, **no extension**, `#!/usr/bin/env python3`,
  `chmod +x`, stdlib only, no dependencies, Python ≥ 3.11 (3.14 on this box).
- `--install` idempotently creates/refreshes `~/.local/bin/xpu-top` → symlink to the project file
  and verifies `~/.local/bin` is on `PATH`. It is the only install step.
- Root mode: `sudo xpu-top`, or the script re-execs itself through `sudo -n` when `--all-procs` is
  requested and it is not already root; if re-exec is impossible, it continues degraded with an
  in-band `degraded:` marker. Note `sudo`'s `secure_path` usually omits `~/.local/bin`, so
  `sudo ~/.local/bin/xpu-top` is the documented form.
- Modes: default full-screen TUI; `--watch` streaming; `--once` one snapshot and exit; `--json` /
  `--csv` machine-readable; `--interval`, `--no-color`, `--ascii`, `--all-procs`, `--selftest`.
- `--selftest`: N ticks, then report cost/tick, peak RSS, syscall tally, which sources were
  available, and GPU energy delta monitor-on vs monitor-off as the non-perturbation proof.
- The tool assumes nothing about vLLM; the container↔card mapping above is context only.

## 7. Overhead budget (hard requirement)

Target **< 500 µs/tick (< 0.05 % of one core at a 1 s interval)** and **< 25 MiB RSS**:

- Read only ~30 sysfs attributes per card per tick, through **persistent fds read with `os.read`**
  (`pread` fails on these attributes). No globbing per tick.
- fdinfo: cache DRM clients. Full `readlink` rescan only when `os.listdir("/proc")` shows an unseen
  pid (213 µs/tick) or every 10th tick as a safety net; steady state reads fdinfo only for the ~8
  `/dev/dri` fds whose `drm-pdev` matches a card.
- **Zero GPU bandwidth and zero VRAM**: never open `/dev/dri/renderD*`, never call Level Zero or
  sysman in the loop. The single `xpu-smi` call for VRAM total happens at startup and is cached.
- Fixed-size history ring (default 600 samples ≈ 10 min at 1 s).
- The monitor reports its own cost in the footer from `getrusage`, so overhead is never assumed.
- At `--interval 0.2` the budget becomes ≈ 0.25 % of a core — still invisible next to the two vLLM
  engine processes.

## 8. Error handling and degradation

Rule: a missing metric is always an explicit `—` with a reason, never `0`, never omitted.

| situation | behaviour |
|---|---|
| not root, PMU `EPERM` | util falls back to `100 − C6 idle residency %`; `[util: c6-derived]`; `degraded: pmu(EPERM)` |
| PMU `ENOENT` for an engine class | omit that engine row, keep the others |
| other users' `/dev/dri` fds unreadable | process table lists visible procs only, header says `root sees all` |
| VRAM total unknown | VRAM bar total shows `—`; used still shown as `Σ visible`; total resolution attempted once and cached |
| card disappears mid-run | panel becomes `GPU0 OFFLINE:<errno>` + sticky event; other cards unaffected |
| no Intel GPU present | one clear line, exit 1 |
| non-TTY stdout | auto-fallback to `--watch` rendering; `--json`/`--csv` unaffected |
| <40 cols or dumb TERM | `--ascii` fallback, no alt screen, no colour |
| event log unwritable | one stderr warning, monitoring continues |
| SIGINT/SIGTERM/SIGWINCH | terminal always restored (alt screen exit, cursor, termios) via `try/finally` + handlers |
| uncaught TUI exception | terminal restored, traceback printed, failing `Snapshot` dumped as JSON to stderr |
| clock adjustments | rates use `time.monotonic()` exclusively; wall clock only in log lines |

Every degradation lands in `Snapshot.degraded` with a machine-readable reason, which renderers show,
JSON emits, and `--selftest` asserts is non-empty in a degraded environment. Logging goes to stderr
only — the alt screen owns stdout.

## 9. Testing strategy

stdlib `unittest`; tests in `~/prj/xpu-top/test_xpu-top.py`, loading the executable via
`importlib.util.spec_from_file_location` (necessary because of the dash in the name). TDD per
component, red first.

- **Unit** — `RateMeter` (`None` on first tick, Δ/Δt correctness, no division by zero,
  monotonic-jump immunity); `ThresholdWatcher` (crit vs emergency vs recovery, hysteresis so a
  single blip does not spam the log, sticky banner clears correctly); rendering helpers (colour
  thresholds, width adaptivity at 120/100/80/60/40 cols, `--no-color`, `--ascii`) via snapshot
  comparison against fixed strings.
- **Fake-sysfs integration** — `SysfsSource` against a tmpdir tree mirroring the real layout, with
  fixtures copied from today's real values (pkg 43 °C, vram 44 °C, PL1 230 W, throttle flags,
  16 vram channels 36–48 °C). `FdinfoSource` against a fake `/proc` tree with two vLLM-shaped fdinfo
  blobs and known cycle deltas → known percentages, including an assertion that the expensive rescan
  does **not** run on non-forced ticks. `JsonRenderer` golden JSON; watcher → exit code golden.
- **Fake PMU** — `PmuSource` with an injected `perf_event_open` stub: busy% math, `ENOENT` engine
  skipping, `EPERM` → `available=False` with reason. No root, no hardware.
- **Live smoke (`--selftest`, opt-in)** — real cards, N ticks: cost/tick, peak RSS, `strace -c`
  tally, PMU `EPERM` fallback exercised, and GPU energy delta monitor-on vs monitor-off.

Non-goals: no assertions on exact ANSI escapes beyond `--no-color`/`--ascii` output; no timing
assertions in the default suite (the cost budget is asserted by `--selftest`); no mocking of
`os.read` beyond the fake tree. Coverage target: every module except the TUI key loop and
`--install`, which get manual verification.

## 10. Layout

```
~/prj/xpu-top/
├── xpu-top                       # the executable (single file, stdlib only)
├── test_xpu-top.py               # unittest suite
├── README.md                     # usage, key bindings, sudo notes
├── notes/
│   └── hardware-facts.md         # measured thresholds, PMU map, overhead numbers
└── docs/superpowers/specs/
    └── 2026-10-04-xpu-top-design.md
```

## 11. Open questions carried into implementation

- `act_freq` reads 0 and `cur_freq` pins to `rpn` under load on this driver; if PMU
  `gt-actual-frequency` proves usable it becomes the authoritative clock source (its raw values
  looked implausibly high, 3900–5850 for a 2800 MHz part, so unit handling must be verified before
  display).
- Card-to-container mapping is discovered by fdinfo `drm-pdev`, not by parsing vLLM configuration.
- Whether `temp2_max` = 60 °C should be surfaced as a soft advisory line; it is Intel's stated
  "package maximum temperature limit" and would answer "is this hot?" directly.