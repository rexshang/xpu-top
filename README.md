# xpu-top

An `htop`-style live monitor for Intel Arc GPUs on Linux. Power, utilization,
temperatures, clocks, throttle reasons, fan and VRAM — with optional per-process
attribution and the provenance of every number on screen.

```
xpu-top                # GPU panels only (default)
xpu-top --processes    # include per-process attribution
xpu-top --watch        # streaming blocks, safe in pipes and small panes
xpu-top --once         # one plain-text snapshot, exit code carries the verdict
xpu-top --once --json  # machine-readable
```

## Install

```sh
./xpu-top --install        # symlinks ~/.local/bin/xpu-top at this file
```

Stdlib-only Python ≥ 3.11. No pip packages, no venv.

## Process visibility and privilege

Process rows and process JSON are hidden by default. Use `--processes` to opt in.
`--all-procs` remains the default for process visibility: an unprivileged run
re-execs itself through `sudo -n`, so when process rows are enabled, root-owned
vLLM engines appear next to your own. `--no-all-procs` disables that re-exec.

| | unprivileged, no passwordless sudo | root, or after the re-exec |
|---|---|---|
| utilization | derived from GT C6 idle residency, tagged `[util: c6-derived]` | per-engine from the xe PMU, tagged `[util: pmu]` |
| process rows | hidden unless `--processes`; then your own only | hidden unless `--processes`; then all, including root-owned engines |

- To show only your own processes: `xpu-top --no-all-procs --processes`.
- To show every process: `xpu-top --processes --all-procs`.
- If `sudo -n` cannot run without a password the re-exec is skipped and you get
  your own processes only, quietly. Process rows still require `--processes`.
  Pass `--all-procs` explicitly if you want a warning when that happens.
- `--no-all-procs` never invokes `sudo` at all.
- Where you have `NOPASSWD` sudo this means a plain `xpu-top` runs as root, even
  though process rows are hidden. Use `--no-all-procs` if you would rather it did not.

Note that `sudo`'s `secure_path` usually omits `~/.local/bin`:

```sh
sudo ~/.local/bin/xpu-top --processes        # or
sudo -n python3 ./xpu-top --processes
```

## Keys

| key | action |
|---|---|
| `q` | quit |
| `p` | pause sampling |
| `s` | cycle card order (index → power → util → temp → share) |
| `T` | theme |
| `+` / `-` | interval (0.2 s … 10 s) |
| `1` / `2` / `0` | pin a card / unpin |
| `r` | reset peak-hold markers |
| `w` | drop to watch mode |
| `j` | save the last snapshot as `~/.local/state/xpu-top/snapshot-*.json` |

Keys and resizes redraw immediately but never take an extra sample. The first
frame shows `—` for rates until one interval has passed.

### Card order

By default the panels are sorted by card index — GPU0 above GPU1 — which is the
same order `--watch`, `--once`, `--json` and `--csv` print, so a card never
moves between rows and the two modes agree.

`s` re-ranks the panels by power, util, temp or the visible clients' share, and
the footer shows which one is live (`s sort:power`). Every ranking falls back to
card index, and a card whose sensor has no reading sorts below one that does —
so equal wattages never flip the layout between frames, and a genuine `0.0 W`
idle card still outranks a silent sensor. `--sort KEY` sets it at startup
(`index|power|util|temp|share`).

## Flags

`--watch` `--once` `--json` `--csv` `--interval SEC` `--no-color` `--ascii`
`--processes` / `--no-processes` (default: process rows hidden)
`--all-procs` / `--no-all-procs` (all-procs is the default)
`--selftest` `--install` `--log PATH` `--history N`
`--sparkline` / `--no-sparkline` (default off)
`--sort KEY` (`index|power|util|temp|share`, default `index`)
`--version` `--help`

Exit codes: `0` ok · `1` no Intel GPU / bad invocation · `2` a sensor at or above
its `_crit` · `3` a sensor at or above `_emergency`. Stopping the TUI or `--watch`
with `q`, Ctrl-C or SIGTERM exits with the verdict at that moment.

## Reading the display

**Bars are scaled to the driver's own limits, not to what this card happens to do.**

- power bar → PL1 cap (230 W), with PL2 (460 W) printed alongside
- temperature bar → that sensor's `_crit` (package 100 °C, VRAM 105 °C); green below
  70 % of crit, yellow to 85 %, red above, with a tick at `_emergency`
- the faint `°` marker on the package bar is `temp2_max` — Intel's stated 60 °C
  package maximum. It is an advisory, never an alarm.
- utilization bars → 100 %
- fan bar → session peak, labelled `pk N RPM`: the driver exposes no fan
  maximum, so this is a peak-hold (reset with `r`), never a hardware limit

So 60 °C on a 100 °C limit reads green, which is the point: the question is never
"what number is it" but "how much of the allowance has the card spent".

Two labels are load-bearing:

- `[util: pmu]` vs `[util: c6-derived]` — where utilization came from
- `Σ visible clients` — the VRAM *used* figure is the sum over DRM clients this
  process can see. Unprivileged that is a lower bound, and it is labelled as such
  rather than quietly wrong. When `--processes` is enabled, the header bar and
  the process rows read the same number, so they cannot disagree.

Anything unreadable is `—` with a reason, never `0`. `degraded:` lines name what
is missing and why (e.g. `pmu(EACCES)` when the PMU needs root).

The `vram` temperature (and the `vram ch` range) can sit unchanged for many
seconds while `pkg`/`mctrl`/`pcie` move: on this driver the VRAM sensors only
refresh occasionally in sysfs, and xpu-top reports what sysfs holds. When a
refresh lands, `vram` equals the hottest channel.

## Threshold events

Crossings are appended to `~/.local/state/xpu-top/events.log` as JSONL
(`wall`, `card`, `sensor`, `level`, `value`, `limit`), a sticky banner holds the
condition until it recovers, and every step down (emergency → crit → normal)
uses a 5 °C hysteresis band so a value sitting on a limit does not flap the log.
A sensor that becomes unreadable keeps its current level.

Under `sudo` the default log still goes to the invoking user's home and is
written as that user. An explicit `--log PATH` is written as root.

## Cost

The monitor is built to be invisible:

```sh
sudo ./xpu-top --selftest          # cost, RSS, source availability, non-perturbation
```

Measured on this box (two Arc Pro B70, one vLLM engine per card): **~8 ms/tick at
the default 1 s interval, 0.78 % of one core, 23 MiB RSS**, and GPU power
monitor-on vs monitor-off differing by ~1 W (inside the run-to-run noise of a
100 W card).

Getting there was mostly about not re-reading things that cannot change: firmware
thresholds and labels are read once per card, VRAM channel sensors are swept every
tenth tick, `/proc` discovery only scans pids it has not seen, and process
sampling (also used for VRAM) is refreshed round-robin — because a single xe `fdinfo` read costs ~450 µs of
driver-side per-client accounting. See `notes/hardware-facts.md` for the measured
per-operation costs.

The sampling loop never opens a `/dev/dri` node and never calls Level Zero or
sysman. `xpu-smi` runs once at startup for the VRAM total.

The xe driver keeps the GPU out of C6 idle for as long as a PMU engine counter
is open. xpu-top therefore opens the counters only for the instant of each
sample and reads the driver's cumulative totals from the
`xe:xe_guc_engine_activity` tracepoint. If that tracepoint is unavailable (no
tracefs access, or SR-IOV VFs enabled), the counters stay open and `--selftest`
says so.

## Tests

```sh
python3 test_xpu-top.py -v
```

Unit tests against fake sysfs and `/proc` trees, a fake `perf_event_open`, and
golden rendering output (166 tests; ~22 s).

Layout: at ≥100 columns the power/utilisation gauges sit side by side with the
temperature column, separated by `│` (so a sparkline can never read as a
temperature bar); below that the panels stack. Gauge sparklines are off by
default (`--sparkline` turns them on); when on they are right-aligned and
scaled to a stable maximum (PL1 for power, 100% for utilisation), so they do
not creep or exaggerate noise. `test_partial_visibility_is_labelled_not_hidden` chmods a
fake proc directory to `000`, so run the suite as your normal user rather than root.