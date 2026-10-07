# Architecture Review: xpu-top Scalability & Reliability

Date: 2025-10-05
Status: Draft

## Current Architecture
- Stdlib-only Python ≥3.11
- Sampling loop reads sysfs/proc; no `/dev/dri` or Level Zero
- Per-tick cost ~8ms; 0.78% core; 23 MiB RSS
- Round-robin per-process refresh; `/proc` scan only unknown PIDs

## Scalability Observations
- Per-process `fdinfo` read ~450µs (driver-side) — round-robin mitigates but does not bound worst-case
- VRAM channel sensors swept every 10th tick — good amortization
- No GPU cost: avoids `/dev/dri` and sysman
- Unprivileged path derives utilization from GT C6 idle residency rather than PMU

## Reliability Patterns
- Threshold events with 5°C hysteresis; sticky banner; JSONL log to `~/.local/state/xpu-top/events.log`
- Degraded labels (`—` with reason) rather than false `0`
- Provenance tags (`[util: pmu]` vs `[util: c6-derived]`) prevent silent misread
- Exit codes encode verdict (0/1/2/3)

## Verification (2025-10-05)
- `xpu-smi` vs `xpu-top --once --json` on 2x Arc Pro B70: GPU index, BDF, VRAM total (~32 GB) match.
- Power/temp ranges comparable; `xpu-top` reports `util_source: c6` with `degraded: ["pmu(EACCES)"]` — provenance accurate.
- No false `0` values; degraded labels present.

## Gaps & Recommendations
1. Sampling loop has no bounded latency guarantee under many clients — consider max-process cap or tick-timeout
2. Event log growth unbounded — needs rotation/truncation
3. `xpu-smi` called once at startup — acceptable but no retry on transient failure
4. Test coverage (134 tests) relies on fake sysfs/proc — no integration tests against real xe PMU
