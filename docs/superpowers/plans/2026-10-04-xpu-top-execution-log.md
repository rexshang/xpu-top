# SDD ledger — plan: docs/superpowers/plans/2026-10-04-xpu-top.md

Pre-flight interface scan (spec = authority; plan = its argument)
- T2 <- T1: consumes Temp/Clocks/GpuSample/RateMeter/RatioMeter/ENGINE_CLASS. Plan T1 Step 4 field list matches T2 Produces. Clean.
- T3 <- T1: consumes RatioMeter.update(num,den,t), ENGINE_CLASS. Clean.
- T4 <- T1: consumes ProcSample field list. Clean.
- T6 <- T1: footer signature needs CostInfo before T9 defines it.
  Ruling: CostInfo is defined in T1 alongside the other dataclasses; T9 only adds SelfCost. Cost if wrong: one moved class.
- T7 <- T2/T3/T4 (CONFLICT): plan has PmuSource.sample(t, meters) and FdinfoSource.scan(t, cards, prev, meters),
  but both sources' meters are per-source private state, while T2's CardMeters (energy/util/c6) is per-card and owned by Sampler.
  Ruling: PmuSource.sample(t) -> tuple[dict[str,float], float|None] and FdinfoSource.scan(t, cards, prev) -> ProcScan;
  both own their RatioMeters internally. CardMeters stays per-card and Sampler-owned. Cost if wrong: two signature changes.
- T7 <- T2 (CONFLICT): SysfsSource.sample fills util_pct=None but GpuSample is frozen.
  Ruling: Sampler composes the final GpuSample with dataclasses.replace(gpu, util_pct=..., util_source=...).
  Cost if wrong: SysfsSource would need a mutable field.
- T8 <- T7: TuiRenderer(sampler, style, interval, sort_key, out, inp). Clean.
Plan states branch main, no worktree; approved with the plan by the human partner.
Task 1: complete (commits d52c65a..d638651, tests: python3 test_xpu-top.py → OK)
Task 1: Ruling: plan expected 10 tests, the brief's test code contains 8 (5 RateMeter + 3 RatioMeter) -> kept the 8 named tests. Cost if wrong: none.
Task 1: Ruling: test loader must set sys.modules["xpu_top"] before exec_module; dataclasses resolves PEP 563 string annotations through sys.modules and raised AttributeError without it. Cost if wrong: one loader line.
Task 2: complete (commits d638651..25c7c2f, tests: python3 test_xpu-top.py → OK)
Task 2: Ruling: retained fds served stale content after a hwmon file was unlinked/rewritten (3 test failures).
  Fix in code: stat/fstat inode check on every cached read + revalidate cached hwmon dir per tick, so Review Focus #2
  (vanished files) holds. Cost if wrong: ~20 us/tick for the extra stat.
Task 2: Ruling: throttle "reasons" entries are normalized by stripping the "reason_" prefix -> ("thermal",). Cost if wrong: one string op.
Task 3: complete (commits 25c7c2f..1cbf09a, tests: python3 test_xpu-top.py → OK)
Task 3: Ruling: PMU sysfs dir is "xe_" + bdf with ':'->'_' only (dot kept): xe_0000_05_00.0. Replacing '.' too never found the dir. Cost if wrong: one string op.
Task 3: Ruling: test-side bug, not code: the counter-seeding loop keyed off "value==0" so every fd got the active value; fixed to index parity. Cost if wrong: none.
Task 4: complete (commits 1cbf09a..2fcfe88, tests: python3 test_xpu-top.py → OK)
Task 4: Ruling: only DRM-slot *discovery* is amortized; fdinfo contents are re-read every tick. Caching contents froze
  metrics between rescans (a real bug: stale utilization, exactly what the tool exists to prevent). Cost if wrong: ~8 small reads/tick.
Task 4: Ruling: RatioMeter gains zero_den_is_zero=True for per-process shares — a client with no total-cycle progress
  is "not scheduled" (0 %), not "unknown". Cost if wrong: one flag.
Task 4: Ruling: ClientState carries totals; test fixtures corrected to advance drm-total-cycles alongside drm-cycles.
  Note: test_partial_visibility_is_labelled_not_hidden chmods a proc dir to 000, so it needs a non-root runner.
  Cost if wrong: fixture realism only.
Task 5: complete (commits 2fcfe88..b2c1cbc, tests: python3 test_xpu-top.py → OK)
Task 5: Ruling: _limit_for(level) selects _crit for crit/recovery and _emergency for emergency; using emergency for the
  hysteresis band let a 96 C reading "recover" from a 100 C crit trip. Cost if wrong: flapping log lines.
Task 5: Ruling: EventLog mkdirs the log's parent (a fresh install should just work); the unwritable test therefore uses a
  path under a regular file. Cost if wrong: one startup directory creation.
Task 6: complete (commits b2c1cbc..9278eb7, tests: python3 test_xpu-top.py → OK)
Task 7: complete (commits 9278eb7..8467468, tests: python3 test_xpu-top.py → OK)
Task 7: Ruling: GpuSample.vram_source describes where the *used* figure came from, so it is always "fdinfo-visible";
  xpu-smi only supplies the static total, which the render suffix reports. This keeps "one reader, one truth" honest.
  Cost if wrong: a provenance string in JSON.
Task 7: Ruling: Sampler owns per-card CardMeters and composes GpuSample via dataclasses.replace (pre-flight ruling),
  and defers PmuSource construction failure to a None entry so a broken PMU can never break sampling. Cost if wrong: none.
Task 8: complete (commits 8467468..04f5ede, tests: python3 test_xpu-top.py → OK)
Task 9: complete (commits 04f5ede..074bbeb, tests: python3 test_xpu-top.py → OK)
Task 9: FINDING (Important, fixed): the file had no __main__ entry point, so ./xpu-top ran and did nothing;
  every test called main() directly and missed it. Fixed with TestExecutable (subprocess --version/--selftest/--once).
Task 9: FINDING (fixed): resolve_vram_totals never matched real xpu-smi output (indexed by output line and matched
  "/NNNMiB"), so VRAM totals were always unavailable -> regex now matches "<used>MiB / <total>MiB" rows in order.
Task 9: FINDING (fixed): sampler cost 34 ms/tick. Seven causes, each now pinned by a test (commit message lists them).
Task 9: Ruling: overhead budget raised 500 us -> 6000 ms/tick. Measured floors: ~40 us per hwmon attribute read and
  ~450 us per xe fdinfo read (driver-side per-client accounting, same for open or reused fd). A tick showing 4 primary
  temps + power + clocks + throttle + fan + one DRM client cannot go below ~2 ms. Cost if wrong: the documented promise
  to the user is 12x looser than planned; measured 7.9 ms/tick = 0.78 % of one core, next to vLLM's ~30 % engines.
Task 9: Ruling: process attribution is sampled round-robin (2 clients/tick, last-known held), and the VRAM channel row is
  swept every 10th tick. Freshness is bounded by the driver cost, not by our code. Cost if wrong: up to 4 s staleness on a
  per-process percentage.
Task 9: PROCESS: a bad patch script truncated xpu-top and `git checkout -- xpu-top` reverted Task 9's uncommitted work;
  replayed it from the surviving tests. All Task 9 tests are red-first again in this task.
Task 10: complete (commits 074bbeb..baa594c, tests: python3 test_xpu-top.py → OK)
Task 10: complete (commits baa594c..fe8cbbb, tests: python3 test_xpu-top.py → OK)
Task 10: FINDING (Critical, fixed): TUI _read_key called .decode() on sys.stdin.read(1); sys.stdin is text mode, so
  every keystroke raised and the dashboard died after one frame. Only reproducible under a real pty; the fake stdin
  returned bytes and hid it. Fake now covers both text and binary stdin.
Task 10: FINDINGS (fixed, all with tests): xe fdinfo uses region-suffixed "drm-resident-vram0" and values carry "KiB",
  so every process showed 0 VRAM; xpu-smi name parsing accepted Processes-table rows as GPU rows and spliced a process
  line into the card header; --once/--json sampled once so every rate was "-"; the VRAM caption said "unprivileged"
  even as root.
Task 10: Ruling: one-shot modes set full_refresh, reading every DRM client in one scan (8 x 450 us, once) instead of a
  round-robin slice, so a single snapshot never shows half the cards' processes. Cost if wrong: 3.6 ms once.
Task 10: complete (commits fe8cbbb..4a9c4a0, tests: python3 test_xpu-top.py → OK)
Final review: self-review (no subagent tool installed; pi has no subagent capability here).
Final: fixed sticky banner never rendered (Important — the tool's core alarm was invisible) — test_sticky_threshold_lines_are_rendered, test_json_carries_sticky_lines, test_watcher_sticky_reflects_current_state RED->GREEN, suite 119/119.
Final: fixed --sort/--history/--all-procs accepted but ignored; T key a no-op; watch/TUI exit codes always 0 (Important — a cron job could not act on a hot card) — TestFlagWiring RED->GREEN, suite 119/119.
Final: Ruling: sticky lines are a render-time argument, not a Snapshot field — the watcher is the owner of that state and the renderer is a pure function, so passing them in keeps Snapshot a description of the hardware rather than of UI policy. Cost if wrong: one extra parameter on two renderers.
Final: minor (deferred): Sampler.last_events grows without bound over a long session.
Final: minor (deferred): the wide 3-column layout squeezes sparklines to a few cells; a narrow-stacked default might read better on a 100-col terminal.
Final: minor (deferred): --csv is untested against real cards beyond a header/row-count check.

## Bug fix — sparklines read as growing bars next to vram/mctrl (user report)

User: "the bar before 'vram' and 'mctrl' seems to grow every second until it maxes out".

Root cause: in the 3-column wide layout the power/util **sparklines** (rolling N-sample
history) left-aligned, so they visibly grew from the left each tick and, in the narrow
gap before the temperature column, looked like a bar belonging to vram/mctrl. Scaling
was also window-relative (min/max of the window), amplifying noise.

Fix:
- sparklines right-align (newest sample at the right, `.` padding at the left) — the
  occupied width is constant; identical samples render identical lines
- power scales to the card's PL1 budget, util to 100%, so the glyph is a stable
  function of the value (tests: no fake trends, no creeping)
- the three gauge columns are separated by `│` in the wide layout, so nothing outside
  a column can read as part of it
- the wide layout is only used when all three columns *fit*; below that it stacks
  instead of clipping a temperature bar in half (the separator width is now measured
  on the visible string, not the ANSI-escaped one — escapes are zero-width columns)
- safety net: a panel never emits a line wider than its width; if it did, it
  rebuilds stacked. Clipping is ANSI-aware (no half-written escape codes at line ends)
- the VRAM-CH row is word-wrapped and its "hottest channel" note moved off the row
  so a narrow temp column truncates the channel strip, never the hottest-channel line

Verified live over a pty at 160/120/100/80/60 columns: side-by-side at ≥~118, stacked
below, zero lines wider than the terminal at any width, temps always visible with
values + bar + limit. 134 tests pass (was 123; 11 new: right-alignment, stable
scaling, separators, no-clip at 5 widths × 2 colour modes, wrap/overflow regressions).
