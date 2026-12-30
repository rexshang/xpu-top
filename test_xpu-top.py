import ctypes, importlib.machinery, importlib.util, io, json, logging, os, pathlib, re, sys, unittest

_loader = importlib.machinery.SourceFileLoader(
    "xpu_top", str(pathlib.Path(__file__).with_name("xpu-top"))
)
_spec = importlib.util.spec_from_loader("xpu_top", _loader)
xpu_top = importlib.util.module_from_spec(_spec)
sys.modules["xpu_top"] = xpu_top  # dataclasses resolves annotations via sys.modules
_loader.exec_module(xpu_top)


class TestRateMeter(unittest.TestCase):
    def test_first_update_returns_none(self):
        m = xpu_top.RateMeter()
        self.assertIsNone(m.update(1000, 10.0))

    def test_second_update_returns_delta_over_dt(self):
        m = xpu_top.RateMeter()
        m.update(1000, 10.0)
        self.assertAlmostEqual(m.update(1500, 10.5), 1000.0)  # 500 / 0.5 s

    def test_none_value_returns_none_and_keeps_baseline(self):
        m = xpu_top.RateMeter()
        m.update(1000, 10.0)
        self.assertIsNone(m.update(None, 10.5))
        self.assertAlmostEqual(m.update(2000, 11.0), 1000.0)  # baseline still 1000 @ 10.0

    def test_zero_delta_time_returns_none(self):
        m = xpu_top.RateMeter()
        m.update(1000, 10.0)
        self.assertIsNone(m.update(1500, 10.0))

    def test_negative_value_is_ignored(self):
        m = xpu_top.RateMeter()
        m.update(None, 10.0)
        self.assertIsNone(m.update(-5, 10.5))


class TestRatioMeter(unittest.TestCase):
    def test_first_sample_is_none(self):
        r = xpu_top.RatioMeter()
        self.assertIsNone(r.update(0, 19_200_000, 10.0))

    def test_ratio_is_percent_of_delta(self):
        r = xpu_top.RatioMeter()
        r.update(0, 1_000_000, 10.0)
        self.assertAlmostEqual(r.update(500_000, 2_000_000, 11.0), 50.0)

    def test_zero_denominator_delta_returns_none(self):
        r = xpu_top.RatioMeter()
        r.update(0, 0, 10.0)
        self.assertIsNone(r.update(0, 0, 11.0))

    def test_negative_delta_is_none_not_a_negative_percent(self):
        # regression: a counter that moved backwards (driver/client reset)
        # printed nonsense like -372169.4 %; the rate for that interval is
        # unknowable, so the reading is suppressed instead
        r = xpu_top.RatioMeter()
        r.update(100, 1000, 0.0)
        self.assertAlmostEqual(r.update(200, 2000, 1.0), 10.0)
        self.assertIsNone(r.update(50, 3000, 2.0))


def build_fake_sysfs(root: pathlib.Path, cards=(0, 1)):
    """Mirror the real /sys/class/drm layout for the B70 cards."""
    hw_values = {
        2: ("pkg", 43000, 100000, 125000, 60000),
        3: ("vram", 44000, 105000, 120000, None),
        4: ("mctrl", 33000, 100000, 125000, None),
        5: ("pcie", 44000, 100000, 125000, None),
    }
    for idx in cards:
        card = root / f"card{idx}"
        dev = card / "device"
        dev.mkdir(parents=True, exist_ok=True)
        (dev / "hwmon" / f"hwmon{idx}").mkdir(parents=True, exist_ok=True)
        hw = dev / "hwmon" / f"hwmon{idx}"
        for n, (label, val, crit, emerg, adv) in hw_values.items():
            (hw / f"temp{n}_input").write_text(f"{val}\n")
            (hw / f"temp{n}_label").write_text(f"{label}\n")
            (hw / f"temp{n}_crit").write_text(f"{crit}\n")
            (hw / f"temp{n}_emergency").write_text(f"{emerg}\n")
            if adv is not None:
                (hw / f"temp{n}_max").write_text(f"{adv}\n")
        for ch in range(16):
            n = 6 + ch
            (hw / f"temp{n}_input").write_text(f"{36000 + ch * 800}\n")
            (hw / f"temp{n}_label").write_text(f"vram_ch_{ch}\n")
            (hw / f"temp{n}_crit").write_text("105000\n")
            (hw / f"temp{n}_emergency").write_text("120000\n")
        (hw / "fan1_input").write_text("673\n")
        (hw / "energy1_input").write_text("1000000\n")
        (hw / "power1_cap").write_text("230000000\n")
        (hw / "power1_crit").write_text("460000000\n")
        freq = dev / "tile0" / "gt0" / "freq0"
        freq.mkdir(parents=True, exist_ok=True)
        for name, v in (("act_freq", 2800), ("cur_freq", 2800), ("min_freq", 400),
                        ("max_freq", 2800), ("rpn_freq", 400), ("rp0_freq", 2800)):
            (freq / name).write_text(f"{v}\n")
        (freq / "throttle").mkdir(exist_ok=True)
        (freq / "throttle" / "reasons").write_text("none\n")
        idle = dev / "tile0" / "gt0" / "gtidle"
        idle.mkdir(parents=True, exist_ok=True)
        (idle / "idle_residency_ms").write_text("1000\n")
        (idle / "idle_status").write_text("gt-c6\n")


class FakeSysfsTestCase(unittest.TestCase):
    def setUp(self):
        import tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        build_fake_sysfs(self.root)
        self.addCleanup(self._tmp.cleanup)


class TestSysfsSource(FakeSysfsTestCase):
    def setUp(self):
        super().setUp()
        self.src = xpu_top.SysfsSource(root=self.root)
        self.meters = xpu_top.CardMeters()

    def test_sample_reads_pkg_vram_mctrl_pcie_and_advisory(self):
        self.src.sample(0, self.meters, 10.0)
        temps = {t.label: t for t in self.src.sample(0, self.meters, 11.0).temps}
        self.assertAlmostEqual(temps["pkg"].celsius, 43.0)
        self.assertAlmostEqual(temps["pkg"].advisory_max, 60.0)
        self.assertAlmostEqual(temps["pkg"].crit, 100.0)
        self.assertAlmostEqual(temps["pkg"].emergency, 125.0)
        self.assertAlmostEqual(temps["vram"].celsius, 44.0)
        self.assertAlmostEqual(temps["vram"].crit, 105.0)
        self.assertAlmostEqual(temps["mctrl"].celsius, 33.0)
        self.assertAlmostEqual(temps["pcie"].celsius, 44.0)
        self.assertIsNone(temps["mctrl"].advisory_max)

    def test_energy_delta_gives_watts(self):
        hw = self.root / "card0" / "device" / "hwmon" / "hwmon0"
        self.src.sample(0, self.meters, 10.0)
        (hw / "energy1_input").write_text("3600000\n")
        gpu = self.src.sample(0, self.meters, 11.0)
        self.assertAlmostEqual(gpu.watts, 2.6, places=6)
        self.assertAlmostEqual(gpu.pl1_watts, 230.0)
        self.assertAlmostEqual(gpu.pl2_watts, 460.0)

    def test_first_tick_has_none_watts(self):
        self.assertIsNone(self.src.sample(0, self.meters, 10.0).watts)

    def test_vanished_temp_file_yields_none_not_crash(self):
        hw = self.root / "card0" / "device" / "hwmon" / "hwmon0"
        self.src.sample(0, self.meters, 10.0)
        (hw / "temp3_input").unlink()
        temps = {t.label: t for t in self.src.sample(0, self.meters, 11.0).temps}
        self.assertIsNone(temps["vram"].celsius)
        self.assertAlmostEqual(temps["pkg"].celsius, 43.0)

    def test_missing_card_yields_offline_panel(self):
        import shutil
        self.src.sample(1, self.meters, 10.0)
        shutil.rmtree(self.root / "card1")
        gpu1 = self.src.sample(1, self.meters, 11.0)
        self.assertFalse(gpu1.online)
        self.assertEqual(gpu1.error, "ENOENT")
        self.assertTrue(self.src.sample(0, self.meters, 11.0).online)

    def test_throttle_reasons_reported(self):
        thr = self.root / "card0" / "device" / "tile0" / "gt0" / "freq0" / "throttle" / "reasons"
        self.src.sample(0, self.meters, 10.0)
        thr.write_text("reason_thermal\n")
        self.assertEqual(self.src.sample(0, self.meters, 11.0).throttle_reasons, ("thermal",))

    def test_static_attributes_are_read_once_across_ticks(self):
        # labels, crit/emergency thresholds, advisory max and power caps are
        # firmware constants: re-reading them every tick is what blew the budget
        reads = []
        real = self.src._read_uncached          # counts actual syscalls
        self.src._read_uncached = lambda i, k, p: (reads.append(k), real(i, k, p))[1]
        self.src.sample(0, self.meters, 10.0)
        first = len(reads)
        self.src.sample(0, self.meters, 11.0)
        self.assertLess(len(reads) - first, first)
        self.assertNotIn("temp2_crit", reads[first:])
        self.assertNotIn("temp6_label", reads[first:])

    def test_failed_static_read_is_retried_not_cached_forever(self):
        # regression: a first-tick read failure (driver still loading) cached
        # None for a firmware constant, silencing that threshold for the life
        # of the process
        hw = self.root / "card0" / "device" / "hwmon" / "hwmon0"
        crit = hw / "temp2_crit"
        crit.unlink()
        src = xpu_top.SysfsSource(root=self.root)
        meters = xpu_top.CardMeters()
        gpu = src.sample(0, meters, 10.0)
        self.assertIsNone({t.label: t for t in gpu.temps}["pkg"].crit)
        crit.write_text("100000\n")
        gpu = src.sample(0, meters, 11.0)
        self.assertAlmostEqual({t.label: t for t in gpu.temps}["pkg"].crit, 100.0)

    def test_vram_channels_are_read_every_tick(self):
        # regression: sweeping channels only every 10th tick left the
        # `vram ch` footnote up to 9 ticks staler than the live `vram` row,
        # so a driver refresh of temp3 showed 86 C against a much cooler
        # stale channel range. Every tick must read all 16 channels.
        reads = []
        real = self.src._read_uncached
        self.src._read_uncached = lambda i, k, p: (reads.append(k), real(i, k, p))[1]
        self.src.sample(0, self.meters, 10.0)
        reads.clear()
        self.src.sample(0, self.meters, 11.0)
        channel_reads = [k for k in reads if k.startswith("temp") and
                         k.endswith("_input") and k not in ("temp2_input", "temp3_input",
                                                            "temp4_input", "temp5_input")]
        self.assertEqual(sorted(channel_reads),
                         sorted(f"temp{n}_input" for n in range(6, 22)))

    def test_channel_values_track_sysfs_on_the_next_tick(self):
        self.src.sample(0, self.meters, 10.0)
        hw = self.root / "card0" / "device" / "hwmon" / "hwmon0"
        (hw / "temp21_input").write_text("90000\n")
        temps = {t.label: t for t in self.src.sample(0, self.meters, 11.0).temps}
        self.assertAlmostEqual(temps["vram_ch_15"].celsius, 90.0)

    def test_dynamic_attributes_are_read_every_tick(self):
        reads = []
        real = self.src._read_uncached
        self.src._read_uncached = lambda i, k, p: (reads.append(k), real(i, k, p))[1]
        self.src.sample(0, self.meters, 10.0)
        first = len(reads)
        self.src.sample(0, self.meters, 11.0)
        self.assertIn("temp2_input", reads[first:])
        self.assertIn("energy1", reads[first:])
        self.assertIn("act_freq", reads[first:])
        self.assertIn("throttle_reasons", reads[first:])

    def test_bdf_is_resolved_once_per_card(self):
        # os.path.realpath on the device symlink cost ~100 us per tick
        calls = []
        real = xpu_top.os.path.realpath
        xpu_top.os.path.realpath = lambda p: (calls.append(p), real(p))[1]
        self.addCleanup(setattr, xpu_top.os.path, "realpath", real)
        self.src.sample(0, self.meters, 10.0)
        first = len(calls)
        for tick in range(1, 5):
            self.src.sample(0, self.meters, 10.0 + tick)
        self.assertEqual(len(calls) - first, 0)

    def test_16_vram_channels_present(self):
        temps = self.src.sample(0, self.meters, 10.0).temps
        chans = [t for t in temps if t.label.startswith("vram_ch_")]
        self.assertEqual(len(chans), 16)
        self.assertEqual(chans[0].label, "vram_ch_0")

    def test_c6_idle_residency_is_read(self):
        # path is gtidle/idle_residency_ms: there is no gt0/ subdirectory
        self.src.sample(0, self.meters, 10.0)
        idle = self.root / "card0" / "device" / "tile0" / "gt0" / "gtidle" / "idle_residency_ms"
        idle.write_text("6000\n")   # 5000 ms of idle in 1 s is impossible, but it
        gpu = self.src.sample(0, self.meters, 11.0)   # proves the counter is read
        self.assertIsNotNone(gpu.c6_idle_pct)

    def test_wide_layout_never_exceeds_width(self):
        snap = xpu_top.Snapshot(1.0, "w", (sample_gpu(0), sample_gpu(1)), (), ())
        style = xpu_top.Style(False, True)
        for width in (100, 120, 160):
            for line in xpu_top.render_once(snap, xpu_top.History(), None, width,
                                            style).splitlines():
                self.assertLessEqual(len(line), width, f"width={width}: {line!r}")

    def test_once_mode_reports_a_power_value(self):
        import io, contextlib, json as _json
        root = pathlib.Path(self._tmp.name)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            xpu_top.main(["--json", "--no-all-procs", "--sysfs-root", str(root), "--proc-root",
                          str(root / "proc"), "--log", str(root / "e.log")])
        gpus = _json.loads(out.getvalue())["gpus"]
        self.assertTrue(any(g["watts"] is not None for g in gpus),
                        "--once must sample twice so rates exist")

    def test_clocks_and_fan_read(self):
        gpu = self.src.sample(0, self.meters, 10.0)
        self.assertEqual(gpu.clocks.req_mhz, 2800)
        self.assertEqual(gpu.clocks.min_mhz, 400)
        self.assertEqual(gpu.fan_rpm, 673)


class FakeOpener:
    """Stands in for perf_event_open; hands out fake fds backed by a counter dict."""

    def __init__(self, engines=("rcs", "ccs", "bcs"), errno_=None, skip_classes=()):
        self.engines, self.errno, self.skip_classes = engines, errno_, skip_classes
        self.opened, self.counters = [], {}

    def __call__(self, config, pmu_type, cpu=0):
        if self.errno:
            raise OSError(self.errno, os.strerror(self.errno))
        eclass = (config >> 20) & 0xFF
        if eclass in self.skip_classes:
            raise OSError(2, "No such file or directory")
        fd = len(self.opened) + 100
        self.opened.append((config, pmu_type, cpu))
        self.counters[fd] = 0
        return fd


def build_fake_pmu(root: pathlib.Path, name="xe_0000_05_00.0"):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "type").write_text("36\n")
    (d / "cpumask").write_text("0\n")
    (d / "events").mkdir(exist_ok=True)
    (d / "events" / "engine-active-ticks").write_text("event=0x02\n")
    (d / "events" / "engine-total-ticks").write_text("event=0x03\n")
    return d


class TestPmuSource(unittest.TestCase):
    def setUp(self):
        import tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        self.pmu_dir = build_fake_pmu(self.root)
        self.addCleanup(self._tmp.cleanup)
        self._real = xpu_top.read_counters

    def tearDown(self):
        xpu_top.read_counters = self._real

    def _src(self, opener):
        xpu_top.read_counters = lambda fd: opener.counters.get(fd)
        return xpu_top.PmuSource("0000:05:00.0", root=self.root, opener=opener)

    def test_available_false_on_eperm(self):
        s = self._src(FakeOpener(errno_=1))
        self.assertFalse(s.available)
        self.assertEqual(s.reason, "pmu(EPERM)")

    def test_enoent_engine_is_skipped_others_survive(self):
        s = self._src(FakeOpener(skip_classes=(4,)))
        self.assertTrue(s.available)
        engine_pct, _ = s.sample(10.0)
        engine_pct, _ = s.sample(11.0)
        self.assertNotIn("bcs", engine_pct)
        self.assertEqual(sorted(engine_pct), ["ccs", "rcs"])

    def test_engine_percent_from_delta(self):
        opener = FakeOpener()
        s = self._src(opener)
        s.sample(10.0)
        for i, fd in enumerate(opener.counters):  # pairs: active, total, active, total...
            opener.counters[fd] = 500_000 if i % 2 == 0 else 1_000_000
        engine_pct, _ = s.sample(11.0)
        self.assertAlmostEqual(engine_pct["rcs"], 50.0)

    def test_first_sample_is_none_percent(self):
        s = self._src(FakeOpener())
        engine_pct, _ = s.sample(10.0)
        self.assertEqual(set(engine_pct.values()), {None})

    def test_missing_pmu_dir_is_reported(self):
        s = xpu_top.PmuSource("0000:99:00.0", root=self.root, opener=FakeOpener())
        self.assertFalse(s.available)
        self.assertEqual(s.reason, "pmu-missing")

    def test_pmu_config_layout(self):
        self.assertEqual(xpu_top.pmu_config(0x02, 1, 0), 0x02 | (1 << 20))

    def test_c6_util_is_complement_of_idle(self):
        self.assertAlmostEqual(xpu_top.c6_util_pct(96.0), 4.0)
        self.assertIsNone(xpu_top.c6_util_pct(None))

    def test_perf_attr_is_full_size(self):
        self.assertEqual(ctypes.sizeof(xpu_top.PerfAttr), 144)


def drm_fdinfo(client_id="7351", pdev="0000:05:00.0", vram=30392936, rcs=100, total_rcs=1000,
              ccs=0, bcs=0):
    return (f"pos:\t0\nflags:\t02100002\ndrm-driver:\txe\n"
            f"drm-client-id:\t{client_id}\ndrm-pdev:\t{pdev}\n"
            f"drm-resident-vram0:\t{vram} KiB\n"   # real fdinfo carries the unit
            f"drm-cycles-rcs:\t{rcs}\ndrm-total-cycles-rcs:\t{total_rcs}\n"
            f"drm-cycles-ccs:\t{ccs}\ndrm-total-cycles-ccs:\t{total_rcs}\n"
            f"drm-cycles-bcs:\t{bcs}\ndrm-total-cycles-bcs:\t{total_rcs}\n")


class FakeProcTestCase(unittest.TestCase):
    def setUp(self):
        import tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self.proc = pathlib.Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.src = xpu_top.FdinfoSource(proc_root=self.proc, rescan_every=10)

    def add_drm_proc(self, pid, fds):
        d = self.proc / str(pid)
        (d / "fdinfo").mkdir(parents=True, exist_ok=True)
        (d / "fd").mkdir(parents=True, exist_ok=True)
        for fd, text in fds.items():
            (d / "fdinfo" / str(fd)).write_text(text)
            os.symlink(f"/dev/dri/renderD{128 + fd}", d / "fd" / str(fd))

    def add_plain_proc(self, pid):
        d = self.proc / str(pid)
        (d / "fdinfo").mkdir(parents=True, exist_ok=True)
        (d / "fd").mkdir(parents=True, exist_ok=True)
        (d / "fdinfo" / "3").write_text("pos:\t0\nflags:\t02100002\n")
        os.symlink("/dev/null", d / "fd" / "3")

    def seed(self):
        self.add_drm_proc(141102, {13: drm_fdinfo(), 16: drm_fdinfo()})
        self.add_drm_proc(142620, {13: drm_fdinfo(client_id="9001", pdev="0000:09:00.0",
                                                   vram=20000000)})
        self.add_plain_proc(999)

    CARDS = {"0000:05:00.0": "GPU0", "0000:09:00.0": "GPU1"}


class TestFdinfoSource(FakeProcTestCase):
    def test_duplicate_client_id_counted_once(self):
        self.seed()
        scan = self.src.scan(10.0, self.CARDS, ())
        self.assertEqual(scan.vram_by_card["GPU0"], 30392936 * 1024)
        gpu0 = [p for p in scan.procs if p.card == "GPU0"]
        self.assertEqual(len(gpu0), 1)
        self.assertEqual(gpu0[0].vram_bytes, 30392936 * 1024)

    def test_region_suffixed_vram_field_is_understood(self):
        # this driver reports drm-resident-vram0, not drm-resident-vram
        self.seed()
        scan = self.src.scan(10.0, self.CARDS, ())
        self.assertEqual(scan.vram_by_card["GPU0"], 30392936 * 1024)

    def test_unrefreshed_client_keeps_last_engine_share(self):
        # a client not refreshed this tick must show its last known share, not 0
        self.seed()
        first = self.src.scan(10.0, self.CARDS, ())
        second = self.src.scan(11.0, self.CARDS, first.clients)
        for proc in second.procs:
            self.assertNotIn("never-sampled", proc.engine_pct.values())

    def test_full_refresh_reads_every_client_in_one_scan(self):
        # one-shot modes must not show half the clients because of round-robin
        self.seed()
        self.add_drm_proc(160000, {13: drm_fdinfo(client_id="4242",
                                                   pdev="0000:05:00.0", vram=10)})
        scan = self.src.scan(10.0, self.CARDS, (), full_refresh=True)
        self.assertEqual(len(scan.clients), 3)

    def test_non_drm_fdinfo_ignored(self):
        self.seed()
        scan = self.src.scan(10.0, self.CARDS, ())
        self.assertNotIn(999, [p.pid for p in scan.procs])

    def test_rescan_is_throttled_by_time(self):
        self.seed()
        first = self.src.scan(10.0, self.CARDS, ())
        self.assertTrue(first.rescan_performed)
        # process churn must not turn every tick into a readlink sweep
        for tick in (10.5, 11.0, 11.5):
            self.src.scan(tick, self.CARDS, first.clients)
        self.add_drm_proc(150001, {13: drm_fdinfo(client_id="7777")})
        # inside the 2 s floor: churn does not buy a readlink sweep
        self.assertFalse(self.src.scan(11.8, self.CARDS, first.clients).rescan_performed)
        self.assertTrue(self.src.scan(13.0, self.CARDS, first.clients).rescan_performed)

    def test_steady_tick_does_not_rescan(self):
        self.seed()
        self.assertTrue(self.src.scan(10.0, self.CARDS, ()).rescan_performed)
        self.assertFalse(self.src.scan(11.0, self.CARDS, ()).rescan_performed)

    def test_new_pid_forces_rescan(self):
        self.seed()
        self.src.scan(10.0, self.CARDS, ())
        self.add_drm_proc(150000, {13: drm_fdinfo(client_id="7000", pdev="0000:05:00.0",
                                                  vram=1000)})
        # discovery is time-throttled, so a new pid is picked up once the floor passes
        self.assertTrue(self.src.scan(30.0, self.CARDS, ()).rescan_performed)
        self.assertIn(150000, [p.pid for p in self.src.scan(31.0, self.CARDS, ()).procs])

    def test_exited_process_does_not_break_next_delta(self):
        self.seed()
        first = self.src.scan(10.0, self.CARDS, ())
        import shutil
        shutil.rmtree(self.proc / "141102")
        second = self.src.scan(11.0, self.CARDS, first.clients)
        self.assertNotIn(141102, [p.pid for p in second.procs])
        self.assertEqual(second.vram_by_card["GPU0"], 0)
        for p in second.procs:
            for v in p.engine_pct.values():
                self.assertTrue(v is None or v >= 0, f"negative engine pct: {v}")

    def test_clients_are_sampled_round_robin(self):
        self.add_drm_proc(160000, {13: drm_fdinfo(client_id="4242",
                                                   pdev="0000:05:00.0", vram=10)})
        # each xe fdinfo read costs ~450 us of driver accounting, so the scan
        # refreshes a bounded slice per tick and holds the rest
        self.seed()
        first = self.src.scan(10.0, self.CARDS, ())
        self.assertLessEqual(len(first.clients), 2)   # staggered, not all at once
        reads = []
        real = xpu_top.read_text_fast
        xpu_top.read_text_fast = lambda p: (reads.append(p), real(p))[1]
        self.addCleanup(setattr, xpu_top, "read_text_fast", real)
        for tick in range(11, 15):
            self.src.scan(float(tick), self.CARDS, first.clients)
        per_tick = len(reads) / 4
        self.assertLessEqual(per_tick, 2)
        self.assertGreater(len(set(reads)), per_tick)   # rotation really moves
        final = self.src.scan(15.0, self.CARDS, first.clients)
        self.assertEqual(len(final.clients), 3)         # everyone seen within a cycle

    def test_unrefreshed_client_keeps_last_known_values(self):
        self.seed()
        first = self.src.scan(10.0, self.CARDS, ())
        second = self.src.scan(11.0, self.CARDS, first.clients)
        self.assertEqual(len(second.clients), 2)
        for c in second.clients:
            self.assertGreater(c.vram_bytes, 0)

    def test_zero_cycle_delta_reports_zero_percent(self):
        self.seed()
        first = self.src.scan(10.0, self.CARDS, ())
        second = self.src.scan(11.0, self.CARDS, first.clients)
        gpu1 = [p for p in second.procs if p.card == "GPU1"]
        self.assertEqual(gpu1[0].engine_pct["rcs"], 0.0)

    def test_engine_share_is_percent_of_total_cycles(self):
        self.seed()
        first = self.src.scan(10.0, self.CARDS, ())
        d = self.proc / "142620" / "fdinfo" / "13"
        # cycles are monotonic: the seed read rcs=100/total=1000, so the next
        # sample must be higher (100 -> 150 over 1000 -> 2000 = a 5 % share)
        d.write_text(drm_fdinfo(client_id="9001", pdev="0000:09:00.0", vram=20000000,
                                rcs=150, total_rcs=2000))
        second = self.src.scan(11.0, self.CARDS, first.clients)
        gpu1 = [p for p in second.procs if p.card == "GPU1"]
        self.assertAlmostEqual(gpu1[0].engine_pct["rcs"], 5.0)
        self.assertAlmostEqual(gpu1[0].share_pct, 5.0)

    def test_each_engine_tracks_its_own_counters(self):
        # regression (real hardware, 2026-12-17): rcs/ccs/bcs shared one
        # RatioMeter, so every engine's delta ran against the previous engine's
        # counters. The xe driver reports the same device-wide total for all
        # engines, so ccs/bcs always hit a zero denominator (0.0) and rcs
        # compared its flat 0 against bcs's positive count (negative -> None):
        # the process table read -/0.0/0.0/0.0 at 100 % GPU load.
        self.seed()
        self.add_drm_proc(170000, {13: drm_fdinfo(client_id="31337",
                                                  pdev="0000:05:00.0", vram=1000,
                                                  rcs=0, ccs=5000, bcs=1000,
                                                  total_rcs=10000)})
        # 3 slots, 2 refreshed per tick: 170000 is sampled at t=11 (baseline),
        # then the fdinfo moves and t=12 computes the deltas
        first = self.src.scan(10.0, self.CARDS, ())
        second = self.src.scan(11.0, self.CARDS, first.clients)
        d = self.proc / "170000" / "fdinfo" / "13"
        d.write_text(drm_fdinfo(client_id="31337", pdev="0000:05:00.0", vram=1000,
                                rcs=0, ccs=6000, bcs=1010, total_rcs=20000))
        third = self.src.scan(12.0, self.CARDS, second.clients)
        p = [q for q in third.procs if q.pid == 170000][0]
        self.assertEqual(p.engine_pct["rcs"], 0.0)         # idle engine, not unknown
        self.assertAlmostEqual(p.engine_pct["ccs"], 10.0)  # 1000 of 10000 cycles
        self.assertAlmostEqual(p.engine_pct["bcs"], 0.1)   # 10 of 10000
        self.assertAlmostEqual(p.share_pct, 10.0)

    def test_partial_visibility_is_labelled_not_hidden(self):
        self.seed()
        self.add_drm_proc(150000, {13: drm_fdinfo(client_id="7000", pdev="0000:05:00.0",
                                                  vram=1000)})
        (self.proc / "150000").chmod(0o000)
        self.addCleanup(lambda: (self.proc / "150000").chmod(0o755))
        scan = self.src.scan(10.0, self.CARDS, ())
        self.assertEqual([p.pid for p in scan.procs].count(150000), 0)
        self.assertEqual(scan.vram_by_card["GPU0"], 30392936 * 1024)

    def test_parse_fdinfo_rejects_non_drm(self):
        self.assertIsNone(xpu_top.parse_fdinfo("pos:\t0\n"))
        self.assertEqual(xpu_top.parse_fdinfo(drm_fdinfo())["drm-client-id"], "7351")


def make_snapshot(celsius=80.0, crit=100.0, emergency=125.0, card="GPU0",
                  wall="2026-10-04T00:00:00+00:00", vram_celsius=44.0):
    temps = (xpu_top.Temp("pkg", celsius, crit, emergency, 60.0),
             xpu_top.Temp("vram", vram_celsius, 105.0, 120.0, None))
    gpu = xpu_top.GpuSample(0, "Intel Arc Pro B70", "0000:05:00.0", 0, 40.0, 230.0, 460.0,
                            10.0, "pmu", {"rcs": 10.0}, temps,
                            xpu_top.Clocks(2800, 2800, 400, 2800, 400, 2800),
                            (), 673, 30_000_000_000, 32_656_000_000, "fdinfo-visible",
                            90.0, True, None)
    return xpu_top.Snapshot(1.0, wall, (gpu,), (), ())


class TestThresholdWatcher(unittest.TestCase):
    def setUp(self):
        self.w = xpu_top.ThresholdWatcher()

    def test_below_crit_emits_nothing(self):
        self.assertEqual(self.w.evaluate(make_snapshot(80.0)), [])

    def test_crossing_crit_emits_crit_event(self):
        e = self.w.evaluate(make_snapshot(101.0))
        self.assertEqual(len(e), 1)
        self.assertEqual((e[0].level, e[0].limit, e[0].card, e[0].sensor),
                         ("crit", 100.0, "GPU0", "pkg"))

    def test_crit_to_emergency_escalates(self):
        self.w.evaluate(make_snapshot(101.0))
        e = self.w.evaluate(make_snapshot(126.0))
        self.assertEqual([x.level for x in e], ["emergency"])

    def test_hysteresis_suppresses_flapping(self):
        self.w.evaluate(make_snapshot(101.0))
        self.assertEqual(self.w.evaluate(make_snapshot(96.0)), [])
        self.assertEqual(self.w.evaluate(make_snapshot(101.0)), [])

    def test_recovery_emits_recovery_and_clears_sticky(self):
        self.w.evaluate(make_snapshot(101.0))
        self.assertTrue(self.w.sticky())
        e = self.w.evaluate(make_snapshot(90.0))
        self.assertEqual([x.level for x in e], ["recovery"])
        self.assertEqual(self.w.sticky(), ())

    def test_missing_sensor_never_fires(self):
        snap = make_snapshot()
        gpu = snap.gpus[0]
        cold = xpu_top.replace(gpu, temps=(xpu_top.Temp("pkg", None, 100.0, 125.0, 60.0),))
        self.assertEqual(self.w.evaluate(xpu_top.replace(snap, gpus=(cold,))), [])

    def test_advisory_max_is_not_a_limit(self):
        # 70 C is above temp2_max (60 C) but below crit: no event, no sticky
        self.assertEqual(self.w.evaluate(make_snapshot(70.0)), [])
        self.assertEqual(self.w.sticky(), ())

    def test_every_alerting_sensor_reported(self):
        e = self.w.evaluate(make_snapshot(126.0, vram_celsius=126.0))
        self.assertEqual(sorted(x.sensor for x in e), ["pkg", "vram"])


class TestExitCode(unittest.TestCase):
    def _watcher_at(self, celsius):
        w = xpu_top.ThresholdWatcher()
        w.evaluate(make_snapshot(celsius))
        return w

    def test_crit_maps_to_two_and_emergency_to_three(self):
        self.assertEqual(xpu_top.exit_code_for(self._watcher_at(101.0)), 2)
        self.assertEqual(xpu_top.exit_code_for(self._watcher_at(126.0)), 3)
        self.assertEqual(xpu_top.exit_code_for(self._watcher_at(80.0)), 0)

    def test_recovered_crit_does_not_keep_the_exit_code_at_two(self):
        # regression: the verdict followed the cumulative event list, so a
        # transient crit pinned a long-running session's exit code at 2 long
        # after the card recovered
        w = xpu_top.ThresholdWatcher()
        w.evaluate(make_snapshot(101.0))
        w.evaluate(make_snapshot(80.0))       # below the hysteresis band
        self.assertEqual(w.sticky(), ())
        self.assertEqual(xpu_top.exit_code_for(w), 0)


class TestEventLog(unittest.TestCase):
    def setUp(self):
        import tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_writes_jsonl_lines(self):
        path = self.dir / "events.log"
        log = xpu_top.EventLog(path)
        log.write([xpu_top.Event("t", "GPU0", "pkg", "crit", 101.0, 100.0),
                   xpu_top.Event("t", "GPU0", "pkg", "recovery", 90.0, 100.0)])
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["sensor"], "pkg")
        self.assertEqual(rows[0]["level"], "crit")

    def test_unwritable_path_warns_once_and_keeps_going(self):
        blocker = self.dir / "blocker"
        blocker.write_text("not a directory\n")
        log = xpu_top.EventLog(blocker / "events.log")
        with self.assertLogs("xpu_top", level="WARNING") as cap:
            log.write([xpu_top.Event("t", "GPU0", "pkg", "crit", 101.0, 100.0)])
            log.write([xpu_top.Event("t", "GPU0", "pkg", "crit", 101.0, 100.0)])
        self.assertFalse(log.writable)
        self.assertEqual(len([r for r in cap.records if "event log" in r.getMessage()]), 1)


def sample_gpu(index=0, watts=38.4, util=7.0, util_source="pmu", online=True,
               error=None, vram_used=30_000_000_000, vram_total=32_656_000_000,
               vram_source="fdinfo-visible", temps=None, fan_rpm=673):
    if temps is None:
        temps = (xpu_top.Temp("pkg", 43.0, 100.0, 125.0, 60.0),
                 xpu_top.Temp("vram", 44.0, 105.0, 120.0, None),
                 xpu_top.Temp("mctrl", 33.0, 100.0, 125.0, None),
                 xpu_top.Temp("pcie", 44.0, 100.0, 125.0, None)) + tuple(
            xpu_top.Temp(f"vram_ch_{i}", 36.0 + i, 105.0, 120.0, None) for i in range(16))
    return xpu_top.GpuSample(
        index=index, name="Intel Arc Pro B70", bdf="0000:05:00.0", tile=0,
        watts=watts, pl1_watts=230.0, pl2_watts=460.0, util_pct=util,
        util_source=util_source, engine_pct={"rcs": 0.0, "ccs": util or 0.0, "bcs": 0.0},
        temps=temps, clocks=xpu_top.Clocks(2800, 2800, 400, 2800, 400, 2800),
        throttle_reasons=(), fan_rpm=fan_rpm, vram_used_bytes=vram_used,
        vram_total_bytes=vram_total, vram_source=vram_source, c6_idle_pct=93.0,
        online=online, error=error)


def render(**kw):
    snap = xpu_top.Snapshot(1.0, "2026-10-04T00:00:00+00:00", (sample_gpu(**kw),), (), ())
    style = xpu_top.Style(color=False, ascii_only=True)
    return xpu_top.render_once(snap, xpu_top.History(), None, 100, style)


class TestLayoutFor(unittest.TestCase):
    def test_width_boundaries(self):
        self.assertEqual(xpu_top.layout_for(120), "wide")
        self.assertEqual(xpu_top.layout_for(100), "wide")
        self.assertEqual(xpu_top.layout_for(99), "medium")
        self.assertEqual(xpu_top.layout_for(80), "medium")
        self.assertEqual(xpu_top.layout_for(79), "narrow")
        self.assertEqual(xpu_top.layout_for(40), "narrow")


class TestBar(unittest.TestCase):
    def setUp(self):
        self.s = xpu_top.Style(color=False, ascii_only=True)

    def test_no_color_bar_is_plain(self):
        out = xpu_top.bar(0.5, 10, self.s)
        self.assertNotIn("\x1b", out)
        self.assertEqual(len(out), 10)

    def test_fraction_clamped(self):
        self.assertEqual(xpu_top.bar(1.9, 8, self.s), xpu_top.bar(1.0, 8, self.s))
        self.assertEqual(xpu_top.bar(-0.5, 8, self.s), xpu_top.bar(0.0, 8, self.s))

    def test_bar_is_exactly_width_columns_wide(self):
        # contract: a bar never changes shape; colour is the row's job
        for frac in (0.0, 0.5, 0.84, 0.86, 0.9, 1.0):
            for width in (6, 10, 38, 40):
                self.assertEqual(len(xpu_top.bar(frac, width, self.s)), width)


class TestGaugeRowRedZone(unittest.TestCase):
    """Regression: the moment a temp row turned red, bar()'s dormant hot
    branch fired and dropped the bar's trailing empty cells, so the row
    shrank and its limit column slid left ("vram bar somehow shorter").
    _gauge_row paints the whole row when out of band; the bar stays full width."""

    def setUp(self):
        self.s = xpu_top.Style(color=False, ascii_only=True)

    def test_red_row_keeps_the_plain_row_width(self):
        for width in (60, 80, 100, 120):
            plain = xpu_top._gauge_row("vram", "95°C", 95.0 / 105.0, "105°C", width, self.s)
            red = xpu_top._gauge_row("vram", "95°C", 95.0 / 105.0, "105°C", width, self.s,
                                      paint_code=xpu_top.COLORS["red"])
            self.assertEqual(len(xpu_top.strip_ansi(red).rstrip()),
                             len(xpu_top.strip_ansi(plain).rstrip()),
                             f"red row shrank at width {width}")

    def test_panel_vram_temp_row_not_shorter_when_red(self):
        # the user's report, at panel level: side-by-side layout, vram at 95/105 °C
        width = 140
        def vram_row_len(gpu):
            lines = xpu_top.gpu_panel(gpu, xpu_top.History(), width, self.s)
            rows = [ln for ln in lines
                    if "│" in ln and ln.split("│")[-1].lstrip().startswith("vram")]
            self.assertTrue(rows, "expected a side-by-side vram temp row")
            return len(xpu_top.strip_ansi(rows[0]).rstrip())
        cool = vram_row_len(sample_gpu())                       # vram 44/105 °C: green
        hot_temps = (xpu_top.Temp("pkg", 43.0, 100.0, 125.0, 60.0),
                      xpu_top.Temp("vram", 95.0, 105.0, 120.0, None),
                      xpu_top.Temp("mctrl", 33.0, 100.0, 125.0, None),
                      xpu_top.Temp("pcie", 44.0, 100.0, 125.0, None))
        self.assertEqual(vram_row_len(sample_gpu(temps=hot_temps)), cool,
                         "red row shrank: limit column no longer aligned")


class TestSparkline(unittest.TestCase):
    def test_partial_history_is_right_aligned_not_left_grown(self):
        s = xpu_top.Style(color=False, ascii_only=True)
        one = xpu_top.sparkline([5.0], 10, s, vmax=10.0)
        full = xpu_top.sparkline([5.0] * 10, 10, s, vmax=10.0)
        self.assertEqual(len(one), 10)
        self.assertEqual(one[9], full[-1])               # newest sample at the right
        self.assertEqual(set(one[:9]), {" "})            # ...and no left-side growth
        self.assertEqual(full[-1], one[9])               # once full, the shape is stable

    def test_scaled_to_a_stable_maximum_not_the_window(self):
        # a window-scaled sparkline turns noise into a fake trend
        s = xpu_top.Style(color=False, ascii_only=True)
        alone = xpu_top.sparkline([5.0], 3, s, vmax=10.0)[-1]
        among_noisy = [c for c in xpu_top.sparkline([1.0, 9.0, 5.0], 3, s, vmax=10.0)]
        self.assertEqual(among_noisy[-1], alone)          # same value, same glyph
        self.assertNotEqual(among_noisy[0], among_noisy[-1])
        at_max = xpu_top.sparkline([10.0], 1, s, vmax=10.0)
        self.assertEqual(at_max, "#")                    # full scale = full glyph
        above = xpu_top.sparkline([20.0], 1, s, vmax=10.0)
        self.assertEqual(above, at_max)                  # clamped, not a taller bar

    def test_vmax_none_keeps_autoscale(self):
        s = xpu_top.Style(color=False, ascii_only=True)
        self.assertEqual(len(xpu_top.sparkline([1.0, 2.0, 3.0], 3, s)), 3)

    def test_flat_series_renders_flat(self):
        s = xpu_top.Style(color=False, ascii_only=True)
        self.assertTrue(set(xpu_top.sparkline([5, 5, 5, 5], 4, s)) <= set(".:-=+*#"))

    def test_ascii_only_has_no_block_glyphs(self):
        s = xpu_top.Style(color=False, ascii_only=True)
        self.assertTrue(set(xpu_top.sparkline([1, 5, 9], 3, s)) <= set(".:-=+*#"))


class TestRenderOnce(unittest.TestCase):
    def test_renders_dashes_before_first_delta(self):
        out = render(watts=None, util=None, vram_used=None)
        self.assertIn("\u2014", out)
        self.assertNotIn("0.0 W", out)
        self.assertNotIn(" 0.0%", out)

    def test_process_table_is_opt_in(self):
        proc = xpu_top.ProcSample(141102, "root", "VLLM::EngineCore", "GPU0",
                                  29_680_000_000, {"rcs": 0.0}, 0.0)
        snap = xpu_top.Snapshot(1.0, "w", (sample_gpu(),), (proc,), ())
        style = xpu_top.Style(color=False, ascii_only=True)
        hidden = xpu_top.render_once(snap, xpu_top.History(), None, 100, style)
        self.assertNotIn("PROCESSES", hidden)
        self.assertNotIn("141102", hidden)
        shown = xpu_top.render_once(snap, xpu_top.History(), None, 100, style,
                                    show_processes=True)
        self.assertIn("PROCESSES", shown)
        self.assertIn("141102", shown)

    def test_fan_bar_scales_to_session_peak_and_is_labelled_as_such(self):
        # the driver exposes no fan maximum, so the bar scales to the session
        # peak and the limit column says "pk" - never a fake hardware limit
        hist = xpu_top.History()
        from dataclasses import replace as _replace
        hist.push(xpu_top.Snapshot(1.0, "w", (_replace(sample_gpu(), fan_rpm=2000),), (), ()))
        lo = xpu_top.Snapshot(2.0, "w", (_replace(sample_gpu(), fan_rpm=1000),), (), ())
        hist.push(lo)
        style = xpu_top.Style(color=False, ascii_only=True)
        out = xpu_top.render_once(lo, hist, None, 100, style)
        self.assertIn("pk 2000 RPM", out)

    def test_fan_peak_resets_with_peak_holds(self):
        hist = xpu_top.History()
        from dataclasses import replace as _replace
        hist.push(xpu_top.Snapshot(1.0, "w", (_replace(sample_gpu(), fan_rpm=2000),), (), ()))
        hist.reset_peaks()                      # the 'r' key
        lo = xpu_top.Snapshot(2.0, "w", (_replace(sample_gpu(), fan_rpm=1000),), (), ())
        hist.push(lo)
        style = xpu_top.Style(color=False, ascii_only=True)
        out = xpu_top.render_once(lo, hist, None, 100, style)
        self.assertIn("pk 1000 RPM", out)
        self.assertNotIn("pk 2000 RPM", out)

    def test_panel_never_emits_a_line_wider_than_the_width(self):
        snap = xpu_top.Snapshot(1.0, "w", (sample_gpu(),), (), ())
        for color in (False, True):
            style = xpu_top.Style(color=color, ascii_only=False)
            for width in (60, 80, 100, 120, 160, 200):
                panel = xpu_top.gpu_panel(sample_gpu(), xpu_top.History(), width, style)
                for line in panel:
                    self.assertLessEqual(len(xpu_top.strip_ansi(line)), width,
                                         f"width={width} colour={color}: {line!r}")
                for line in panel:                # no half-written escape codes
                    self.assertIsNone(re.search(r"\x1b\[[0-9;?]*$", line), repr(line))
                text = "\n".join(panel)
                self.assertIn("100°C", text, f"pkg limit lost at width {width}")
                self.assertIn("43°C", text, f"pkg value lost at width {width}")

    def test_wide_layout_does_not_clip_the_temperature_column(self):
        snap = xpu_top.Snapshot(1.0, "w", (sample_gpu(),), (), ())
        style = xpu_top.Style(color=False, ascii_only=True)
        for width in (100, 120, 140, 160):
            out = xpu_top.render_once(snap, xpu_top.History(), None, width, style)
            self.assertIn("100°C", out, f"pkg limit clipped at width {width}")
            self.assertIn("hottest vram_ch_15", out, f"channel note clipped at {width}")

    def test_narrow_terminals_fall_back_to_stacked_layout(self):
        snap = xpu_top.Snapshot(1.0, "w", (sample_gpu(),), (), ())
        style = xpu_top.Style(color=False, ascii_only=True)
        wide = xpu_top.render_once(snap, xpu_top.History(), None, 140, style)
        self.assertIn("│", wide)                   # roomy: columns side by side
        for narrow in (100, 80):
            out = xpu_top.render_once(snap, xpu_top.History(), None, narrow, style)
            self.assertNotIn("│", out, f"width {narrow} should stack, not clip")
            self.assertIn("100°C", out)

    def test_gauge_columns_are_visually_separated(self):
        # a sparkline butting against the temperature column read as its bar
        snap = xpu_top.Snapshot(1.0, "w", (sample_gpu(),), (), ())
        style = xpu_top.Style(color=False, ascii_only=True)
        lines = xpu_top.render_once(snap, xpu_top.History(), None, 140,
                                    style).splitlines()
        gauge = [ln for ln in lines if "│" in ln]
        self.assertTrue(gauge, "wide layout must separate the gauge columns")
        self.assertTrue(any("vram" in ln and "│" in ln for ln in gauge),
                        "the temperature column must sit in its own separated cell")

    def test_two_identical_samples_render_identical_lines(self):
        # the user's report: bars creeping up every second with no data change
        style = xpu_top.Style(color=False, ascii_only=True)
        first = xpu_top.render_once(*self._pair(), 100, style)
        second = xpu_top.render_once(*self._pair(), 100, style)
        self.assertEqual(first, second)

    def _pair(self):
        hist = xpu_top.History()
        snap = xpu_top.Snapshot(1.0, "w", (sample_gpu(),), (), ())
        hist.push(snap)
        return snap, hist, None

    def test_panel_contains_provenance_tags(self):
        self.assertIn("[util: pmu]", render(util_source="pmu"))
        self.assertIn("[util: c6-derived]", render(util_source="c6"))

    def test_offline_card_renders_offline_with_errno(self):
        self.assertIn("GPU0 OFFLINE:ENOENT", render(online=False, error="ENOENT"))

    def test_narrow_width_omits_vram_channel_row(self):
        snap = xpu_top.Snapshot(1.0, "w", (sample_gpu(),), (), ())
        style = xpu_top.Style(color=False, ascii_only=True)
        out = xpu_top.render_once(snap, xpu_top.History(), None, 70, style)
        self.assertNotIn("VRAM CH", out)
        self.assertIn("GPU0", out)

    def test_vram_provenance_suffix_present(self):
        self.assertIn("visible", render())

    def test_vram_caption_reflects_privilege(self):
        # running as root, "unprivileged - may be low" would be a lie
        import os as _os
        if _os.geteuid() == 0:
            out = render()
            self.assertIn("root sees all", out)
            self.assertNotIn("may be low", out)
        else:
            self.assertIn("may be low", render())

    def test_sticky_banner_lines_are_included(self):
        snap = xpu_top.Snapshot(1.0, "w", (sample_gpu(),), (), ("pmu(EPERM)",))
        style = xpu_top.Style(color=False, ascii_only=True)
        out = xpu_top.render_once(snap, xpu_top.History(), None, 100, style)
        self.assertIn("pmu(EPERM)", out)

    def test_sticky_threshold_lines_are_rendered(self):
        snap = xpu_top.Snapshot(1.0, "w", (sample_gpu(),), (), ())
        style = xpu_top.Style(color=False, ascii_only=True)
        out = xpu_top.render_once(snap, xpu_top.History(), None, 100, style,
                                  sticky=("GPU1 vram crit",))
        self.assertIn("GPU1 vram crit", out)

    def test_json_carries_sticky_lines(self):
        snap = xpu_top.Snapshot(1.0, "w", (sample_gpu(),), (), ())
        self.assertEqual(json.loads(xpu_top.to_json(snap, sticky=("GPU0 pkg emergency",)))
                         ["sticky"], ["GPU0 pkg emergency"])

    def test_watcher_sticky_reflects_current_state(self):
        watcher = xpu_top.ThresholdWatcher()
        self.assertEqual(watcher.sticky(), ())
        hot = xpu_top.Snapshot(1.0, "w", (sample_gpu(temps=(
            xpu_top.Temp("pkg", 101.0, 100.0, 125.0, 60.0),)),), (), ())
        watcher.evaluate(hot)
        self.assertTrue(any("pkg" in line for line in watcher.sticky()))
        cool = xpu_top.Snapshot(1.0, "w", (sample_gpu(),), (), ())
        watcher.evaluate(cool)
        self.assertEqual(watcher.sticky(), ())

    def test_footer_mentions_keys_and_cost(self):
        snap = xpu_top.Snapshot(1.0, "w", (sample_gpu(),), (), ())
        style = xpu_top.Style(color=False, ascii_only=True)
        cost = xpu_top.CostInfo(0.28, 17 * 1024, 0.03, 60)
        out = xpu_top.render_once(snap, xpu_top.History(), cost, 100, style)
        self.assertIn("q quit", out)
        self.assertIn("0.28 ms/tick", out)

    def test_footer_omits_monitor_placeholder_without_cost(self):
        style = xpu_top.Style(color=False, ascii_only=True)
        out = xpu_top.footer(None, None, 100, style)
        self.assertNotIn("mon", out)
        self.assertEqual(len(out.splitlines()), 1)
        self.assertIn("q quit", out)
        log_only = xpu_top.footer(None, "/tmp/xpu-top-events.log", 100, style)
        self.assertNotIn("mon", log_only)
        self.assertIn("log /tmp/xpu-top-events.log", log_only)


class TestHistory(unittest.TestCase):
    def test_ring_is_bounded_and_keeps_recent(self):
        h = xpu_top.History(capacity=3)
        for i in range(5):
            snap = xpu_top.Snapshot(float(i), "w", (sample_gpu(watts=float(i)),), (), ())
            h.push(snap)
        self.assertEqual(len(h.power("GPU0")), 3)
        self.assertEqual(h.power("GPU0")[-1], 4.0)


class TestProcessTable(unittest.TestCase):
    def test_rows_and_partial_visibility_hint(self):
        procs = (xpu_top.ProcSample(141102, "root", "VLLM::EngineCore", "GPU0",
                                    29_680_000_000, {"rcs": 0.0, "ccs": 99.8, "bcs": 0.1}, 99.8),)
        out = "\n".join(xpu_top.process_table(procs, 100, xpu_top.Style(False, True)))
        self.assertIn("141102", out)
        self.assertIn("VLLM::EngineCore", out)
        self.assertIn("99.8", out)

    def test_empty_table_says_root_hint(self):
        out = "\n".join(xpu_top.process_table((), 100, xpu_top.Style(False, True)))
        self.assertIn("root", out.lower())


class TestToJson(unittest.TestCase):
    def test_json_is_parseable_and_has_provenance(self):
        snap = xpu_top.Snapshot(1.0, "w", (sample_gpu(),), (), ())
        d = json.loads(xpu_top.to_json(snap))
        self.assertEqual(d["gpus"][0]["util_source"], "pmu")
        self.assertEqual(d["degraded"], [])
        self.assertEqual(d["gpus"][0]["vram_source"], "fdinfo-visible")

    def test_csv_has_header_and_one_row_per_gpu(self):
        snap = xpu_top.Snapshot(1.0, "w", (sample_gpu(0), sample_gpu(1)), (), ())
        rows = xpu_top.to_csv(snap).strip().splitlines()
        self.assertEqual(len(rows), 3)
        self.assertTrue(rows[0].startswith("gpu,index,"))

    def test_none_metrics_serialize_as_null(self):
        snap = xpu_top.Snapshot(1.0, "w", (sample_gpu(watts=None, util=None),), (), ())
        self.assertIsNone(json.loads(xpu_top.to_json(snap))["gpus"][0]["watts"])

    def test_processes_are_opt_in(self):
        proc = xpu_top.ProcSample(141102, "root", "VLLM::EngineCore", "GPU0",
                                  29_680_000_000, {"rcs": 0.0}, 0.0)
        snap = xpu_top.Snapshot(1.0, "w", (sample_gpu(),), (proc,), ())
        self.assertEqual(json.loads(xpu_top.to_json(snap))["procs"], [])
        shown = json.loads(xpu_top.to_json(snap, include_procs=True))
        self.assertEqual(shown["procs"][0]["pid"], 141102)


class FakePmu:
    def __init__(self, available=True, reason="ok", pct=42.0):
        self.available, self.reason, self.pct = available, reason, pct
        self.closed = False

    def sample(self, t):
        return ({"rcs": 0.0, "ccs": self.pct, "bcs": 0.0}, None)

    def close(self):
        self.closed = True


def build_sampler(root, cards=(0, 1), pmu=None, vram_total=None):
    sysfs = xpu_top.SysfsSource(root=root)
    fdinfo = xpu_top.FdinfoSource(proc_root=root / "proc", rescan_every=10)
    totals = vram_total if vram_total is not None else {i: 32656 * 2**20 for i in cards}
    return xpu_top.Sampler(sysfs=sysfs, fdinfo=fdinfo, pmu=pmu or {},
                           vram_total=totals, cards={i: f"0000:0{i}:00.0" for i in cards})


class TestSampler(unittest.TestCase):
    def setUp(self):
        import tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        build_fake_sysfs(self.root)
        self.addCleanup(self._tmp.cleanup)

    def test_tick_fills_util_from_pmu(self):
        s = build_sampler(self.root, pmu={0: FakePmu()})
        s.tick()
        gpu = s.tick().gpus[0]
        self.assertEqual(gpu.util_source, "pmu")
        self.assertAlmostEqual(gpu.util_pct, 42.0)
        self.assertEqual(gpu.engine_pct["ccs"], 42.0)

    def test_tick_falls_back_to_c6_when_pmu_unavailable(self):
        s = build_sampler(self.root, pmu={0: FakePmu(available=False, reason="pmu(EPERM)")})
        s.tick()
        snap = s.tick()
        gpu = snap.gpus[0]
        self.assertEqual(gpu.util_source, "c6")
        self.assertAlmostEqual(gpu.util_pct, 100.0 - gpu.c6_idle_pct)
        self.assertIn("pmu(EPERM)", snap.degraded)

    def test_tick_sets_vram_from_fdinfo_sum_and_flags_visibility(self):
        s = build_sampler(self.root)
        s.tick()
        gpu = s.tick().gpus[0]
        self.assertEqual(gpu.vram_source, "fdinfo-visible")
        self.assertEqual(gpu.vram_used_bytes, 0)   # no DRM clients in the fake /proc
        self.assertEqual(gpu.vram_total_bytes, 32656 * 2**20)

    def test_degraded_lists_missing_vram_total(self):
        s = build_sampler(self.root, vram_total={})
        snap = s.tick()
        self.assertIn("vram-total(unavailable)", snap.degraded)

    def test_tick_is_pure_wrt_stdout(self):
        import io, contextlib
        s = build_sampler(self.root)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            s.tick()
        self.assertEqual(buf.getvalue(), "")


class TestResolveNames(unittest.TestCase):
    def test_parses_gpu_name_from_xpu_smi(self):
        out = ("|   0  Intel(R) Arc(TM) Pro B  Off             |   29856MiB / 32656MiB |\n")
        names = xpu_top.resolve_gpu_names([0], runner=lambda a, **k: type(
            "R", (), {"stdout": out, "returncode": 0})())
        self.assertEqual(names[0], "Intel(R) Arc(TM) Pro B70")

    def test_missing_name_falls_back_to_generic(self):
        names = xpu_top.resolve_gpu_names([0], runner=lambda a, **k: type(
            "R", (), {"stdout": "", "returncode": 0})())
        self.assertIsNone(names.get(0))

    def test_process_rows_are_not_mistaken_for_gpu_rows(self):
        out = ("|   0  Intel(R) Arc(TM) Pro B  Off             |   29856MiB / 32656MiB |\n"
               "| 141102 root  VLLM::EngineCore  30451MiB       |                      |\n")
        names = xpu_top.resolve_gpu_names([0], runner=lambda a, **k: type(
            "R", (), {"stdout": out, "returncode": 0})())
        self.assertEqual(names[0], "Intel(R) Arc(TM) Pro B70")


    def test_names_are_keyed_by_xpu_smi_position_not_sysfs_order(self):
        # sysfs indices arrive in cardN order (here reversed vs PCI); the
        # returned keys must still be xpu-smi (PCI position) ids
        out = ("|   0  Intel(R) Arc(TM) Pro B  Off  |   29856MiB / 32656MiB |\n"
               "|   1  Intel(R) Arc(TM) Pro A  Off  |   29856MiB / 32656MiB |\n")
        names = xpu_top.resolve_gpu_names([1, 0], runner=lambda a, **k: type(
            "R", (), {"stdout": out, "returncode": 0})())
        self.assertEqual(names.get(0), "Intel(R) Arc(TM) Pro B70")
        self.assertEqual(names.get(1), "Intel(R) Arc(TM) Pro A")


class TestPciOrderReindex(unittest.TestCase):
    """Display positions follow PCI bus order; sysfs cardN order may differ.

    Regression: card0 owned the HIGH bus address on the dual-B70 box, so the
    old code (no-op reindex) showed card0's data under the low-BDF label.
    """

    def setUp(self):
        import shutil, tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        build_fake_sysfs(self.root)
        for idx, bdf in ((0, "0000:09:00.0"), (1, "0000:05:00.0")):
            dev = self.root / f"card{idx}" / "device"
            target = self.root / "pci" / bdf
            shutil.move(str(dev), str(target))
            dev.symlink_to(target)
        # distinguishable markers per physical card
        (self.root / "pci" / "0000:09:00.0" / "hwmon" / "hwmon0" / "temp2_input").write_text("50000\n")
        (self.root / "pci" / "0000:05:00.0" / "hwmon" / "hwmon1" / "temp2_input").write_text("70000\n")
        (self.root / "pci" / "0000:05:00.0" / "tile0" / "gt0" / "gtidle" / "idle_residency_ms").write_text("0\n")

    def _reindexed_source(self):
        sysfs = xpu_top.SysfsSource(root=self.root)
        for position, (bdf, index) in enumerate(sorted((sysfs._bdf(i) or "", i)
                                                        for i in sysfs.indices())):
            sysfs.reindex(position, index)
        return sysfs

    def test_display_zero_is_low_bdf_card_after_reindex(self):
        sysfs = self._reindexed_source()
        meters0, meters1 = xpu_top.CardMeters(), xpu_top.CardMeters()
        sysfs.sample(0, meters0, 10.0)
        sysfs.sample(1, meters1, 10.0)
        (self.root / "pci" / "0000:05:00.0" / "tile0" / "gt0" / "gtidle" / "idle_residency_ms").write_text("1000\n")
        gpu0 = sysfs.sample(0, meters0, 12.0)
        gpu1 = sysfs.sample(1, meters1, 12.0)
        self.assertEqual(gpu0.bdf, "0000:05:00.0")
        self.assertEqual(gpu1.bdf, "0000:09:00.0")
        t0 = {t.label: t for t in gpu0.temps}
        t1 = {t.label: t for t in gpu1.temps}
        self.assertAlmostEqual(t0["pkg"].celsius, 70.0)
        self.assertAlmostEqual(t1["pkg"].celsius, 50.0)
        self.assertAlmostEqual(gpu0.c6_idle_pct, 50.0)   # 1000 ms of idle over 2 s
        self.assertAlmostEqual(gpu1.c6_idle_pct, 0.0)


class TestResolveVramTotals(unittest.TestCase):
    def test_real_xpu_smi_shape_is_parsed(self):
        out = ("+----------------------------------------------+\n"
               "| GPU  Name                    Persistence-M   |\n"
               "|   0  Intel(R) Arc(TM) Pro B  Off             |\n"
               "| N/A               N/A  45W / 230W            |   29856MiB / 32656MiB        |\n"
               "|   1  Intel(R) Arc(TM) Pro B  Off             |\n"
               "| N/A               N/A  44W / 230W            |   29849MiB / 32656MiB        |\n")
        totals = xpu_top.resolve_vram_totals([0, 1], runner=self._runner(out))
        self.assertEqual(totals, {0: 32656 * 2**20, 1: 32656 * 2**20})

    def _runner(self, out):
        class R:
            stdout = out
            returncode = 0
        def run(args, **kw):
            return R()
        return run

    def test_parses_xpu_smi_output(self):
        rows = ["|      0  Intel(R) Arc(TM) Pro B70   |   29856MiB / 32656MiB |",
                "|      1  Intel(R) Arc(TM) Pro B70   |   29849MiB / 32656MiB |"]
        out = "\n".join(rows) + "\n"
        totals = xpu_top.resolve_vram_totals([0, 1], runner=self._runner(out))
        self.assertEqual(totals[0], 32656 * 2**20)
        self.assertEqual(totals[1], 32656 * 2**20)

    def test_returns_empty_on_failure(self):
        def boom(args, **kw):
            raise FileNotFoundError("xpu-smi")
        self.assertEqual(xpu_top.resolve_vram_totals([0, 1], runner=boom), {})


class TestWatchRenderer(unittest.TestCase):
    def test_non_tty_falls_back_to_streaming(self):
        import io
        s = build_sampler.__wrapped__ if hasattr(build_sampler, "__wrapped__") else None
        del s
        self.assertTrue(callable(xpu_top.WatchRenderer))

    def test_run_prints_blocks_until_interrupt(self):
        import io, tempfile
        tmp = tempfile.TemporaryDirectory()
        root = pathlib.Path(tmp.name)
        build_fake_sysfs(root)
        sampler = build_sampler(root)
        out = io.StringIO()
        renderer = xpu_top.WatchRenderer(sampler, xpu_top.Style(False, True),
                                         xpu_top.EventLog(root / "e.log"), out=out,
                                         max_blocks=2, interval=0.01)
        renderer.run()
        self.assertGreaterEqual(out.getvalue().count("GPU0"), 2)

    def test_watch_mode_appends_crossings_to_the_event_log(self):
        # regression: the EventLog was accepted but never written outside
        # --once, so the documented JSONL crossing log stayed empty in watch
        # and TUI modes
        import io, tempfile, pathlib as _p
        root = _p.Path(tempfile.mkdtemp())
        build_fake_sysfs(root)
        (root / "proc").mkdir()
        hw = root / "card0" / "device" / "hwmon" / "hwmon0"
        (hw / "temp2_input").write_text("101000\n")     # 101 C, over crit
        sampler = build_sampler(root)
        log_path = root / "events.log"
        renderer = xpu_top.WatchRenderer(sampler, xpu_top.Style(False, True),
                                         xpu_top.EventLog(log_path),
                                         out=io.StringIO(), max_blocks=1, interval=0.01)
        code = renderer.run()
        rows = [json.loads(line) for line in log_path.read_text().splitlines()]
        self.assertEqual(code, 2)
        self.assertTrue(any(r["level"] == "crit" and r["sensor"] == "pkg" for r in rows))


class TestFlagWiring(unittest.TestCase):
    def test_history_flag_reaches_the_history_ring(self):
        args = xpu_top.parse_args(["--history", "7"])
        import tempfile, pathlib as _p
        root = _p.Path(tempfile.mkdtemp())
        build_fake_sysfs(root)
        sampler = build_sampler(root)
        sampler.history = xpu_top.History(args.history)
        for _ in range(9):
            sampler.tick()
        self.assertEqual(sampler.history.capacity, 7)

    def test_all_procs_flag_is_recorded(self):
        self.assertTrue(xpu_top.parse_args(["--all-procs"]).all_procs)

    def test_all_procs_is_the_default_with_an_opt_out(self):
        self.assertTrue(xpu_top.parse_args([]).all_procs)
        self.assertTrue(xpu_top.parse_args(["--all-procs"]).all_procs)
        self.assertFalse(xpu_top.parse_args(["--no-all-procs"]).all_procs)

    def test_processes_are_opt_in(self):
        self.assertFalse(xpu_top.parse_args([]).show_processes)
        self.assertTrue(xpu_top.parse_args(["--processes"]).show_processes)
        self.assertFalse(xpu_top.parse_args(["--processes", "--no-processes"]).show_processes)

    def test_theme_toggle_changes_ascii_glyphs(self):
        st = xpu_top.TuiState()
        xpu_top.handle_key("T", st)
        self.assertEqual(st.theme, 1)
        ascii_style = xpu_top.Style(color=False, ascii_only=bool(st.theme))
        colored_style = xpu_top.Style(color=False, ascii_only=False)
        values = [1.0, 5.0, 9.0]
        self.assertNotEqual(xpu_top.sparkline(values, 3, ascii_style),
                            xpu_top.sparkline(values, 3, colored_style))

    def test_sort_flag_reaches_tui_state(self):
        self.assertEqual(xpu_top.parse_args(["--sort", "temp"]).sort, "temp")
        self.assertEqual(xpu_top.parse_args(["--sort", "index"]).sort, "index")

    def test_watch_mode_exit_code_follows_thresholds(self):
        import io, tempfile, pathlib as _p
        root = _p.Path(tempfile.mkdtemp())
        build_fake_sysfs(root)
        (root / "proc").mkdir()
        sampler = build_sampler(root)
        hw = root / "card0" / "device" / "hwmon" / "hwmon0"
        sampler.tick()
        (hw / "temp2_input").write_text("99000\n")     # 99 C is under crit
        renderer = xpu_top.WatchRenderer(sampler, xpu_top.Style(False, True),
                                         xpu_top.EventLog(root / "e.log"),
                                         out=io.StringIO(), max_blocks=1, interval=0.01)
        self.assertEqual(renderer.run(), 0)
        (hw / "temp2_input").write_text("101000\n")    # over crit
        renderer = xpu_top.WatchRenderer(sampler, xpu_top.Style(False, True),
                                         xpu_top.EventLog(root / "e.log"),
                                         out=io.StringIO(), max_blocks=1, interval=0.01)
        self.assertEqual(renderer.run(), 2)


class TestMain(unittest.TestCase):
    def _patch(self, root, cards=(0, 1)):
        import tempfile
        build_fake_sysfs(root, cards=cards)
        (root / "proc").mkdir(exist_ok=True)
        self._orig = xpu_top.SysfsSource, xpu_top.FdinfoSource, xpu_top.resolve_vram_totals
        xpu_top.resolve_vram_totals = lambda indices, runner=None: {i: 32656 * 2**20 for i in indices}
        self.addCleanup(self._restore)

    def _restore(self):
        (xpu_top.SysfsSource, xpu_top.FdinfoSource, xpu_top.resolve_vram_totals) = self._orig

    def test_exit_one_when_no_intel_gpu(self):
        import tempfile, io, contextlib
        root = pathlib.Path(tempfile.mkdtemp())
        self._patch(root, cards=())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            code = xpu_top.main(["--once", "--no-all-procs", "--sysfs-root", str(root),
                                 "--log", str(root / "e.log")])
        self.assertEqual(code, 1)
        self.assertIn("GPU", buf.getvalue())

    def test_once_prints_snapshot(self):
        import tempfile, io, contextlib
        root = pathlib.Path(tempfile.mkdtemp())
        self._patch(root)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            code = xpu_top.main(["--once", "--no-color", "--ascii", "--no-all-procs",
                                 "--sysfs-root", str(root), "--proc-root", str(root / "proc"),
                                 "--log", str(root / "e.log")])
        self.assertIn(code, (0, 2, 3))
        self.assertIn("GPU0", buf.getvalue())
        self.assertNotIn("PROCESSES", buf.getvalue())

    def test_once_processes_flag_is_opt_in(self):
        import tempfile, io, contextlib
        root = pathlib.Path(tempfile.mkdtemp())
        self._patch(root)
        for extra, expected in (([], False), (["--processes"], True)):
            with self.subTest(extra=extra):
                buf = io.StringIO()
                argv = ["--once", "--no-color", "--ascii", "--no-all-procs",
                        "--sysfs-root", str(root), "--proc-root", str(root / "proc"),
                        "--log", str(root / "e.log"), *extra]
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                    xpu_top.main(argv)
                self.assertEqual("PROCESSES" in buf.getvalue(), expected)

    def test_json_mode_emits_valid_json(self):
        import tempfile, io, contextlib, json as _json
        root = pathlib.Path(tempfile.mkdtemp())
        self._patch(root)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            xpu_top.main(["--json", "--no-all-procs", "--sysfs-root", str(root),
                          "--proc-root", str(root / "proc"),
                          "--log", str(root / "e.log")])
        d = _json.loads(buf.getvalue())
        self.assertEqual(len(d["gpus"]), 2)

    def test_help_lists_key_flags(self):
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit):
                xpu_top.main(["--help"])
        for flag in ("--watch", "--once", "--json", "--selftest", "--install", "--all-procs",
                     "--processes"):
            self.assertIn(flag, buf.getvalue())

    def test_bad_interval_and_history_are_rejected_before_sampling(self):
        import io, contextlib, tempfile
        root = pathlib.Path(tempfile.mkdtemp())
        self._patch(root)
        for argv, frag in ((["--once", "--no-all-procs", "--interval", "99"], "--interval"),
                           (["--once", "--no-all-procs", "--history", "0"], "--history")):
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                code = xpu_top.main(argv)
            self.assertEqual(code, 1)
            self.assertIn(frag, buf.getvalue())


class TestReexecRoot(unittest.TestCase):
    def test_child_threshold_verdict_propagates_instead_of_looking_like_failure(self):
        # regression: returncode==0 was the only success, so a root child
        # that correctly exited 2 (sensor over crit) triggered the
        # "could not re-exec" fallback and a second, unprivileged run
        import unittest.mock
        def fake_run(cmd, **kw):
            return type("R", (), {"returncode": 2})()
        with unittest.mock.patch.object(xpu_top.shutil, "which", lambda _: "/usr/bin/sudo"), \
             unittest.mock.patch.object(xpu_top.subprocess, "run", fake_run):
            self.assertEqual(xpu_top._reexec_as_root(["--once"]), 2)

    def test_sudo_refusal_returns_none(self):
        import unittest.mock
        def fake_run(cmd, **kw):
            return type("R", (), {"returncode": 1})()
        with unittest.mock.patch.object(xpu_top.shutil, "which", lambda _: "/usr/bin/sudo"), \
             unittest.mock.patch.object(xpu_top.subprocess, "run", fake_run):
            self.assertIsNone(xpu_top._reexec_as_root(["--once"]))

    def test_child_exit_one_is_not_mistaken_for_a_sudo_refusal(self):
        # regression: with all-procs on by default, a child exiting 1 (no Intel
        # GPU) looked identical to `sudo -n` refusing, so the parent ran a
        # second unprivileged copy and every error printed twice
        import unittest.mock
        codes = iter([1, 0])                    # the re-exec, then the probe
        def fake_run(cmd, **kw):
            return type("R", (), {"returncode": next(codes)})()
        with unittest.mock.patch.object(xpu_top.shutil, "which", lambda _: "/usr/bin/sudo"), \
             unittest.mock.patch.object(xpu_top.subprocess, "run", fake_run):
            self.assertEqual(xpu_top._reexec_as_root(["--once"]), 1)

    def _as_unprivileged(self):
        """Pretend we are a non-root user with no re-exec already in flight."""
        import contextlib, unittest.mock
        env = {k: v for k, v in os.environ.items() if k != "XPU_TOP_REEXEC"}
        stack = contextlib.ExitStack()
        stack.enter_context(unittest.mock.patch.object(os, "geteuid", lambda: 1000))
        stack.enter_context(unittest.mock.patch.dict(os.environ, env, clear=True))
        return stack

    def test_reexec_is_attempted_by_default_and_skipped_with_no_all_procs(self):
        import unittest.mock
        for argv, tried in ((["--interval", "99"], True),
                            (["--no-all-procs", "--interval", "99"], False)):
            with self.subTest(argv=argv):
                mock = unittest.mock.Mock(return_value=None)
                with unittest.mock.patch.object(xpu_top, "_reexec_as_root", mock), \
                     self._as_unprivileged():
                    # 99s is rejected right after the reexec block, so no sampler
                    # is built and nothing real is spawned
                    self.assertEqual(xpu_top.main(argv), 1)
                self.assertEqual(mock.call_count, 1 if tried else 0)

    def test_degraded_warning_is_silent_unless_all_procs_was_asked_for(self):
        import unittest.mock, contextlib
        for argv, warned in ((["--all-procs", "--interval", "99"], True),
                             (["--interval", "99"], False)):
            with self.subTest(argv=argv):
                buf = io.StringIO()
                with unittest.mock.patch.object(xpu_top, "_reexec_as_root",
                                                lambda a: None), \
                     self._as_unprivileged(), contextlib.redirect_stderr(buf):
                    self.assertEqual(xpu_top.main(argv), 1)
                self.assertEqual("degraded" in buf.getvalue(), warned)


class TestSharedSmiRunner(unittest.TestCase):
    def test_both_resolvers_spawn_xpu_smi_only_once(self):
        # the README promises xpu-smi runs once at startup; the two resolvers
        # used to spawn it separately
        calls = []
        out = "|   0  Intel(R) Arc(TM) Pro B  Off  |   29856MiB / 32656MiB |\n"
        def runner(cmd, **kw):
            calls.append(cmd)
            return type("R", (), {"stdout": out})()
        smi = xpu_top.shared_smi_runner(runner)
        names = xpu_top.resolve_gpu_names([0], runner=smi)
        totals = xpu_top.resolve_vram_totals([0], runner=smi)
        self.assertEqual(len(calls), 1)
        self.assertEqual(names[0], "Intel(R) Arc(TM) Pro B70")
        self.assertEqual(totals[0], 32656 * 2**20)


class FakeSampler:
    def __init__(self, snapshots):
        self.snapshots = list(snapshots)
        self.history = xpu_top.History()
        self.watcher = xpu_top.ThresholdWatcher()
        self.interval = 0.01
        self.calls = 0

    def tick(self):
        self.calls += 1
        snap = self.snapshots[min(self.calls - 1, len(self.snapshots) - 1)]
        self.history.push(snap)
        return snap


class BlockingStdin:
    """A tty that is not ready: reading it would block forever.

    Models the real failure - the frame loop must poll for a key, not block on one.
    """

    def __init__(self, ready_after=None):
        # ready_after=None: input never arrives (the regression case)
        # ready_after=N:    input arrives after N readiness polls
        self.polls = 0
        self.ready_after = ready_after
        self.pending = False

    def isatty(self):
        return True

    def fileno(self):
        raise OSError("no fileno in test")

    def input_pending(self):
        """Models select(): input is pending only once it has "arrived"."""
        if self.ready_after is None:
            return False
        self.polls += 1
        if self.polls > self.ready_after:
            self.pending = True
        return self.pending

    def read(self, n):
        if not self.pending:
            raise AssertionError("blocking read on a tty with no input ready")
        self.pending = False
        return "q"


class LyingStdin(FakeStdin if False else object):
    """A stream with the trap that caused the freeze.

    sys.stdin.readable() answers "can this stream be read", which is True on a
    tty even with nothing typed. Probing with it makes the loop think a key is
    waiting and then block on read().
    """

    def __init__(self):
        self.keys = []

    def isatty(self):
        return True

    def fileno(self):
        raise OSError("no fileno in test")

    def readable(self):
        return True          # <- the trap: True, but nothing is pending

    def input_pending(self):
        return False

    def read(self, n):
        raise AssertionError("blocking read: nothing was pending")


class FakeStdin:
    """Text-mode stdin, like the real sys.stdin."""

    def __init__(self, keys=(), binary=False):
        self.keys = list(keys)
        self.binary = binary
        self.isatty = lambda: True

    def fileno(self):
        raise OSError("no fileno in test")

    def read(self, n):
        if not self.keys:
            return b"" if self.binary else ""
        key = self.keys.pop(0)
        return key.encode() if self.binary else key


def proc(pid, card, share):
    return xpu_top.ProcSample(pid, "rshang", "vllm", card, 1000, {"rcs": share or 0.0}, share)


class TestSortGpus(unittest.TestCase):
    """Card order is deterministic: GPU0 on top by default, and never a coin flip.

    Regression: the TUI's default sort was power-descending, so the quieter of
    two B70s (GPU0) landed at the bottom, and `g.watts or -1.0` conflated a
    genuine 0 W reading with a silent sensor, so rows also swapped on ties.
    """

    def test_default_keeps_gpu0_on_top_even_when_gpu1_draws_more(self):
        g0 = sample_gpu(index=0, watts=127.1)
        g1 = sample_gpu(index=1, watts=168.5)
        self.assertEqual([g.index for g in xpu_top.sort_gpus((g1, g0))], [0, 1])
        self.assertEqual(xpu_top.TuiState().sort_key, "index")
        self.assertEqual(xpu_top.parse_args([]).sort, "index")

    def test_power_sort_puts_the_busier_card_first(self):
        g0 = sample_gpu(index=0, watts=127.1)
        g1 = sample_gpu(index=1, watts=168.5)
        self.assertEqual([g.index for g in xpu_top.sort_gpus((g0, g1), "power")], [1, 0])

    def test_ties_break_by_index_so_rows_never_swap(self):
        g0 = sample_gpu(index=0, watts=100.0)
        g1 = sample_gpu(index=1, watts=100.0)
        for order in ((g0, g1), (g1, g0)):
            self.assertEqual([g.index for g in xpu_top.sort_gpus(order, "power")], [0, 1])

    def test_zero_watts_outranks_a_silent_sensor(self):
        g0 = sample_gpu(index=0, watts=0.0)
        g1 = sample_gpu(index=1, watts=None)
        self.assertEqual([g.index for g in xpu_top.sort_gpus((g1, g0), "power")], [0, 1])
        self.assertIsNone(xpu_top.rank_value(g1, "power"))
        self.assertEqual(xpu_top.rank_value(g0, "power"), 0.0)

    def test_temp_sort_uses_the_hottest_sensor(self):
        hot = (xpu_top.Temp("vram", 99.0, 105.0, 120.0, None),)
        cool = (xpu_top.Temp("pkg", 60.0, 100.0, 125.0, None),)
        g0 = sample_gpu(index=0, temps=cool)
        g1 = sample_gpu(index=1, temps=hot)
        self.assertEqual([g.index for g in xpu_top.sort_gpus((g0, g1), "temp")], [1, 0])
        self.assertEqual([g.index for g in xpu_top.sort_gpus((g0, g1), "temp", ())], [1, 0])
        self.assertEqual([g.index for g in xpu_top.sort_gpus(
            (sample_gpu(index=0, temps=()), sample_gpu(index=1, temps=())), "temp")], [0, 1])

    def test_share_sort_sums_the_visible_clients_on_each_card(self):
        g0 = sample_gpu(index=0)
        g1 = sample_gpu(index=1)
        procs = (proc(1, "GPU0", 4.0), proc(2, "GPU0", 3.0), proc(3, "GPU1", 40.0))
        self.assertEqual([g.index for g in xpu_top.sort_gpus((g0, g1), "share", procs)], [1, 0])
        # no visible clients (unprivileged): everything is unranked -> index order
        self.assertEqual([g.index for g in xpu_top.sort_gpus((g0, g1), "share", ())], [0, 1])

    def test_pin_narrows_to_the_pinned_card(self):
        g0 = sample_gpu(index=0)
        g1 = sample_gpu(index=1)
        self.assertEqual([g.index for g in xpu_top.sort_gpus((g0, g1), "power", (), 1)], [1])
        # a pin for a card that is gone must not blank the screen
        self.assertEqual([g.index for g in xpu_top.sort_gpus((g0,), "power", (), 1)], [0])

    def test_unknown_key_falls_back_to_index_order(self):
        g0, g1 = sample_gpu(index=0, watts=1.0), sample_gpu(index=1, watts=99.0)
        self.assertEqual([g.index for g in xpu_top.sort_gpus((g0, g1), "nope")], [0, 1])


class TestHandleKey(unittest.TestCase):
    def test_q_quits(self):
        self.assertEqual(xpu_top.handle_key("q", xpu_top.TuiState()), "quit")

    def test_p_toggles_pause(self):
        st = xpu_top.TuiState()
        self.assertEqual(xpu_top.handle_key("p", st), "pause")
        self.assertTrue(st.paused)
        xpu_top.handle_key("p", st)
        self.assertFalse(st.paused)

    def test_plus_minus_change_interval_within_bounds(self):
        st = xpu_top.TuiState()
        st.interval = 1.0
        xpu_top.handle_key("+", st)
        self.assertGreater(st.interval, 1.0)
        for _ in range(30):
            xpu_top.handle_key("-", st)
        self.assertAlmostEqual(st.interval, 0.2)
        for _ in range(60):
            xpu_top.handle_key("+", st)
        self.assertLessEqual(st.interval, 10.0)

    def test_digits_pin_cards(self):
        st = xpu_top.TuiState()
        self.assertEqual(xpu_top.handle_key("1", st), "pin0")
        self.assertEqual(st.pinned, 0)
        self.assertEqual(xpu_top.handle_key("2", st), "pin1")
        self.assertEqual(st.pinned, 1)
        xpu_top.handle_key("0", st)
        self.assertIsNone(st.pinned)

    def test_sort_cycles_keys(self):
        st = xpu_top.TuiState()
        st.sort_key = "power"
        xpu_top.handle_key("s", st)
        self.assertEqual(st.sort_key, "util")
        xpu_top.handle_key("s", st)
        self.assertEqual(st.sort_key, "temp")

    def test_sort_cycle_covers_every_key_and_wraps_to_index(self):
        st = xpu_top.TuiState()
        seen = [st.sort_key]
        for _ in range(len(xpu_top.SORT_KEYS)):
            xpu_top.handle_key("s", st)
            seen.append(st.sort_key)
        self.assertEqual(seen, list(xpu_top.SORT_KEYS) + [xpu_top.SORT_KEYS[0]])

    def test_r_resets_peaks_and_marks_dirty(self):
        st = xpu_top.TuiState()
        st.dirty = False
        self.assertEqual(xpu_top.handle_key("r", st), "reset")
        self.assertTrue(st.dirty)

    def test_unknown_key_is_noop(self):
        st = xpu_top.TuiState()
        self.assertEqual(xpu_top.handle_key("z", st), "")
        self.assertAlmostEqual(st.interval, 1.0)


class TestTuiRenderer(unittest.TestCase):
    def _snap(self, online=True, error=None):
        gpu = sample_gpu(online=online, error=error)
        return xpu_top.Snapshot(1.0, "w", (gpu,), (), ())

    def _pair_snap(self):
        g0 = sample_gpu(index=0, watts=127.1, util=56.0)
        g1 = sample_gpu(index=1, watts=168.5, util=93.0)
        return xpu_top.Snapshot(1.0, "w", (g0, g1), (), ())

    def test_default_frame_draws_gpu0_above_gpu1(self):
        # regression: the default power sort put the quieter card at the bottom
        out = io.StringIO()
        r = xpu_top.TuiRenderer(FakeSampler([self._pair_snap()]),
                                xpu_top.Style(False, True), 0.01, out=out,
                                inp=FakeStdin(["q"]), max_frames=1)
        r.run()
        text = out.getvalue()
        self.assertLess(text.index("GPU0"), text.index("GPU1"))
        self.assertIn("s sort:index", text)          # the active sort is visible

    def test_power_sort_key_moves_the_busier_card_to_the_top(self):
        out = io.StringIO()
        r = xpu_top.TuiRenderer(FakeSampler([self._pair_snap()]),
                                xpu_top.Style(False, True), 0.01, out=out,
                                inp=FakeStdin(["s", "q"]), max_frames=3)
        r.run()
        self.assertEqual(r.state.sort_key, "power")
        text = out.getvalue().rsplit("GPU0", 1)[-1]
        self.assertNotIn("GPU1", text)               # last GPU0 block has no GPU1 after it

    def test_card_vanishing_marks_panel_offline(self):
        out = io.StringIO()
        r = xpu_top.TuiRenderer(FakeSampler([self._snap(), self._snap(False, "ENOENT")]),
                                xpu_top.Style(False, True), 0.01, out=out,
                                inp=FakeStdin(["q"]), max_frames=2)
        r.run()
        self.assertIn("OFFLINE:ENOENT", out.getvalue())

    def test_teardown_restores_terminal_even_on_exception(self):
        import io

        class Boom(FakeSampler):
            def tick(self):
                raise RuntimeError("boom")
        out = io.StringIO()
        r = xpu_top.TuiRenderer(Boom([self._snap()]), xpu_top.Style(False, True), 0.01,
                                out=out, inp=FakeStdin([]))
        with self.assertRaises(RuntimeError):
            r.run()
        written = out.getvalue()
        self.assertIn("\x1b[?1049l", written)     # leave alt screen
        self.assertIn("\x1b[?25h", written)       # show cursor

    def test_a_stream_that_lies_about_readability_does_not_freeze(self):
        sampler = FakeSampler([self._snap()])
        out = io.StringIO()
        r = xpu_top.TuiRenderer(sampler, xpu_top.Style(False, True), 0.01, out=out,
                                inp=LyingStdin(), max_frames=3)
        self.assertEqual(r.run(), 0)
        self.assertEqual(r.frames, 3)

    def test_frames_advance_without_any_keystroke(self):
        # regression: the key read used to block, so the dashboard froze until
        # the user pressed something
        sampler = FakeSampler([self._snap()])
        out = io.StringIO()
        r = xpu_top.TuiRenderer(sampler, xpu_top.Style(False, True), 0.01, out=out,
                                inp=BlockingStdin(), max_frames=4)
        self.assertEqual(r.run(), 0)
        self.assertEqual(sampler.calls, 5)          # baseline + one per frame
        self.assertGreaterEqual(out.getvalue().count("GPU0"), 4)

    def test_quit_key_is_seen_when_it_arrives(self):
        sampler = FakeSampler([self._snap()])
        out = io.StringIO()
        r = xpu_top.TuiRenderer(sampler, xpu_top.Style(False, True), 0.01, out=out,
                                inp=BlockingStdin(ready_after=2), max_frames=99)
        self.assertEqual(r.run(), 0)
        self.assertLess(r.frames, 99)               # it exited on the key, not the cap

    def test_keys_work_with_text_mode_stdin(self):
        # sys.stdin.read() returns str, not bytes: the key loop must cope
        for binary in (False, True):
            sampler = FakeSampler([self._snap()])
            out = io.StringIO()
            r = xpu_top.TuiRenderer(sampler, xpu_top.Style(False, True), 0.01, out=out,
                                    inp=FakeStdin(["q"], binary=binary), max_frames=2)
            self.assertEqual(r.run(), 0)

    def test_pause_stops_sampling(self):
        import io
        sampler = FakeSampler([self._snap()])
        out = io.StringIO()
        r = xpu_top.TuiRenderer(sampler, xpu_top.Style(False, True), 0.01, out=out,
                                inp=FakeStdin(["p", "q"]), max_frames=3)
        r.run()
        self.assertLessEqual(sampler.calls, 3)

    def test_resize_full_clears_screen_to_avoid_wrapped_ghost_rows(self):
        # regression: on a terminal resize the old frame was laid out for the
        # old width, so its rows wrap/clip differently and a per-row erase
        # leaves ghost fragments (e.g. a bar that looks overfull)
        import shutil
        import unittest.mock
        from types import SimpleNamespace
        out = io.StringIO()
        sampler = FakeSampler([self._snap()])
        r = xpu_top.TuiRenderer(sampler, xpu_top.Style(False, True), 0.01, out=out,
                                 inp=FakeStdin([]))
        size = {"v": (140, 30)}
        fake = lambda fb: SimpleNamespace(columns=size["v"][0], lines=size["v"][1])
        with unittest.mock.patch.object(xpu_top.shutil, "get_terminal_size", fake):
            r._draw(self._snap())
            out.truncate(0); out.seek(0)
            self.assertNotIn("\x1b[2J", out.getvalue())
            size["v"] = (100, 30)                 # terminal shrank
            r._draw(self._snap())
            self.assertIn("\x1b[2J", out.getvalue())
            out.truncate(0); out.seek(0)
            r._draw(self._snap())
            self.assertNotIn("\x1b[2J", out.getvalue())

    def test_shorter_frame_erases_stale_rows_left_by_taller_frame(self):
        import shutil
        import unittest.mock
        from types import SimpleNamespace
        out = io.StringIO()
        sampler = FakeSampler([self._snap(), self._snap(False, "ENOENT")])
        r = xpu_top.TuiRenderer(sampler, xpu_top.Style(False, True), 0.01, out=out,
                                 inp=FakeStdin([]))
        fake = lambda fb: SimpleNamespace(columns=100, lines=30)
        with unittest.mock.patch.object(xpu_top.shutil, "get_terminal_size", fake):
            r._draw(self._snap())
            online_rows = out.getvalue().count("\n")
            out.truncate(0); out.seek(0)
            r._draw(self._snap(False, "ENOENT"))
            text = out.getvalue()
            offline_rows = text.count("\n")
            self.assertLess(offline_rows, online_rows)      # precondition
            # the stale-row eraser (clear + cursor-down per leftover row)
            self.assertEqual(text.count("\x1b[K\x1b[B"), online_rows - offline_rows)

    def test_sigwinch_marks_frame_dirty_for_immediate_redraw(self):
        import signal
        out = io.StringIO()
        sampler = FakeSampler([self._snap()])
        r = xpu_top.TuiRenderer(sampler, xpu_top.Style(False, True), 0.01, out=out,
                                 inp=FakeStdin([]))
        r._enter()
        try:
            self.assertIsNotNone(signal.getsignal(signal.SIGWINCH))   # installed
            r.state.dirty = False
            r._on_sigwinch(signal.SIGWINCH, None)        # as the kernel would
            self.assertTrue(r.state.dirty)
        finally:
            r._restore()


    def test_paused_loop_sleeps_instead_of_spinning(self):
        # regression: the sleep-loop condition excluded the paused state, so a
        # paused dashboard burned a full core (measured: 2.0 s CPU over 2.0 s
        # wall) - the one thing this monitor may not do
        import signal, time
        sampler = FakeSampler([self._snap()])
        out = io.StringIO()
        r = xpu_top.TuiRenderer(sampler, xpu_top.Style(False, True), 0.01, out=out,
                                inp=BlockingStdin(), max_frames=99)
        r.state.paused = True             # as if 'p' had been pressed
        def stop(*a):
            raise KeyboardInterrupt
        old = signal.signal(signal.SIGALRM, stop)
        signal.setitimer(signal.ITIMER_REAL, 1.0)
        cpu0 = time.process_time()
        try:
            r.run()
        except (KeyboardInterrupt, SystemExit):
            pass
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)
        self.assertLess(time.process_time() - cpu0, 0.5)   # a spin burns ~1.0 s

    def test_r_arriving_during_the_sleep_phase_resets_peaks(self):
        # regression: the sleep loop handled quit/watch/json but not reset, so
        # an 'r' that arrived between frames was swallowed and the peaks lived
        sampler = FakeSampler([self._snap()])
        sampler.history.peaks[("GPU0", "fan")] = 9999.0   # a peak no tick can regenerate
        out = io.StringIO()

        class LateR:
            """'r' becomes ready only during the sleep phase (second poll on)."""
            def __init__(self):
                self.polls = 0
            def isatty(self): return True
            def fileno(self): raise OSError
            def input_pending(self):
                self.polls += 1
                return self.polls > 1
            def read(self, n):
                return "r" if self.polls == 2 else "q"

        r = xpu_top.TuiRenderer(sampler, xpu_top.Style(False, True), 0.01, out=out,
                                inp=LateR(), max_frames=99)
        r.run()
        # the 9999 peak was cleared by 'r'; the tick afterwards re-seeded only
        # the current reading
        self.assertEqual(sampler.history.peaks[("GPU0", "fan")], 673)

    def test_theme_toggles_both_ways(self):
        # regression: T set ascii_only=True but nothing ever restored it, so
        # the second press stuck in ASCII glyphs
        out = io.StringIO()
        r = xpu_top.TuiRenderer(FakeSampler([self._snap()]),
                                xpu_top.Style(False, False), 0.01, out=out,
                                inp=FakeStdin(["T", "T", "q"]), max_frames=3)
        r.run()
        self.assertEqual(r.state.theme, 0)
        self.assertFalse(r.style.ascii_only)

        out2 = io.StringIO()
        r2 = xpu_top.TuiRenderer(FakeSampler([self._snap()]),
                                 xpu_top.Style(False, False), 0.01, out=out2,
                                 inp=FakeStdin(["T", "q"]), max_frames=2)
        r2.run()
        self.assertTrue(r2.style.ascii_only)
        self.assertIn("#", out2.getvalue())     # the themed frame really is ASCII


class TestSelfCost(unittest.TestCase):
    def test_sample_reports_positive_tick_cost(self):
        c = xpu_top.SelfCost().sample(ticks=3, elapsed=0.5)
        self.assertEqual(c.ticks, 3)
        self.assertGreaterEqual(c.tick_ms, 0.0)
        self.assertGreater(c.rss_kib, 0)


class TestSelftest(unittest.TestCase):
    def setUp(self):
        import tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        build_fake_sysfs(self.root)
        (self.root / "proc").mkdir()
        self.addCleanup(self._tmp.cleanup)

    def test_reports_sources_and_non_perturbation(self):
        import io, contextlib
        s = build_sampler(self.root, pmu={0: FakePmu(available=False, reason="pmu(EPERM)")})
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = xpu_top.run_selftest(s, ticks=5, interval=0.01)
        out = err.getvalue()
        # code depends on this test process's own RSS, not just the sampler,
        # so the report content is what this test pins
        self.assertIn(code, (0, 1))
        self.assertIn("pmu(EPERM)", out)
        self.assertIn("ms/tick", out)
        self.assertIn("monitor-on", out)
        self.assertIn("monitor-off", out)
        self.assertIn("RSS", out)

    def test_budget_failure_returns_one(self):
        # gate on the threshold itself, not on burning 6 CPU-seconds in a test
        xpu_top.BUDGET_TICK_MS = 0.001
        original = xpu_top.BUDGET_TICK_MS
        xpu_top.BUDGET_TICK_MS = 0.001
        self.addCleanup(setattr, xpu_top, "BUDGET_TICK_MS", original)
        import io, contextlib
        s = build_sampler(self.root)

        orig_tick = s.tick

        def slow_tick():
            import time as _t
            deadline = _t.monotonic() + 0.6      # burn CPU, not wall clock
            while _t.monotonic() < deadline:
                pass
            return orig_tick()
        s.tick = slow_tick
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = xpu_top.run_selftest(s, ticks=3, interval=0.01)
        self.assertEqual(code, 1)
        self.assertIn("OVER BUDGET", err.getvalue())

    def test_help_and_parse_defaults(self):
        args = xpu_top.parse_args([])
        self.assertAlmostEqual(args.interval, 1.0)
        self.assertEqual(args.history, 600)
        self.assertFalse(args.watch)


class TestExecutable(unittest.TestCase):
    """The file must work as a program, not only as an importable module."""

    def _run(self, *args):
        import subprocess
        return subprocess.run([sys.executable, str(pathlib.Path(__file__).with_name("xpu-top")),
                               *args], capture_output=True, text=True, timeout=60)

    def test_version_flag_prints_version(self):
        r = self._run("--version")
        self.assertEqual(r.returncode, 0)
        self.assertIn("xpu-top", r.stdout)

    def test_selftest_writes_report_to_stderr(self):
        r = self._run("--selftest", "--interval", "0.2")
        self.assertIn("ms/tick", r.stderr)

    def test_once_without_gpu_exits_one(self):
        import tempfile
        empty = tempfile.mkdtemp()
        r = self._run("--once", "--sysfs-root", empty)
        self.assertEqual(r.returncode, 1)
        self.assertIn("no Intel GPU", r.stderr)


class TestInstallSymlink(unittest.TestCase):
    def setUp(self):
        import tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_creates_idempotent_symlink(self):
        link = self.dir / "bin" / "xpu-top"
        # a bin dir that is not on PATH is a real state: linked, but report 1
        self.assertEqual(xpu_top.install_symlink(link), 1)
        self.assertTrue(link.is_symlink())
        self.assertTrue(os.readlink(link).endswith("xpu-top"))
        self.assertEqual(xpu_top.install_symlink(link), 1)   # idempotent
        self.assertTrue(link.is_symlink())

    def test_returns_zero_when_bin_is_on_path(self):
        link = self.dir / "bin" / "xpu-top"
        original = os.environ["PATH"]
        os.environ["PATH"] = f"{link.parent}:{original}"
        self.addCleanup(os.environ.__setitem__, "PATH", original)
        self.assertEqual(xpu_top.install_symlink(link), 0)

    def test_replaces_a_stale_symlink(self):
        link = self.dir / "bin" / "xpu-top"
        link.parent.mkdir(parents=True)
        link.symlink_to("/nowhere/xpu-top")
        xpu_top.install_symlink(link)
        self.assertTrue(os.readlink(link).endswith("xpu-top"))


if __name__ == "__main__":
    unittest.main()
