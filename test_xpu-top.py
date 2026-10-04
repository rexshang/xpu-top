import importlib.machinery, importlib.util, pathlib, sys, unittest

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


if __name__ == "__main__":
    unittest.main()
