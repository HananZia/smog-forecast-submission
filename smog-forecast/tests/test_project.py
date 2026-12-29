"""Automated checks. Run from the project folder:  python -m unittest tests.test_project -v"""
import os, sys, unittest
from unittest import mock
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import improve
from build_dataset import clean_hourly, daily_pm25, build, embassy_daily
from train import load, split, score, TRAIN_END, VAL_END


def hours(values, start="2024-01-01"):
    return pd.DataFrame({"time": pd.date_range(start, periods=len(values), freq="h"), "pm25": values})


class Cleaning(unittest.TestCase):
    def test_impossible_values_removed(self):
        out = clean_hourly(hours([-5.0, 0.0, 50.0, 2000.0, 60.0])).pm25
        self.assertEqual(out.notna().sum(), 2)

    def test_frozen_sensor_removed(self):
        out = clean_hourly(hours([80.0] * 6 + [90.0])).pm25
        self.assertEqual(out.notna().sum(), 1)

    def test_five_equal_values_are_kept(self):
        self.assertEqual(clean_hourly(hours([80.0] * 5)).pm25.notna().sum(), 5)

    def test_day_with_17_hours_is_rejected(self):
        self.assertTrue(np.isnan(daily_pm25(hours([50.0 + i for i in range(17)])).iloc[0]))

    def test_day_with_18_hours_is_accepted(self):
        self.assertFalse(np.isnan(daily_pm25(hours([50.0 + i for i in range(18)])).iloc[0]))


class NoLeakage(unittest.TestCase):
    def test_changing_the_future_does_not_change_past_features(self):
        pm = embassy_daily()
        cut = pd.Timestamp("2024-06-01")
        changed = pm.copy()
        changed[changed.index > cut] = 999.0
        a, b = build(pm), build(changed)
        cols = [c for c in a.columns if not c.startswith("target_")]
        pd.testing.assert_frame_equal(a.loc[:cut, cols], b.loc[:cut, cols])

    def test_target_is_the_next_day(self):
        d = load("embassy")
        day = d.index[d.target_24h.notna()][10]
        self.assertAlmostEqual(d.target_24h[day], d.pm25_today[day + pd.Timedelta(days=1)], places=6)

    def test_splits_do_not_overlap_in_time(self):
        for h, k in (("24h", 1), ("48h", 2)):
            train, val, test = split(load("embassy"), h)
            step = pd.Timedelta(days=k)
            self.assertLessEqual((train.index + step).max(), TRAIN_END)
            self.assertGreater((val.index + step).min(), TRAIN_END)
            self.assertLessEqual((val.index + step).max(), VAL_END)
            self.assertGreater((test.index + step).min(), VAL_END)


class NoLeakageVersion2(unittest.TestCase):
    CUT = pd.Timestamp("2024-06-01 23:59")

    def test_recent_hours_ignore_the_future(self):
        real = improve.clean_hourly

        def altered(df):
            out = real(df)
            out.loc[out.time > self.CUT, "pm25"] = 999.0
            return out

        before = improve.recent_hours("embassy")
        with mock.patch.object(improve, "clean_hourly", altered):
            after = improve.recent_hours("embassy")
        pd.testing.assert_frame_equal(before.loc[:self.CUT], after.loc[:self.CUT])

    def test_fire_transport_ignores_the_future(self):
        real = pd.read_csv

        def altered(path, *args, **kwargs):
            df = real(path, *args, **kwargs)
            if str(path).endswith("fires.csv"):
                df.loc[df.acq_date > self.CUT, "frp"] *= 10
            if str(path).endswith("weather.csv"):
                df.loc[df.time > self.CUT, "wind_direction_10m"] = 0
            return df

        before = improve.fire_transport()
        with mock.patch.object(pd, "read_csv", altered):
            after = improve.fire_transport()
        pd.testing.assert_frame_equal(before.loc[:self.CUT], after.loc[:self.CUT])


class Scoring(unittest.TestCase):
    def test_metrics_on_a_hand_worked_example(self):
        dates = pd.date_range("2024-11-01", periods=4)
        s = score([100, 200, 300, 400], [110, 190, 320, 200], dates)
        self.assertEqual(s["MAE"], 60)
        self.assertEqual(s["hazard_recall"], 0.5)
        self.assertEqual(s["hazard_precision"], 1.0)


if __name__ == "__main__":
    unittest.main()
