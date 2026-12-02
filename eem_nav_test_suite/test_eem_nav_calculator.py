"""Unit tests for the stateless ETF NAV calculator and programmatic CSV readers."""

from __future__ import annotations

import io
import os
import unittest

import pandas as pd

from eem_nav_calculator import (
    calculate_nav,
    read_basket_quantities,
    read_constituent_prices,
    read_corporate_actions,
    read_fx_rates,
    read_published_nav,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_scenario_dfs(folder: str, target_date: str = "2026-11-27") -> tuple[pd.DataFrame, ...]:
    path = os.path.join(BASE_DIR, folder)
    return (
        read_basket_quantities(os.path.join(path, "basket_quantities.csv"), as_of_date=target_date),
        read_constituent_prices(os.path.join(path, "constituent_prices.csv"), as_of_date=target_date),
        read_fx_rates(os.path.join(path, "fx_rates.csv"), as_of_date=target_date),
        read_corporate_actions(os.path.join(path, "corporate_actions.csv"), up_to_date=target_date),
        read_published_nav(os.path.join(path, "published_nav.csv"), as_of_date=target_date),
    )


class TestStatelessEEMNavCalculator(unittest.TestCase):
    """Test suite verifying programmatic CSV readers and pure DataFrame NAV calculation."""

    def test_programmatic_reader_from_arbitrary_buffer_and_date(self) -> None:
        """read_basket_quantities reads from a StringIO buffer and filters by date."""
        csv_buf = io.StringIO(
            "As Of Date,Ticker,Quantity,Currency,Location,Asset Class,Market Value\n"
            "2026-11-26,0700,10000000,HKD,China,Equity,500000000\n"
            "2026-11-27,0700,12500000,HKD,China,Equity,625000000\n"
        )
        df_t0 = read_basket_quantities(csv_buf, as_of_date="2026-11-27")
        self.assertEqual(len(df_t0), 1)
        self.assertEqual(df_t0.loc[0, "ticker"], "0700")
        self.assertEqual(df_t0.loc[0, "Quantity"], 12500000)

    def test_stateless_does_not_mutate_input_dataframes(self) -> None:
        """Calling calculate_nav leaves caller-supplied DataFrames unchanged."""
        b_df, p_df, f_df, ca_df, pub_df = _load_scenario_dfs("test_3_stock_split_unadjusted_qty")
        b_before = b_df.copy(deep=True)
        p_before = p_df.copy(deep=True)

        _ = calculate_nav(b_df, p_df, f_df, ca_df, pub_df, target_date="2026-11-27", fx_fixing="NY4PM")
        pd.testing.assert_frame_equal(b_df, b_before)
        pd.testing.assert_frame_equal(p_df, p_before)

    def test_01_dividend_without_cash_in_basket(self) -> None:
        b_df, p_df, f_df, ca_df, pub_df = _load_scenario_dfs("test_1_div_no_cash")
        res = calculate_nav(b_df, p_df, f_df, ca_df, pub_df, target_date="2026-11-27", fv_countries=set(), fx_fixing="NY4PM")
        self.assertAlmostEqual(res["div_receivable_usd"], 13_883_400.00, places=2)
        self.assertAlmostEqual(res["calc_nav"], res["published_nav"], places=4)

    def test_02_fv_specific_country_and_ny_fx(self) -> None:
        b_df, p_df, f_df, ca_df, pub_df = _load_scenario_dfs("test_2_fv_country_ny_fx")
        res = calculate_nav(b_df, p_df, f_df, ca_df, pub_df, target_date="2026-11-27", fv_countries={"South Korea"}, fx_fixing="NY4PM")
        self.assertEqual(res["div_receivable_usd"], 0.0)
        self.assertAlmostEqual(res["calc_nav"], res["published_nav"], places=4)

    def test_03_stock_split_unadjusted_basket_quantity(self) -> None:
        b_df, p_df, f_df, ca_df, pub_df = _load_scenario_dfs("test_3_stock_split_unadjusted_qty")
        res = calculate_nav(b_df, p_df, f_df, ca_df, pub_df, target_date="2026-11-27", fv_countries=set(), fx_fixing="NY4PM")
        df = res["detail_df"].set_index("ticker")
        self.assertEqual(df.loc["2330", "raw_quantity"], 90_000_000)
        self.assertEqual(df.loc["2330", "effective_quantity"], 900_000_000)
        self.assertAlmostEqual(res["calc_nav"], res["published_nav"], places=4)

    def test_04_dividend_and_split_same_ticker(self) -> None:
        b_df, p_df, f_df, ca_df, pub_df = _load_scenario_dfs("test_4_div_and_split_same_ticker")
        res = calculate_nav(b_df, p_df, f_df, ca_df, pub_df, target_date="2026-11-27", fv_countries=set(), fx_fixing="WMCO")
        df = res["detail_df"].set_index("ticker")
        self.assertEqual(df.loc["1211", "effective_quantity"], 75_000_000)
        self.assertAlmostEqual(res["div_receivable_usd"], 5_206_680.00, places=2)
        self.assertAlmostEqual(res["calc_nav"], res["published_nav"], places=4)

    def test_05_combined_edge_cases_across_tickers(self) -> None:
        b_df, p_df, f_df, ca_df, pub_df = _load_scenario_dfs("test_5_combined_multi_ticker")
        res = calculate_nav(b_df, p_df, f_df, ca_df, pub_df, target_date="2026-11-27", fv_countries={"South Korea"}, fx_fixing="NY4PM")
        self.assertAlmostEqual(res["div_receivable_usd"], 19_089_675.00, places=2)
        self.assertAlmostEqual(res["calc_nav"], res["published_nav"], places=4)

    def test_06_cash_and_stock_merger_consideration(self) -> None:
        b_df, p_df, f_df, ca_df, pub_df = _load_scenario_dfs("test_6_cash_and_stock_merger")
        res = calculate_nav(b_df, p_df, f_df, ca_df, pub_df, target_date="2026-11-27", fv_countries=set(), fx_fixing="WMCO")
        df = res["detail_df"].set_index("ticker")
        self.assertEqual(df.loc["1211", "effective_quantity"], 0.0)
        self.assertEqual(df.loc["ACQ1", "effective_quantity"], 4_500_000.0)
        self.assertAlmostEqual(res["deal_cash_receivable_usd"], 163_914_000.00, places=2)
        self.assertAlmostEqual(res["calc_nav"], res["published_nav"], places=4)

    def test_07_fractional_share_cash_in_lieu(self) -> None:
        b_df, p_df, f_df, ca_df, pub_df = _load_scenario_dfs("test_7_fractional_cash_in_lieu")
        res = calculate_nav(b_df, p_df, f_df, ca_df, pub_df, target_date="2026-11-27", fv_countries=set(), fx_fixing="NY4PM")
        self.assertAlmostEqual(res["deal_cash_receivable_usd"], (1.0 / 3.0) * 620.00 * 0.12855, places=2)
        self.assertAlmostEqual(res["calc_nav"], res["published_nav"], places=4)

    def test_08_halted_target_fair_value_override(self) -> None:
        b_df, p_df, f_df, ca_df, pub_df = _load_scenario_dfs("test_8_halted_target_fv_override")
        res = calculate_nav(b_df, p_df, f_df, ca_df, pub_df, target_date="2026-11-27", fv_countries=set(), fx_fixing="NY4PM")
        df = res["detail_df"].set_index("ticker")
        self.assertEqual(df.loc["1211", "effective_local_price"], 288.00)
        self.assertAlmostEqual(res["calc_nav"], res["published_nav"], places=4)

    def test_09_cross_border_ma_fx_and_settlement_lag(self) -> None:
        b_df, p_df, f_df, ca_df, pub_df = _load_scenario_dfs("test_9_cross_border_ma_fx_lag")
        res = calculate_nav(b_df, p_df, f_df, ca_df, pub_df, target_date="2026-11-27", fv_countries=set(), fx_fixing="WMCO")
        self.assertAlmostEqual(res["deal_cash_receivable_usd"], 195_120_000.00, places=2)
        self.assertAlmostEqual(res["calc_nav"], res["published_nav"], places=4)

    def test_10_spinoff_and_combined_ma_events(self) -> None:
        b_df, p_df, f_df, ca_df, pub_df = _load_scenario_dfs("test_10_spinoff_and_combined_ma")
        res = calculate_nav(b_df, p_df, f_df, ca_df, pub_df, target_date="2026-11-27", fv_countries={"South Korea"}, fx_fixing="WMCO")
        self.assertAlmostEqual(res["calc_nav"], res["published_nav"], places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
