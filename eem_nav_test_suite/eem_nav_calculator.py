"""Stateless ETF NAV Calculator & Programmatic CSV Readers.

This module separates I/O from NAV calculation:
  - Programmatic readers (`read_basket_quantities`, `read_constituent_prices`,
    `read_fx_rates`, `read_corporate_actions`, `read_published_nav`) accept any
    file-like object, path, or data source and filter by date where applicable.
  - Pure, stateless DataFrame transformation functions handle each valuation concern:
      1. `apply_splits_and_ma`: stock splits, cash/stock mergers, fractional CIL,
         and spin-offs.
      2. `resolve_local_prices`: trading-halt FV overrides vs. country FV vs.
         local closing prices.
      3. `compute_holdings_market_value`: FX conversion (`WMCO` or `NY4PM`) and
         constituent USD market values.
      4. `compute_dividend_and_deal_receivables`: unsettled cash dividends and
         unsettled deal/CIL cash receivables.
      5. `calculate_nav`: orchestrates the pure DataFrame steps without mutating
         caller DataFrames or touching disk/global state.
"""

from __future__ import annotations

import io
import os
from typing import BinaryIO, TextIO, Union

import numpy as np
import pandas as pd

DataSource = Union[str, os.PathLike[str], TextIO, BinaryIO, io.StringIO, io.BytesIO]

BASKET_DTYPES = {"As Of Date": str, "Ticker": str}
PRICES_DTYPES = {"as_of_date": str, "ticker": str}
FX_DTYPES = {"as_of_date": str, "currency": str}
CA_DTYPES = {
    "ex_date": str,
    "pay_date": str,
    "ticker": str,
    "acquirer_or_spinoff_ticker": str,
    "currency": str,
    "deal_currency": str,
}
PUB_NAV_DTYPES = {"as_of_date": str}


def _parse_bool(val: object, default: bool = False) -> bool:
    """Safely parse boolean flags from scalar values."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    return str(val).strip().lower() in ("true", "1", "yes", "y")


def _safe_float(val: object, default: float = 0.0) -> float:
    """Safely convert scalar values to float, treating blanks/NaNs as `default`."""
    if val is None:
        return default
    s = str(val).strip()
    if s == "" or s.lower() in ("nan", "none", "null"):
        return default
    return float(s)


def _load_csv_source(
    source: DataSource,
    dtype: dict[str, type] | None = None,
    keep_default_na: bool = True,
) -> pd.DataFrame:
    """Read a CSV from a path, path-like object, or any file/buffer/string source."""
    if isinstance(source, str) and "\n" not in source and not os.path.exists(source):
        # Allow passing raw CSV string content directly in memory if needed
        buf = io.StringIO(source)
        return pd.read_csv(buf, dtype=dtype, keep_default_na=keep_default_na)
    return pd.read_csv(source, dtype=dtype, keep_default_na=keep_default_na)


def read_basket_quantities(
    source: DataSource,
    as_of_date: str | None = None,
) -> pd.DataFrame:
    """Read basket quantities from an arbitrary source, optionally filtered to `as_of_date`.

    Parameters
    ----------
    source : DataSource
        File path, `os.PathLike`, file handle, `StringIO`/`BytesIO`, or raw CSV string.
    as_of_date : str | None, default None
        If provided (YYYY-MM-DD), filter rows to `As Of Date == as_of_date`.

    Returns
    -------
    pd.DataFrame
        Normalized basket DataFrame with a standardized `as_of_date` and `ticker` column.
    """
    df = _load_csv_source(source, dtype=BASKET_DTYPES, keep_default_na=True).copy()
    if "As Of Date" in df.columns:
        df["as_of_date"] = df["As Of Date"].astype(str).str.strip()
    elif "as_of_date" in df.columns:
        df["as_of_date"] = df["as_of_date"].astype(str).str.strip()

    if "Ticker" in df.columns:
        df["ticker"] = df["Ticker"].astype(str).str.strip()
    elif "ticker" in df.columns:
        df["ticker"] = df["ticker"].astype(str).str.strip()

    if as_of_date is not None and "as_of_date" in df.columns:
        df = df[df["as_of_date"] == str(as_of_date).strip()].copy()

    return df.reset_index(drop=True)


def read_constituent_prices(
    source: DataSource,
    as_of_date: str | None = None,
) -> pd.DataFrame:
    """Read constituent prices from an arbitrary source, optionally filtered to `as_of_date`."""
    df = _load_csv_source(source, dtype=PRICES_DTYPES, keep_default_na=True).copy()
    if "as_of_date" in df.columns:
        df["as_of_date"] = df["as_of_date"].astype(str).str.strip()
    if "ticker" in df.columns:
        df["ticker"] = df["ticker"].astype(str).str.strip()
    if as_of_date is not None and "as_of_date" in df.columns:
        df = df[df["as_of_date"] == str(as_of_date).strip()].copy()
    return df.reset_index(drop=True)


def read_fx_rates(
    source: DataSource,
    as_of_date: str | None = None,
) -> pd.DataFrame:
    """Read FX fixing rates from an arbitrary source, optionally filtered to `as_of_date`."""
    df = _load_csv_source(source, dtype=FX_DTYPES, keep_default_na=True).copy()
    if "as_of_date" in df.columns:
        df["as_of_date"] = df["as_of_date"].astype(str).str.strip()
    if "currency" in df.columns:
        df["currency"] = df["currency"].astype(str).str.strip()
    if as_of_date is not None and "as_of_date" in df.columns:
        df = df[df["as_of_date"] == str(as_of_date).strip()].copy()
    return df.reset_index(drop=True)


def read_corporate_actions(
    source: DataSource,
    up_to_date: str | None = None,
) -> pd.DataFrame:
    """Read corporate actions from an arbitrary source, optionally filtered to `ex_date <= up_to_date`."""
    df = _load_csv_source(source, dtype=CA_DTYPES, keep_default_na=False).copy()
    if "ex_date" in df.columns:
        df["ex_date"] = df["ex_date"].astype(str).str.strip()
    if "ticker" in df.columns:
        df["ticker"] = df["ticker"].astype(str).str.strip()
    if up_to_date is not None and "ex_date" in df.columns:
        target = str(up_to_date).strip()
        df = df[(df["ex_date"] != "") & (df["ex_date"] <= target)].copy()
    return df.reset_index(drop=True)


def read_published_nav(
    source: DataSource,
    as_of_date: str | None = None,
) -> pd.DataFrame:
    """Read published NAV records from an arbitrary source, optionally filtered to `as_of_date`."""
    df = _load_csv_source(source, dtype=PUB_NAV_DTYPES, keep_default_na=True).copy()
    if "as_of_date" in df.columns:
        df["as_of_date"] = df["as_of_date"].astype(str).str.strip()
    if as_of_date is not None and "as_of_date" in df.columns:
        df = df[df["as_of_date"] == str(as_of_date).strip()].copy()
    return df.reset_index(drop=True)


def apply_splits_and_ma(
    basket_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    ca_df: pd.DataFrame,
    fx_lookup: dict[str, float],
    target_date: str,
) -> tuple[pd.DataFrame, float]:
    """Pure DataFrame step applying splits, mergers, fractional CIL, and spin-offs.

    Returns a new positions DataFrame with `effective_quantity` and `deal_cash_receivable_usd`.
    """
    df = basket_df.copy()
    df["raw_quantity"] = pd.to_numeric(df["Quantity"], errors="coerce").fillna(0.0)
    raw_qty_map = dict(zip(df["ticker"], df["raw_quantity"]))

    price_close_map = dict(zip(prices_df["ticker"], prices_df["local_close_price"]))
    price_ccy_map = dict(zip(prices_df["ticker"], prices_df["currency"]))

    split_mult_map: dict[str, float] = {}
    extra_shares_map: dict[str, float] = {}
    deal_cash_receivable_usd = 0.0

    eligible_ca = (
        ca_df[ca_df["ex_date"].astype(str).str.strip() <= target_date].copy()
        if not ca_df.empty and "ex_date" in ca_df.columns
        else pd.DataFrame()
    )

    for _, act in eligible_ca.iterrows():
        ex_date = str(act.get("ex_date", "")).strip()
        action_type = str(act.get("action_type", "")).strip().upper()
        tkr = str(act.get("ticker", "")).strip()
        target_raw_qty = raw_qty_map.get(tkr, 0.0)

        # 1) Stock split adjustment when basket quantity is still pre-split on ex_date == target_date
        if action_type in ("SPLIT", "DIV_AND_SPLIT") and ex_date == target_date:
            old_sh = _safe_float(act.get("split_old_shares"), default=1.0)
            new_sh = _safe_float(act.get("split_new_shares"), default=1.0)
            already_post = _parse_bool(act.get("basket_qty_is_post_split"), default=False)
            if not already_post and old_sh > 0.0:
                split_mult_map[tkr] = split_mult_map.get(tkr, 1.0) * (new_sh / old_sh)

        # 2) Cash-and-stock or stock-for-stock merger + fractional Cash-in-Lieu (CIL)
        if action_type in ("MERGER_CASH_STOCK", "MERGER_STOCK"):
            exch_ratio = _safe_float(act.get("stock_exchange_ratio"), default=0.0)
            cash_per_sh = _safe_float(act.get("cash_per_target_share_local"), default=0.0)
            deal_ccy = str(act.get("deal_currency", "")).strip() or str(act.get("currency", "")).strip()
            acq_tkr = str(act.get("acquirer_or_spinoff_ticker", "")).strip()
            target_retired = _parse_bool(act.get("target_retired_from_basket"), default=True)

            if target_retired and ex_date == target_date:
                split_mult_map[tkr] = 0.0

            if acq_tkr and exch_ratio > 0.0 and target_raw_qty > 0.0:
                raw_acq_shares = target_raw_qty * exch_ratio
                whole_acq_shares = float(np.floor(raw_acq_shares + 1e-9))
                frac_acq_shares = max(0.0, raw_acq_shares - whole_acq_shares)
                extra_shares_map[acq_tkr] = extra_shares_map.get(acq_tkr, 0.0) + whole_acq_shares

                cil_px = _safe_float(act.get("cil_price_per_acq_share_local"), default=np.nan)
                if np.isnan(cil_px) or cil_px <= 0.0:
                    cil_px = _safe_float(price_close_map.get(acq_tkr), default=0.0)
                acq_ccy = price_ccy_map.get(acq_tkr, deal_ccy)
                if frac_acq_shares > 0.0 and cil_px > 0.0:
                    deal_cash_receivable_usd += frac_acq_shares * cil_px * fx_lookup[acq_ccy]

            cash_settled = _parse_bool(act.get("cash_settled_in_basket"), default=False)
            if not cash_settled and cash_per_sh > 0.0 and target_raw_qty > 0.0:
                deal_cash_receivable_usd += target_raw_qty * cash_per_sh * fx_lookup[deal_ccy]

        # 3) Spin-off share entitlement + fractional share CIL
        if action_type == "SPINOFF":
            spin_ratio = _safe_float(act.get("spinoff_ratio_per_parent_share"), default=0.0)
            spin_tkr = str(act.get("acquirer_or_spinoff_ticker", "")).strip()
            if spin_tkr and spin_ratio > 0.0 and target_raw_qty > 0.0:
                raw_spin_shares = target_raw_qty * spin_ratio
                whole_spin_shares = float(np.floor(raw_spin_shares + 1e-9))
                frac_spin_shares = max(0.0, raw_spin_shares - whole_spin_shares)
                extra_shares_map[spin_tkr] = extra_shares_map.get(spin_tkr, 0.0) + whole_spin_shares

                spin_px = _safe_float(price_close_map.get(spin_tkr), default=0.0)
                spin_ccy = price_ccy_map.get(spin_tkr, str(act.get("currency", "USD")).strip())
                if frac_spin_shares > 0.0 and spin_px > 0.0:
                    deal_cash_receivable_usd += frac_spin_shares * spin_px * fx_lookup[spin_ccy]

    df["split_adjustment_factor"] = df["ticker"].map(split_mult_map).fillna(1.0)
    df["extra_shares_from_ca"] = df["ticker"].map(extra_shares_map).fillna(0.0)
    df["effective_quantity"] = df["raw_quantity"] * df["split_adjustment_factor"] + df["extra_shares_from_ca"]

    # Append newly entitled acquirer/spin-off equity lines not present in the initial basket
    existing_tickers = set(df["ticker"])
    new_rows = []
    for new_tkr, add_qty in extra_shares_map.items():
        if new_tkr not in existing_tickers and add_qty > 0.0:
            p_match = prices_df[prices_df["ticker"] == new_tkr]
            if not p_match.empty:
                pr = p_match.iloc[0]
                ccy = str(pr["currency"])
                new_rows.append({
                    "As Of Date": target_date,
                    "as_of_date": target_date,
                    "Ticker": new_tkr,
                    "ticker": new_tkr,
                    "Name": pr.get("name", new_tkr),
                    "Asset Class": "Equity",
                    "Location": pr.get("location", "United States"),
                    "Currency": ccy,
                    "Quantity": 0.0,
                    "raw_quantity": 0.0,
                    "Market Value": 0.0,
                    "split_adjustment_factor": 1.0,
                    "extra_shares_from_ca": add_qty,
                    "effective_quantity": add_qty,
                })

    if new_rows:
        df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)

    return df, deal_cash_receivable_usd


def resolve_local_prices(
    positions_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    ca_df: pd.DataFrame,
    fv_countries: set[str],
    target_date: str,
) -> pd.DataFrame:
    """Pure DataFrame step joining prices and resolving halt FV overrides vs. country FV vs. close."""
    merged = positions_df.merge(
        prices_df,
        on=["as_of_date", "ticker"],
        how="inner",
        suffixes=("", "_px"),
    )
    merged["asset_class"] = merged["Asset Class"]
    merged["location"] = merged["Location"]
    merged["currency"] = merged["Currency"]

    halt_override_map: dict[str, float] = {}
    if not ca_df.empty and "ex_date" in ca_df.columns:
        eligible_ca = ca_df[ca_df["ex_date"].astype(str).str.strip() <= target_date]
        for _, act in eligible_ca.iterrows():
            halt_px = _safe_float(act.get("halt_fv_override_price_local"), default=np.nan)
            if not np.isnan(halt_px) and halt_px > 0.0:
                halt_override_map[str(act.get("ticker", "")).strip()] = halt_px

    is_equity = merged["asset_class"] == "Equity"
    use_fv = is_equity & merged["location"].isin(fv_countries)
    base_eq_price = np.where(use_fv, merged["local_fv_price"], merged["local_close_price"])
    halt_overrides = merged["ticker"].map(halt_override_map)

    merged["effective_local_price"] = np.where(
        is_equity & halt_overrides.notna(),
        halt_overrides,
        base_eq_price,
    )
    return merged


def compute_holdings_market_value(
    priced_df: pd.DataFrame,
    fx_df: pd.DataFrame,
    fx_fixing: str = "WMCO",
) -> pd.DataFrame:
    """Pure DataFrame step converting constituent positions into USD market values at the chosen FX fixing."""
    fx_col = "fx_usd_per_local_wmco_4pm_ldn" if fx_fixing == "WMCO" else "fx_usd_per_local_ny_4pm_et"
    df = priced_df.merge(
        fx_df[["as_of_date", "currency", fx_col]],
        on=["as_of_date", "currency"],
        how="left",
    )
    df["reported_mv_ny"] = pd.to_numeric(df["Market Value"], errors="coerce").fillna(0.0)
    is_equity = df["asset_class"] == "Equity"
    df["effective_market_value_usd"] = np.where(
        is_equity,
        df["effective_quantity"] * df["effective_local_price"] * df[fx_col],
        df["reported_mv_ny"],
    )
    return df


def compute_dividend_and_deal_receivables(
    positions_df: pd.DataFrame,
    ca_df: pd.DataFrame,
    fx_lookup: dict[str, float],
    deal_cash_receivable_usd: float,
    target_date: str,
) -> dict[str, float]:
    """Pure function computing unsettled ex-date cash dividends and combined deal/CIL receivables."""
    raw_qty_map = dict(zip(positions_df["ticker"], positions_df["raw_quantity"]))
    eff_qty_map = dict(zip(positions_df["ticker"], positions_df["effective_quantity"]))

    div_receivable_usd = 0.0
    if not ca_df.empty and "ex_date" in ca_df.columns:
        eligible_ca = ca_df[ca_df["ex_date"].astype(str).str.strip() <= target_date]
        for _, act in eligible_ca.iterrows():
            action_type = str(act.get("action_type", "")).strip().upper()
            if action_type not in ("DIVIDEND", "DIV_AND_SPLIT"):
                continue
            if _parse_bool(act.get("cash_settled_in_basket"), default=False):
                continue

            tkr = str(act.get("ticker", "")).strip()
            ccy = str(act.get("currency", "")).strip()
            gross_dps = _safe_float(act.get("gross_dividend_per_share_local"), default=0.0)
            wht_rate = _safe_float(act.get("withholding_tax_rate"), default=0.0)
            net_dps = gross_dps * (1.0 - wht_rate)

            div_basis = str(act.get("dividend_share_basis", "PRE_SPLIT")).strip().upper()
            entitled_shares = (
                eff_qty_map.get(tkr, 0.0) if div_basis == "POST_SPLIT" else raw_qty_map.get(tkr, 0.0)
            )
            div_receivable_usd += (entitled_shares * net_dps) * fx_lookup[ccy]

    return {
        "div_receivable_usd": div_receivable_usd,
        "deal_cash_receivable_usd": deal_cash_receivable_usd,
        "combined_receivables_usd": div_receivable_usd + deal_cash_receivable_usd,
    }


def calculate_nav(
    basket_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    fx_df: pd.DataFrame,
    ca_df: pd.DataFrame,
    pub_nav_df: pd.DataFrame,
    target_date: str = "2026-11-27",
    fv_countries: set[str] | None = None,
    fx_fixing: str = "WMCO",
) -> dict:
    """Stateless, pure DataFrame NAV calculator.

    Takes pre-loaded DataFrames directly without mutating inputs or performing I/O.
    """
    if fv_countries is None:
        fv_countries = set()

    fx_fixing = fx_fixing.strip().upper()
    if fx_fixing not in ("WMCO", "NY4PM"):
        raise ValueError(f"Unsupported fx_fixing '{fx_fixing}'. Expected 'WMCO' or 'NY4PM'.")

    b_sub = basket_df[basket_df["as_of_date"].astype(str).str.strip() == target_date].copy()
    p_sub = prices_df[prices_df["as_of_date"].astype(str).str.strip() == target_date].copy()
    f_sub = fx_df[fx_df["as_of_date"].astype(str).str.strip() == target_date].copy()
    pub_sub = pub_nav_df[pub_nav_df["as_of_date"].astype(str).str.strip() == target_date]
    if pub_sub.empty:
        raise ValueError(f"No published_nav row found for target_date={target_date}")
    pub_row = pub_sub.iloc[0]

    fx_col = "fx_usd_per_local_wmco_4pm_ldn" if fx_fixing == "WMCO" else "fx_usd_per_local_ny_4pm_et"
    fx_lookup = dict(zip(f_sub["currency"], f_sub[fx_col]))

    pos_df, deal_cash_rec_usd = apply_splits_and_ma(
        basket_df=b_sub,
        prices_df=p_sub,
        ca_df=ca_df,
        fx_lookup=fx_lookup,
        target_date=target_date,
    )
    priced_df = resolve_local_prices(
        positions_df=pos_df,
        prices_df=p_sub,
        ca_df=ca_df,
        fv_countries=fv_countries,
        target_date=target_date,
    )
    valued_df = compute_holdings_market_value(
        priced_df=priced_df,
        fx_df=f_sub,
        fx_fixing=fx_fixing,
    )
    rec_summary = compute_dividend_and_deal_receivables(
        positions_df=valued_df,
        ca_df=ca_df,
        fx_lookup=fx_lookup,
        deal_cash_receivable_usd=deal_cash_rec_usd,
        target_date=target_date,
    )

    other_accruals_usd = _safe_float(pub_row.get("other_net_accruals_liabilities_usd"), default=0.0)
    div_rec_usd = rec_summary["div_receivable_usd"]
    total_accruals_usd = other_accruals_usd + div_rec_usd + deal_cash_rec_usd

    holdings_mv_usd = float(valued_df["effective_market_value_usd"].sum())
    total_net_assets_usd = holdings_mv_usd + total_accruals_usd
    shares_outstanding = _safe_float(pub_row.get("shares_outstanding"), default=1.0)
    calc_nav = total_net_assets_usd / shares_outstanding
    published_nav_val = _safe_float(pub_row.get("published_nav_usd"), default=0.0)

    return {
        "as_of_date": target_date,
        "calc_nav": round(calc_nav, 4),
        "calc_nav_exact": calc_nav,
        "published_nav": published_nav_val,
        "diff": round(calc_nav - published_nav_val, 6),
        "holdings_mv_usd": round(holdings_mv_usd, 2),
        "div_receivable_usd": round(div_rec_usd, 2),
        "deal_cash_receivable_usd": round(deal_cash_rec_usd, 2),
        "total_accruals_usd": round(total_accruals_usd, 2),
        "total_net_assets_usd": round(total_net_assets_usd, 2),
        "detail_df": valued_df,
    }
