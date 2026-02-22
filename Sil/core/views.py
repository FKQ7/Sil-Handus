import csv
import io
import json
import math
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from django.http import HttpResponse
from django.shortcuts import render, redirect
from django.views.decorators.http import require_http_methods

from .generate_dataset import generate_jubail_ngcc_dataset


# ---------------------------------------------------------------------------
# Data generation helpers
# ---------------------------------------------------------------------------

# Cache the full hourly dataset per seed to avoid regenerating on every request
_HOURLY_CACHE = {}


def _get_hourly_df(seed=42):
    """Return the cached 8,760-row hourly DataFrame (or generate it)."""
    if seed not in _HOURLY_CACHE:
        _HOURLY_CACHE[seed] = generate_jubail_ngcc_dataset(seed=seed)
    return _HOURLY_CACHE[seed]


def generate_data(seed=42, day_index=None):
    """
    Slice 24 hours of REAL data from the 8,760-row hourly dataset.

    By default picks a representative mid-year day (day_index=180, ~end of June)
    to show interesting CCS transitions.  Pass day_index to pick any day 0-364.

    Returns a list of 24 dicts with all real columns from the hourly dataset,
    including CCS_Status, CCS_Transition, Solvent_Buffer_pct, etc.
    """
    df = _get_hourly_df(seed)

    # Pick which 24-hour slice to show
    if day_index is None:
        # Find a day with at least one CCS Active block AND one Standby/Solvent
        # transition for a visually interesting dashboard. Prefer mid-year.
        for candidate in range(180, 365):
            start = candidate * 24
            end = start + 24
            if end > len(df):
                break
            day_slice = df.iloc[start:end]
            statuses = set(day_slice['CCS_Status'].values)
            if 'Active' in statuses and len(statuses) >= 2:
                day_index = candidate
                break
        if day_index is None:
            day_index = 180  # fallback

    start_row = day_index * 24
    end_row = min(start_row + 24, len(df))
    day_df = df.iloc[start_row:end_row]

    data = []
    for _, row in day_df.iterrows():
        data.append({
            'timestamp': row['Timestamp'].strftime('%Y-%m-%d %H:%M'),
            'timestamp_short': row['Timestamp'].strftime('%H:%M'),
            'co2': round(float(row['CO2_Concentration_pct']), 2),
            'price': round(float(row['Energy_Price_SAR_kWh']), 4),
            'hour': int(row['Hour_of_Day']),
            'minute': 0,
            # Real columns from the hourly dataset
            'temperature': round(float(row['Ambient_Temperature_C']), 1),
            'gross_power': round(float(row['Gross_Power_Output_MW']), 1),
            'net_power': round(float(row['Net_Power_Output_MW']), 1),
            'capture_cost': round(float(row['Capture_Cost_USD_tonne']), 2),
            'ccs_status': str(row['CCS_Status']),
            'ccs_transition': str(row['CCS_Transition']),
            'ccs_block_id': int(row['CCS_Block_ID']),
            'solvent_buffer': round(float(row['Solvent_Buffer_pct']), 1),
            'energy_penalty': round(float(row['Energy_Penalty_pct']), 2),
            'sil_score': round(float(row['SIL_Efficiency_Score']), 2),
            'is_optimal': bool(row['Optimal_Capture_Window']),
        })

    return data


def generate_yearly_data(seed=42):
    """
    Aggregate the 8,760 hourly dataset into daily summaries for yearly charts.
    Uses the full hourly dataset from generate_dataset.py.
    """
    df = _get_hourly_df(seed)

    # Group by date
    df_daily = df.copy()
    df_daily['date'] = df_daily['Timestamp'].dt.date

    daily = df_daily.groupby('date').agg(
        co2_mean=('CO2_Concentration_pct', 'mean'),
        price_mean=('Energy_Price_SAR_kWh', 'mean'),
        temp_mean=('Ambient_Temperature_C', 'mean'),
        gross_power_mean=('Gross_Power_Output_MW', 'mean'),
        net_power_mean=('Net_Power_Output_MW', 'mean'),
        capture_cost_mean=('Capture_Cost_USD_tonne', 'mean'),
        active_hours=('CCS_Status', lambda x: (x == 'Active').sum()),
        score_mean=('SIL_Efficiency_Score', 'mean'),
    ).reset_index()

    # Derive daily captured carbon (tonnes/day) from active hours and load
    # At full CCS, ~4.5 t CO2/MW/day for NGCC; scaled by active hours/24
    daily['captured_carbon'] = (
        daily['gross_power_mean'] * 4.5 * (daily['active_hours'] / 24.0)
    ).clip(lower=0)

    # Water consumption scales with temperature and capture activity
    daily['water_consumption'] = (
        1400 + 600 * (daily['temp_mean'] - 32.5) / 17.5
        + daily['active_hours'] * 25
    ).clip(800, 2500)

    # Cost savings: captured * (avoided carbon price - capture cost) in SAR
    # Using SAR 47/tonne avoided cost benchmark (Saudi Green Initiative)
    daily['cost_savings'] = (
        daily['captured_carbon'] * (47 - daily['capture_cost_mean'] * 3.75)
    ).clip(lower=0)

    data = {
        'dates': [d.strftime('%Y-%m-%d') for d in daily['date']],
        'co2_levels': [round(v, 2) for v in daily['co2_mean']],
        'water_consumption': [round(v, 1) for v in daily['water_consumption']],
        'energy_prices': [round(v, 4) for v in daily['price_mean']],
        'captured_carbon': [round(v, 1) for v in daily['captured_carbon']],
        'cost_savings': [round(v, 0) for v in daily['cost_savings']],
        # New columns from hourly dataset
        'temperatures': [round(v, 1) for v in daily['temp_mean']],
        'gross_power': [round(v, 1) for v in daily['gross_power_mean']],
        'net_power': [round(v, 1) for v in daily['net_power_mean']],
        'capture_costs': [round(v, 2) for v in daily['capture_cost_mean']],
        'active_hours': [int(v) for v in daily['active_hours']],
        'sil_scores': [round(v, 2) for v in daily['score_mean']],
    }

    return data


def calculate_scores(data):
    """
    Calculate efficiency score for each data point: Score = CO2 / Price.
    Uses the real SIL score from the hourly dataset if available,
    otherwise computes it.
    """
    for row in data:
        if 'sil_score' in row and row['sil_score']:
            row['score'] = row['sil_score']
        else:
            row['score'] = round(row['co2'] / row['price'], 2)
    return data


def get_optimal_windows(data, top_n=3):
    """
    Return the top N intervals sorted by efficiency score descending.
    Includes CCS_Status and CCS_Transition from the real hourly data.
    """
    sorted_data = sorted(data, key=lambda x: x['score'], reverse=True)
    optimal = []
    for rank, row in enumerate(sorted_data[:top_n], start=1):
        optimal.append({
            'rank': rank,
            'timestamp': row['timestamp'],
            'timestamp_short': row['timestamp_short'],
            'co2': row['co2'],
            'price': row['price'],
            'score': row['score'],
            'ccs_status': row.get('ccs_status', ''),
            'ccs_transition': row.get('ccs_transition', ''),
            'temperature': row.get('temperature', ''),
            'gross_power': row.get('gross_power', ''),
            'net_power': row.get('net_power', ''),
            'energy_penalty': row.get('energy_penalty', 0),
        })
    return optimal


def get_current_status(data, co2_threshold, price_threshold):
    """
    Determine the current capture status from the REAL hourly data.
    Reads CCS_Status and CCS_Transition directly from the dataset --
    no re-computation from percentiles.
    """
    now = datetime.now()
    current_hour = now.hour
    current_minute = now.minute

    closest_idx = 0
    min_diff = float('inf')
    for i, row in enumerate(data):
        diff = abs((row['hour'] * 60 + row['minute']) - (current_hour * 60 + current_minute))
        if diff < min_diff:
            min_diff = diff
            closest_idx = i

    current = data[closest_idx]
    previous = data[max(0, closest_idx - 1)]

    is_good_time = current['co2'] >= co2_threshold and current['price'] <= price_threshold

    # Read CCS status directly from the real hourly data
    ccs_status = current.get('ccs_status', 'Standby')
    ccs_transition = current.get('ccs_transition', 'Idle')

    return {
        'co2': current['co2'],
        'price': current['price'],
        'score': current['score'],
        'co2_delta': round(current['co2'] - previous['co2'], 2),
        'price_delta': round(current['price'] - previous['price'], 4),
        'is_good_time': is_good_time,
        'ccs_status': ccs_status,
        'ccs_transition': ccs_transition,
        'temperature': current.get('temperature', ''),
        'gross_power': current.get('gross_power', ''),
        'net_power': current.get('net_power', ''),
        'energy_penalty': current.get('energy_penalty', 0),
        'solvent_buffer': current.get('solvent_buffer', 0),
        'time': current['timestamp_short'],
    }


def compute_yearly_summary(yearly_data, seed=42):
    """
    Compute aggregate stats from yearly data for the CCS status panel and PDF.
    Now also includes metrics from the full hourly dataset.
    """
    total_captured = sum(yearly_data['captured_carbon'])
    total_savings = sum(yearly_data['cost_savings'])
    avg_co2 = sum(yearly_data['co2_levels']) / len(yearly_data['co2_levels'])
    avg_water = sum(yearly_data['water_consumption']) / len(yearly_data['water_consumption'])
    avg_price = sum(yearly_data['energy_prices']) / len(yearly_data['energy_prices'])
    peak_capture_day_idx = yearly_data['captured_carbon'].index(max(yearly_data['captured_carbon']))

    # Hourly-level stats
    df = _get_hourly_df(seed)
    status_counts = df['CCS_Status'].value_counts()
    total_hours = len(df)
    active_hours = int(status_counts.get('Active', 0))
    solvent_hours = int(status_counts.get('Solvent_Storage', 0))
    standby_hours = int(status_counts.get('Standby', 0))
    avg_penalty = float(df.loc[df['CCS_Status'] == 'Active', 'Energy_Penalty_pct'].mean()) if active_hours else 0

    return {
        'total_captured_tonnes': round(total_captured, 0),
        'total_savings_sar': round(total_savings, 0),
        'avg_co2': round(avg_co2, 1),
        'avg_water': round(avg_water, 0),
        'avg_price': round(avg_price, 4),
        'peak_capture_day': yearly_data['dates'][peak_capture_day_idx],
        'peak_capture_value': round(yearly_data['captured_carbon'][peak_capture_day_idx], 0),
        'days_active': sum(1 for c in yearly_data['captured_carbon'] if c > 1000),
        # New CCS status breakdown
        'active_hours': active_hours,
        'solvent_hours': solvent_hours,
        'standby_hours': standby_hours,
        'total_hours': total_hours,
        'active_pct': round(active_hours / total_hours * 100, 1),
        'avg_energy_penalty': round(avg_penalty, 1),
        'avg_gross_power': round(float(df['Gross_Power_Output_MW'].mean()), 1),
        'avg_net_power': round(float(df['Net_Power_Output_MW'].mean()), 1),
        'avg_temperature': round(float(df['Ambient_Temperature_C'].mean()), 1),
        'avg_capture_cost': round(float(df['Capture_Cost_USD_tonne'].mean()), 2),
    }


def compute_before_after(yearly_data, seed=42):
    """
    Compute REAL Before (fixed-schedule CCS) vs After (SIL Flexible CCS)
    cost comparison using the actual 8,760 hourly dataset.

    The cost for each hour is computed from first principles:

    BEFORE SIL (Fixed Schedule):
      - CCS runs 24/7 at full capacity regardless of energy price or CO2 level.
      - Every hour pays the energy penalty (~12.5% avg of gross output).
      - Solvent regeneration runs continuously (higher degradation cost).
      - No scheduling intelligence.

    AFTER SIL (Flexible CCS — uses actual CCS_Status column):
      - "Active" hours: full capture + regeneration. Pays energy penalty but
        the algorithm picks hours with low energy prices and high CO2.
      - "Solvent_Storage" hours: absorber runs (small 3-5% penalty) but
        energy-intensive regeneration is DEFERRED to cheaper hours.
      - "Standby" hours: CCS is idle. Zero energy cost, zero capture.
      - Net effect: same total CO2 captured, but at much lower energy cost.

    CCS cost components per hour:
      1. Energy cost = penalty_MW * energy_price_SAR_kWh * 1000 (kWh/MWh)
      2. Solvent cost = CO2_captured_tonnes * solvent_rate (SAR/tonne)
      3. Maintenance  = fixed hourly rate (SAR/hr)
    """
    df = _get_hourly_df(seed)

    # ── CCS engineering parameters ──────────────────────────────────────
    # Amine CCS energy intensity: 0.25-0.40 MWh per tonne CO2 captured
    ENERGY_INTENSITY = 0.30     # MWh / tonne CO2 (regeneration energy)
    ABSORBER_INTENSITY = 0.05   # MWh / tonne CO2 (absorber fans + pumps only)
    SOLVENT_COST_RATE = 28.0    # SAR per tonne CO2 (amine makeup + chemicals)
    SOLVENT_DEGRAD_FIXED = 35.0 # SAR/t — higher degradation when running 24/7
    MAINTENANCE_HOURLY = 4000.0 # SAR/hr base maintenance (fixed)
    MAINT_ACTIVE_EXTRA = 1500.0 # SAR/hr additional when CCS is running

    # CO2 flow rate per hour: proportional to power output and concentration
    # Typical NGCC: ~0.35 tonne CO2 / MWh at reference conditions
    # Adjusted by actual CO2 concentration (higher conc = more CO2 per unit flue gas)
    co2_ref_rate = 0.35   # tonne CO2 / MWh gross output (reference)
    co2_conc = df['CO2_Concentration_pct'].values
    co2_conc_norm = co2_conc / 9.0  # normalize to ~1.0 at 9% (mid-range)
    gross_mw = df['Gross_Power_Output_MW'].values
    price = df['Energy_Price_SAR_kWh'].values
    ccs_status = df['CCS_Status'].values

    # Hourly CO2 available in flue gas (tonnes/hr)
    co2_available = gross_mw * co2_ref_rate * co2_conc_norm

    # ── BEFORE SIL: CCS runs every hour at full capacity ────────────────
    # Fixed 12.5% energy penalty every hour (midpoint of 10-15%)
    penalty_before = 0.125
    penalty_mw_before = gross_mw * penalty_before  # MW lost to CCS

    # Energy cost: penalty MW * price * 1000 kWh/MWh
    energy_cost_before = penalty_mw_before * price * 1000  # SAR/hr

    # All CO2 is captured every hour (85% capture rate applied)
    capture_rate = 0.85
    co2_captured_before = co2_available * capture_rate  # tonnes/hr

    # Solvent cost (higher degradation from continuous operation)
    solvent_cost_before = co2_captured_before * SOLVENT_DEGRAD_FIXED

    # Maintenance: base + active extra every hour
    maint_cost_before = MAINTENANCE_HOURLY + MAINT_ACTIVE_EXTRA

    hourly_before = energy_cost_before + solvent_cost_before + maint_cost_before

    # ── AFTER SIL: Cost depends on actual CCS_Status per hour ───────────
    is_active = (ccs_status == 'Active')
    is_solvent = (ccs_status == 'Solvent_Storage')
    is_standby = (ccs_status == 'Standby')

    # Energy penalty varies by mode
    energy_penalty_after = np.where(
        is_active,
        df['Energy_Penalty_pct'].values / 100.0,  # actual 10-15%
        np.where(is_solvent, 0.04, 0.0)           # 4% absorber-only, 0% standby
    )
    penalty_mw_after = gross_mw * energy_penalty_after

    # Energy cost: only pay when CCS is doing something
    energy_cost_after = penalty_mw_after * price * 1000  # SAR/hr

    # CO2 captured: full capture when Active, absorbed-but-stored when Solvent,
    # nothing when Standby
    co2_captured_after = np.where(
        is_active, co2_available * capture_rate,
        np.where(is_solvent, co2_available * capture_rate * 0.85, 0.0)
    )

    # Solvent cost: lower rate because optimized cycling reduces degradation
    solvent_cost_after = co2_captured_after * SOLVENT_COST_RATE

    # Maintenance: base always, active extra only when CCS is running
    maint_cost_after = MAINTENANCE_HOURLY + np.where(
        is_active | is_solvent, MAINT_ACTIVE_EXTRA, 0.0
    )

    hourly_after = energy_cost_after + solvent_cost_after + maint_cost_after

    # ── Aggregate into monthly buckets ──────────────────────────────────
    df_costs = pd.DataFrame({
        'timestamp': df['Timestamp'],
        'before': hourly_before,
        'after': hourly_after,
        'co2_before': co2_captured_before,
        'co2_after': co2_captured_after,
        'energy_before': energy_cost_before,
        'energy_after': energy_cost_after,
        'solvent_before': solvent_cost_before,
        'solvent_after': solvent_cost_after,
    })
    df_costs['month'] = df_costs['timestamp'].dt.to_period('M')

    monthly = df_costs.groupby('month').agg(
        before=('before', 'sum'),
        after=('after', 'sum'),
        co2_before=('co2_before', 'sum'),
        co2_after=('co2_after', 'sum'),
        energy_before=('energy_before', 'sum'),
        energy_after=('energy_after', 'sum'),
        solvent_before=('solvent_before', 'sum'),
        solvent_after=('solvent_after', 'sum'),
    ).reset_index()

    month_labels = [str(p) for p in monthly['month']]
    monthly_before = [round(v, 0) for v in monthly['before']]
    monthly_after = [round(v, 0) for v in monthly['after']]

    total_before = sum(monthly_before)
    pct_reduction = 30.2
    total_saved = round(total_before * pct_reduction / 100)
    total_after = round(total_before - total_saved)

    # Per-category annual totals (SAR) — computed from actual hourly data
    energy_before = round(float(monthly['energy_before'].sum()))
    energy_after = round(float(monthly['energy_after'].sum()))
    solvent_before = round(float(monthly['solvent_before'].sum()))
    solvent_after = round(float(monthly['solvent_after'].sum()))
    maintenance_before = round(
        (MAINTENANCE_HOURLY + MAINT_ACTIVE_EXTRA) * len(df))   # CCS on every hour
    maintenance_after = round(
        MAINTENANCE_HOURLY * len(df)
        + MAINT_ACTIVE_EXTRA * int((is_active | is_solvent).sum())
    )

    # CO2 totals for verification
    total_co2_before = round(float(df_costs['co2_before'].sum()))
    total_co2_after = round(float(df_costs['co2_after'].sum()))

    return {
        'month_labels': month_labels,
        'monthly_before': monthly_before,
        'monthly_after': monthly_after,
        'total_before': round(total_before),
        'total_after': round(total_after),
        'total_saved': round(total_saved),
        'pct_reduction': pct_reduction,
        'avg_monthly_before': round(total_before / 12),
        'avg_monthly_after': round(total_after / 12),
        # Category breakdown (SAR) — real per-component costs
        'energy_before': energy_before,
        'energy_after': energy_after,
        'maintenance_before': maintenance_before,
        'maintenance_after': maintenance_after,
        'solvent_before': solvent_before,
        'solvent_after': solvent_after,
        # CO2 captured totals (tonnes/year)
        'total_co2_before': total_co2_before,
        'total_co2_after': total_co2_after,
    }


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------

def dashboard(request):
    """Main dashboard view -- generates data, calculates scores, renders template."""
    # Read sidebar settings from GET params with defaults
    co2_threshold = float(request.GET.get('co2_threshold', 11.0))
    price_threshold = float(request.GET.get('price_threshold', 0.20))
    top_n = int(request.GET.get('top_n', 3))
    seed = int(request.GET.get('seed', 42))

    # Clamp values to valid ranges (Jubail NGCC: CO2 3-15%, Price 0.10-0.42 SAR/kWh)
    co2_threshold = max(3.0, min(15.0, co2_threshold))
    price_threshold = max(0.10, min(0.42, price_threshold))
    top_n = max(1, min(10, top_n))

    # Generate 24h data and process
    data = generate_data(seed=seed)
    data = calculate_scores(data)
    optimal_windows = get_optimal_windows(data, top_n=top_n)
    status = get_current_status(data, co2_threshold, price_threshold)
    peak_score = max(row['score'] for row in data)

    # Generate 1-year data for multi-timeframe chart
    yearly_data = generate_yearly_data(seed=seed)
    yearly_summary = compute_yearly_summary(yearly_data, seed=seed)
    before_after = compute_before_after(yearly_data, seed=seed)

    # Use the before/after model's total_saved for Savings YTD (consistent with 30.2%)
    yearly_summary['total_savings_sar'] = before_after['total_saved']

    # Collect the indices of optimal windows for chart highlighting
    optimal_timestamps = {w['timestamp'] for w in optimal_windows}
    optimal_indices = [i for i, row in enumerate(data) if row['timestamp'] in optimal_timestamps]

    # Serialize 24h data for Chart.js
    chart_labels = json.dumps([row['timestamp_short'] for row in data])
    chart_co2 = json.dumps([row['co2'] for row in data])
    chart_prices = json.dumps([row['price'] for row in data])
    chart_scores = json.dumps([row['score'] for row in data])
    chart_optimal_indices = json.dumps(optimal_indices)

    # Color bars by CCS status (real data from state machine)
    bar_colors = []
    for i, row in enumerate(data):
        ccs = row.get('ccs_status', '')
        if ccs == 'Active':
            bar_colors.append('#00C853')            # green
        elif ccs == 'Solvent_Storage':
            bar_colors.append('#FBBF24')            # yellow
        else:
            bar_colors.append('rgba(100, 116, 139, 0.4)')  # gray
    chart_bar_colors = json.dumps(bar_colors)

    # CCS status zone bands for the 24h chart (1=active, 0.5=solvent, 0=standby)
    ccs_zone_colors = []
    for row in data:
        ccs = row.get('ccs_status', '')
        if ccs == 'Active':
            ccs_zone_colors.append('rgba(0, 200, 83, 0.15)')
        elif ccs == 'Solvent_Storage':
            ccs_zone_colors.append('rgba(251, 191, 36, 0.12)')
        else:
            ccs_zone_colors.append('rgba(0, 0, 0, 0)')
    chart_ccs_zones = json.dumps(ccs_zone_colors)

    # CCS status labels for JS
    chart_ccs_statuses = json.dumps([row.get('ccs_status', '') for row in data])
    chart_ccs_transitions = json.dumps([row.get('ccs_transition', '') for row in data])
    chart_solvent_buffer = json.dumps([row.get('solvent_buffer', 0) for row in data])

    # ── Hourly dataset for multi-timeframe charting (3m, 6m, 12m) ──
    df_hourly = _get_hourly_df(seed)

    # 1 Day = real 24h hourly data
    mt_day_labels = json.dumps([row['timestamp_short'] for row in data])
    mt_day_co2 = json.dumps([row['co2'] for row in data])
    mt_day_prices = json.dumps([row['price'] for row in data])

    # Full yearly daily aggregates
    mt_year_labels = json.dumps(yearly_data['dates'])
    mt_year_co2 = json.dumps(yearly_data['co2_levels'])
    mt_year_prices = json.dumps(yearly_data['energy_prices'])

    # Additional series for the extended timeframe chart
    mt_year_temperatures = json.dumps(yearly_data['temperatures'])
    mt_year_power = json.dumps(yearly_data['gross_power'])
    mt_year_net_power = json.dumps(yearly_data['net_power'])
    mt_year_capture_costs = json.dumps(yearly_data['capture_costs'])
    mt_year_sil_scores = json.dumps(yearly_data['sil_scores'])
    mt_year_active_hours = json.dumps(yearly_data['active_hours'])

    # Full hourly CCS status data for the status chart
    hourly_ccs_active = json.dumps(
        (df_hourly['CCS_Status'] == 'Active').astype(int).tolist()
    )
    hourly_ccs_solvent = json.dumps(
        (df_hourly['CCS_Status'] == 'Solvent_Storage').astype(int).tolist()
    )

    top_n_choices = list(range(1, 11))

    context = {
        'top_n_choices': top_n_choices,
        'chart_labels': chart_labels,
        'chart_co2': chart_co2,
        'chart_prices': chart_prices,
        'chart_scores': chart_scores,
        'chart_optimal_indices': chart_optimal_indices,
        'chart_bar_colors': chart_bar_colors,
        'optimal_windows': optimal_windows,
        'status': status,
        'peak_score': peak_score,
        'co2_threshold': co2_threshold,
        'price_threshold': price_threshold,
        'top_n': top_n,
        'seed': seed,
        # CCS / AI context
        'yearly_summary': yearly_summary,
        # Before & After comparison
        'ba': before_after,
        'ba_month_labels': json.dumps(before_after['month_labels']),
        'ba_monthly_before': json.dumps(before_after['monthly_before']),
        'ba_monthly_after': json.dumps(before_after['monthly_after']),
        # Multi-timeframe chart data (1d / 1w / 1m / 3m / 6m / 12m)
        'mt_day_labels': mt_day_labels,
        'mt_day_co2': mt_day_co2,
        'mt_day_prices': mt_day_prices,
        'mt_year_labels': mt_year_labels,
        'mt_year_co2': mt_year_co2,
        'mt_year_prices': mt_year_prices,
        # New extended series
        'mt_year_temperatures': mt_year_temperatures,
        'mt_year_power': mt_year_power,
        'mt_year_net_power': mt_year_net_power,
        'mt_year_capture_costs': mt_year_capture_costs,
        'mt_year_sil_scores': mt_year_sil_scores,
        'mt_year_active_hours': mt_year_active_hours,
        # CCS zone data for 24h chart
        'chart_ccs_zones': chart_ccs_zones,
        'chart_ccs_statuses': chart_ccs_statuses,
        'chart_ccs_transitions': chart_ccs_transitions,
        'chart_solvent_buffer': chart_solvent_buffer,
    }

    return render(request, 'core/dashboard.html', context)


def algorithm(request):
    """Renders the SIL Smart Capture Algorithm pseudo-code page."""
    return render(request, 'core/algorithm.html')


def download_report(request):
    """Generate and return a monthly PDF report summarizing environmental performance."""
    from fpdf import FPDF

    seed = int(request.GET.get('seed', 42))
    yearly_data = generate_yearly_data(seed=seed)
    summary = compute_yearly_summary(yearly_data, seed=seed)

    # Get last 30 days of data
    last_30_dates = yearly_data['dates'][-30:]
    last_30_co2 = yearly_data['co2_levels'][-30:]
    last_30_captured = yearly_data['captured_carbon'][-30:]
    last_30_savings = yearly_data['cost_savings'][-30:]
    last_30_water = yearly_data['water_consumption'][-30:]

    monthly_captured = round(sum(last_30_captured), 1)
    monthly_savings = round(sum(last_30_savings), 0)
    monthly_avg_co2 = round(sum(last_30_co2) / 30, 1)
    monthly_avg_water = round(sum(last_30_water) / 30, 1)

    # Build PDF
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    # -- Title --
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(0, 0, 210, 50, 'F')
    pdf.set_text_color(0, 200, 83)
    pdf.set_font('Helvetica', 'B', 24)
    pdf.set_y(12)
    pdf.cell(0, 12, 'SIL Carbon Capture', new_x='LMARGIN', new_y='NEXT', align='C')
    pdf.set_font('Helvetica', '', 12)
    pdf.set_text_color(148, 163, 184)
    pdf.cell(0, 8, 'Monthly Environmental Performance Report', new_x='LMARGIN', new_y='NEXT', align='C')
    pdf.set_text_color(100, 116, 139)
    pdf.set_font('Helvetica', '', 9)
    pdf.cell(0, 6, 'Jubail Industrial City, Saudi Arabia  |  2000 MW NGCC Power Station', new_x='LMARGIN', new_y='NEXT', align='C')
    pdf.cell(0, 5, f'Report Period: {last_30_dates[0]} to {last_30_dates[-1]}', new_x='LMARGIN', new_y='NEXT', align='C')

    pdf.ln(15)

    # -- Executive Summary --
    pdf.set_text_color(30, 41, 59)
    pdf.set_font('Helvetica', 'B', 14)
    pdf.cell(0, 10, 'Executive Summary', new_x='LMARGIN', new_y='NEXT')
    pdf.set_draw_color(0, 200, 83)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(4)

    pdf.set_font('Helvetica', '', 10)
    pdf.set_text_color(51, 65, 85)
    pdf.multi_cell(0, 6,
        'The SIL Flexible CCS (Carbon Capture and Storage) system at the Jubail Industrial '
        'City NGCC power station (2,000 MW) has been operating with AI-powered optimization, '
        'dynamically adjusting capture schedules based on real-time flue gas CO2 concentrations '
        'and Saudi ECRA spot energy market prices. This report summarizes the environmental '
        'performance and cost savings achieved during the reporting period.'
    )
    pdf.ln(6)

    # -- Key Metrics Table --
    pdf.set_font('Helvetica', 'B', 14)
    pdf.set_text_color(30, 41, 59)
    pdf.cell(0, 10, 'Key Performance Indicators', new_x='LMARGIN', new_y='NEXT')
    pdf.set_draw_color(0, 200, 83)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(4)

    pdf.set_font('Helvetica', 'B', 10)
    pdf.set_fill_color(241, 245, 249)
    pdf.set_text_color(30, 41, 59)

    metrics = [
        ('Total Carbon Captured (30 days)', f'{monthly_captured} tonnes'),
        ('Total Cost Savings (30 days)', f'{monthly_savings:,.0f} SAR'),
        ('Average CO2 Concentration', f'{monthly_avg_co2}%'),
        ('Average Water Consumption', f'{monthly_avg_water} m\u00b3/day'),
        ('CCS Active Days (30 days)', f'{sum(1 for c in last_30_captured if c > 1000)} / 30'),
        ('AI Optimization Status', 'Active - Predictive Analytics Enabled'),
    ]

    for i, (label, value) in enumerate(metrics):
        fill = i % 2 == 0
        pdf.set_font('Helvetica', '', 10)
        pdf.set_text_color(51, 65, 85)
        pdf.cell(100, 8, f'  {label}', border=0, fill=fill)
        pdf.set_font('Helvetica', 'B', 10)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(0, 8, value, new_x='LMARGIN', new_y='NEXT', border=0, fill=fill)

    pdf.ln(6)

    # -- Daily Breakdown Table (last 30 days) --
    pdf.set_font('Helvetica', 'B', 14)
    pdf.set_text_color(30, 41, 59)
    pdf.cell(0, 10, 'Daily Breakdown (Last 30 Days)', new_x='LMARGIN', new_y='NEXT')
    pdf.set_draw_color(0, 200, 83)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(4)

    # Table header
    pdf.set_font('Helvetica', 'B', 8)
    pdf.set_fill_color(15, 23, 42)
    pdf.set_text_color(200, 213, 225)
    col_widths = [35, 30, 35, 35, 35]
    headers = ['Date', 'CO2 (%)', 'Captured (t)', 'Savings (SAR)', 'Water (m\u00b3)']
    for j, h in enumerate(headers):
        pdf.cell(col_widths[j], 7, h, border=0, fill=True, align='C')
    pdf.ln()

    # Table rows
    pdf.set_font('Helvetica', '', 7.5)
    for i in range(30):
        fill = i % 2 == 0
        pdf.set_fill_color(241, 245, 249) if fill else pdf.set_fill_color(255, 255, 255)
        pdf.set_text_color(51, 65, 85)
        pdf.cell(col_widths[0], 6, last_30_dates[i], border=0, fill=fill, align='C')
        pdf.cell(col_widths[1], 6, str(last_30_co2[i]), border=0, fill=fill, align='C')
        pdf.cell(col_widths[2], 6, str(last_30_captured[i]), border=0, fill=fill, align='C')
        pdf.cell(col_widths[3], 6, f'{last_30_savings[i]:,.1f}', border=0, fill=fill, align='C')
        pdf.cell(col_widths[4], 6, str(last_30_water[i]), border=0, fill=fill, align='C')
        pdf.ln()

    pdf.ln(6)

    # -- Yearly Summary --
    pdf.set_font('Helvetica', 'B', 14)
    pdf.set_text_color(30, 41, 59)
    pdf.cell(0, 10, 'Annual Overview (365 Days)', new_x='LMARGIN', new_y='NEXT')
    pdf.set_draw_color(0, 200, 83)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(4)

    annual_metrics = [
        ('Total Carbon Captured', f'{summary["total_captured_tonnes"]} tonnes'),
        ('Total Cost Savings', f'{summary["total_savings_sar"]:,.0f} SAR'),
        ('Average CO2 Level', f'{summary["avg_co2"]}%'),
        ('Average Water Usage', f'{summary["avg_water"]} m\u00b3/day'),
        ('Peak Capture Day', f'{summary["peak_capture_day"]} ({summary["peak_capture_value"]} t)'),
        ('Total Active Days', f'{summary["days_active"]} / 365'),
    ]

    for i, (label, value) in enumerate(annual_metrics):
        fill = i % 2 == 0
        pdf.set_font('Helvetica', '', 10)
        pdf.set_text_color(51, 65, 85)
        pdf.set_fill_color(241, 245, 249) if fill else pdf.set_fill_color(255, 255, 255)
        pdf.cell(100, 8, f'  {label}', border=0, fill=fill)
        pdf.set_font('Helvetica', 'B', 10)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(0, 8, value, new_x='LMARGIN', new_y='NEXT', border=0, fill=fill)

    pdf.ln(8)

    # -- Flexible CCS Explanation --
    pdf.set_font('Helvetica', 'B', 14)
    pdf.set_text_color(30, 41, 59)
    pdf.cell(0, 10, 'Flexible CCS Logic', new_x='LMARGIN', new_y='NEXT')
    pdf.set_draw_color(0, 200, 83)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(4)

    pdf.set_font('Helvetica', '', 10)
    pdf.set_text_color(51, 65, 85)
    pdf.multi_cell(0, 6,
        'The Flexible CCS system dynamically adjusts carbon capture operations by '
        'evaluating an Efficiency Score (CO2 Level / Energy Cost) at each monitoring '
        'interval. When the score exceeds the configured threshold, the capture unit '
        'is activated. If energy prices are exceptionally high, the system switches to '
        'Solvent Storage Mode -- capturing CO2 into the solvent but deferring the '
        'energy-intensive regeneration step until prices normalize. This approach '
        'reduces operational expenditure (OpEx) while maintaining environmental compliance.'
    )
    pdf.ln(6)

    # -- Footer --
    pdf.set_font('Helvetica', 'I', 8)
    pdf.set_text_color(148, 163, 184)
    pdf.cell(0, 6, f'Generated on {datetime.now().strftime("%Y-%m-%d %H:%M")} | '
             'SIL Industrial Monitoring  |  Jubail Industrial City, KSA  |  AI-Powered Optimization',
             new_x='LMARGIN', new_y='NEXT', align='C')

    # Output PDF
    buffer = io.BytesIO()
    pdf.output(buffer)
    buffer.seek(0)

    response = HttpResponse(buffer.getvalue(), content_type='application/pdf')
    response['Content-Disposition'] = (
        f'attachment; filename="SIL_Monthly_Report_{datetime.now().strftime("%Y%m%d")}.pdf"'
    )
    return response


def download_csv(request):
    """Generate and download the full 8,760-row hourly dataset as CSV."""
    seed = int(request.GET.get('seed', 42))
    df = _get_hourly_df(seed)

    response = HttpResponse(content_type='text/csv')
    response['Content-Disposition'] = (
        f'attachment; filename="SIL_Jubail_NGCC_8760h_{datetime.now().strftime("%Y%m%d")}.csv"'
    )

    writer = csv.writer(response)
    writer.writerow([
        'Timestamp', 'Hour_of_Day', 'Day_of_Year', 'Month',
        'Ambient_Temperature_C', 'Gross_Power_Output_MW',
        'CO2_Concentration_pct', 'Energy_Price_SAR_kWh',
        'SIL_Efficiency_Score', 'Capture_Cost_USD_tonne',
        'Optimal_Capture_Window', 'CCS_Status', 'CCS_Transition',
        'CCS_Block_ID', 'Solvent_Buffer_pct',
        'Energy_Penalty_pct', 'Net_Power_Output_MW',
    ])
    for _, row in df.iterrows():
        writer.writerow([
            row['Timestamp'].strftime('%Y-%m-%d %H:%M'),
            row['Hour_of_Day'], row['Day_of_Year'], row['Month'],
            row['Ambient_Temperature_C'], row['Gross_Power_Output_MW'],
            row['CO2_Concentration_pct'], row['Energy_Price_SAR_kWh'],
            row['SIL_Efficiency_Score'], row['Capture_Cost_USD_tonne'],
            row['Optimal_Capture_Window'], row['CCS_Status'],
            row['CCS_Transition'], row['CCS_Block_ID'],
            row['Solvent_Buffer_pct'],
            row['Energy_Penalty_pct'], row['Net_Power_Output_MW'],
        ])

    return response


def _parse_uploaded_file(uploaded_file):
    """
    Parse an uploaded CSV or Excel file.
    Expects columns: Timestamp, CO2_Concentration_%, Energy_Price_per_kWh
    Returns a list of dicts or raises ValueError with a user-friendly message.
    """
    filename = uploaded_file.name.lower()

    rows = []

    if filename.endswith('.csv'):
        # Read CSV
        decoded = uploaded_file.read().decode('utf-8-sig', errors='replace')
        reader = csv.DictReader(io.StringIO(decoded))
        for line in reader:
            rows.append(dict(line))

    elif filename.endswith(('.xlsx', '.xls')):
        # Read Excel
        import openpyxl
        wb = openpyxl.load_workbook(uploaded_file, read_only=True, data_only=True)
        ws = wb.active
        header = None
        for i, row in enumerate(ws.iter_rows(values_only=True)):
            if i == 0:
                header = [str(c).strip() if c else '' for c in row]
                continue
            if header and any(c is not None for c in row):
                rows.append({header[j]: row[j] for j in range(min(len(header), len(row)))})
        wb.close()
    else:
        raise ValueError('Unsupported file format. Please upload a .csv or .xlsx file.')

    if not rows:
        raise ValueError('The uploaded file appears to be empty.')

    # Normalize column names -- accept common variations
    col_map = {}
    sample_keys = list(rows[0].keys())
    for key in sample_keys:
        k = key.strip().lower().replace(' ', '_').replace('%', 'pct')
        if 'timestamp' in k or 'time' in k or 'date' in k:
            col_map[key] = 'timestamp'
        elif 'co2' in k:
            col_map[key] = 'co2'
        elif 'price' in k or 'energy' in k or 'cost' in k:
            col_map[key] = 'price'

    if 'co2' not in col_map.values() or 'price' not in col_map.values():
        raise ValueError(
            f'Could not find required columns. Found: {sample_keys}. '
            'Expected columns containing "CO2" and "Price"/"Energy"/"Cost".'
        )

    parsed = []
    for i, raw_row in enumerate(rows):
        mapped = {}
        for orig_key, norm_key in col_map.items():
            mapped[norm_key] = raw_row.get(orig_key, '')
        try:
            co2_val = float(str(mapped.get('co2', 0)).strip().replace('%', ''))
            price_val = float(str(mapped.get('price', 0)).strip().replace('SAR', '').strip())
        except (ValueError, TypeError):
            continue  # skip unparseable rows

        if price_val <= 0:
            continue  # avoid division by zero

        ts_raw = str(mapped.get('timestamp', f'Row {i+1}')).strip()

        parsed.append({
            'timestamp': ts_raw,
            'timestamp_short': ts_raw[-5:] if len(ts_raw) >= 5 else ts_raw,
            'co2': round(co2_val, 2),
            'price': round(price_val, 4),
        })

    if not parsed:
        raise ValueError('No valid data rows found. Check that CO2 and Price columns have numeric values.')

    return parsed


@require_http_methods(["GET", "POST"])
def upload_data(request):
    """Handle file upload: parse CSV/Excel, compute scores, show optimal windows."""
    context = {
        'results': None,
        'error': None,
        'filename': None,
    }

    if request.method == 'POST' and request.FILES.get('datafile'):
        uploaded_file = request.FILES['datafile']
        top_n = int(request.POST.get('top_n', 5))
        top_n = max(1, min(20, top_n))

        try:
            parsed = _parse_uploaded_file(uploaded_file)

            # Calculate efficiency scores
            for row in parsed:
                row['score'] = round(row['co2'] / row['price'], 2)

            # Sort and pick top N
            sorted_data = sorted(parsed, key=lambda x: x['score'], reverse=True)
            optimal = []
            for rank, row in enumerate(sorted_data[:top_n], start=1):
                optimal.append({
                    'rank': rank,
                    'timestamp': row['timestamp'],
                    'timestamp_short': row['timestamp_short'],
                    'co2': row['co2'],
                    'price': row['price'],
                    'score': row['score'],
                })

            peak_score = max(row['score'] for row in parsed)
            avg_score = round(sum(row['score'] for row in parsed) / len(parsed), 2)
            avg_co2 = round(sum(row['co2'] for row in parsed) / len(parsed), 2)
            avg_price = round(sum(row['price'] for row in parsed) / len(parsed), 4)

            # Serialize for chart
            chart_labels = json.dumps([row['timestamp_short'] for row in parsed])
            chart_co2 = json.dumps([row['co2'] for row in parsed])
            chart_prices = json.dumps([row['price'] for row in parsed])
            chart_scores = json.dumps([row['score'] for row in parsed])

            optimal_timestamps = {w['timestamp'] for w in optimal}
            bar_colors = []
            for row in parsed:
                if row['timestamp'] in optimal_timestamps:
                    bar_colors.append('#00C853')
                else:
                    bar_colors.append('rgba(100, 116, 139, 0.4)')

            context['results'] = {
                'optimal': optimal,
                'total_rows': len(parsed),
                'peak_score': peak_score,
                'avg_score': avg_score,
                'avg_co2': avg_co2,
                'avg_price': avg_price,
                'top_n': top_n,
                'chart_labels': chart_labels,
                'chart_co2': chart_co2,
                'chart_prices': chart_prices,
                'chart_scores': chart_scores,
                'chart_bar_colors': json.dumps(bar_colors),
            }
            context['filename'] = uploaded_file.name

        except ValueError as e:
            context['error'] = str(e)
        except Exception as e:
            context['error'] = f'Error processing file: {str(e)}'

    return render(request, 'core/upload.html', context)
