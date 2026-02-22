"""
=============================================================================
SIL Flexible CCS — Synthetic Dataset Generator
Jubail Industrial City, Saudi Arabia | NGCC Power Station (400–600 MW)
=============================================================================

Generates 8,760 rows of realistic hourly data (1 full year) for testing the
SIL Flexible Carbon Capture & Storage algorithm.

Data calibrated against:
  • Saudi Electricity Company (SEC) industrial tariffs & ECRA spot market
  • Jubail ambient temperature records (PME / Saudi Meteorological Authority)
  • NGCC flue-gas CO2 concentrations (3–15 %, load-dependent)
  • Post-combustion amine CCS capture cost benchmarks ($11–$32/tonne for gas)
  • Energy penalty for CCS parasitic load: 10–15 % of gross output

Author:  SIL Industrial Monitoring — Senior Data Scientist
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────
SEED = 42
HOURS_PER_YEAR = 8_760
START_DATE = datetime(2025, 1, 1, 0, 0, 0)

# Plant specs
GROSS_MW_MIN = 400
GROSS_MW_MAX = 600

# CO2 concentration range (%)
CO2_MIN = 3.0
CO2_MAX = 15.0

# Jubail ambient temperature (°C)
TEMP_WINTER_MIN = 15.0
TEMP_SUMMER_MAX = 50.0

# Energy price (SAR/kWh) — SEC tiered industrial tariff
PRICE_OFF_PEAK = 0.18       # base off-peak
PRICE_SHOULDER = 0.22       # shoulder
PRICE_PEAK = 0.32           # peak hours (summer afternoons)

# CCS capture cost ($/tonne CO2) — gas-based stream benchmarks
CAPTURE_COST_MIN = 11.0     # at high CO2 concentrations
CAPTURE_COST_MAX = 32.0     # at low CO2 concentrations

# Energy penalty when CCS is Active (fraction of gross output)
ENERGY_PENALTY_MIN = 0.10
ENERGY_PENALTY_MAX = 0.15

# SIL optimal-window percentile threshold
OPTIMAL_PERCENTILE = 80     # top 20 %


def generate_jubail_ngcc_dataset(seed: int = SEED) -> pd.DataFrame:
    """
    Generate 8,760 hourly rows for a Jubail NGCC power plant with Flexible CCS.

    Returns
    -------
    pd.DataFrame with columns:
        Timestamp, Hour_of_Day, Day_of_Year, Month,
        Ambient_Temperature_C, Gross_Power_Output_MW,
        CO2_Concentration_pct, Energy_Price_SAR_kWh,
        SIL_Efficiency_Score, Capture_Cost_USD_per_tonne,
        Optimal_Capture_Window, CCS_Status,
        Energy_Penalty_pct, Net_Power_Output_MW
    """
    rng = np.random.default_rng(seed)

    # ── Timestamp index ──────────────────────────────────────────────────
    timestamps = pd.date_range(start=START_DATE, periods=HOURS_PER_YEAR, freq="h")
    hours = timestamps.hour
    day_of_year = timestamps.dayofyear
    months = timestamps.month

    # Fractional position within the year (0.0 → 1.0)
    year_frac = (day_of_year - 1) / 365.0

    # ── 1. Ambient Temperature (°C) ─────────────────────────────────────
    #   Jubail: sinusoidal annual cycle peaking late July (~day 210).
    #   Winter lows ~15 °C (Jan), summer highs ~50 °C (Jul-Aug).
    #   Diurnal swing: +5 °C afternoon, -3 °C pre-dawn.
    temp_annual_mean = (TEMP_WINTER_MIN + TEMP_SUMMER_MAX) / 2.0        # 32.5
    temp_annual_amp = (TEMP_SUMMER_MAX - TEMP_WINTER_MIN) / 2.0         # 17.5

    # Annual cycle — peak at ~day 210 (late July)
    temp_annual = temp_annual_mean + temp_annual_amp * np.sin(
        2 * np.pi * (year_frac - 0.21)     # phase shift so peak ≈ late July
    )

    # Diurnal cycle — peak at ~15:00 local, trough at ~05:00
    diurnal_amp = 4.0  # °C
    temp_diurnal = diurnal_amp * np.sin(2 * np.pi * (hours - 5) / 24.0)

    # Random perturbation (weather variability)
    temp_noise = rng.normal(0, 1.5, HOURS_PER_YEAR)

    ambient_temp = np.clip(
        temp_annual + temp_diurnal + temp_noise,
        TEMP_WINTER_MIN,
        TEMP_SUMMER_MAX,
    )

    # ── 2. Gross Power Output (MW) ──────────────────────────────────────
    #   Jubail industrial demand pattern:
    #   • Base load: 450–500 MW (night/winter)
    #   • Peak load: 550–600 MW (summer afternoons — A/C, desalination)
    #   • Weekday vs weekend: ~5 % drop on Fri-Sat (Saudi weekend)
    power_base = 480.0
    power_temp_coeff = 3.0          # MW per °C above mean — cooling demand

    # Temperature-driven component
    power_temp = power_temp_coeff * (ambient_temp - temp_annual_mean)

    # Time-of-day demand curve
    # Peak hours 12–17; shoulder 08–12, 17–22; off-peak 22–08
    demand_curve = np.where(
        (hours >= 12) & (hours < 17), 40,       # peak
        np.where(
            ((hours >= 8) & (hours < 12)) | ((hours >= 17) & (hours < 22)),
            20,                                   # shoulder
            0,                                    # off-peak / baseload
        )
    ).astype(float)

    # Weekend reduction (Fri=4, Sat=5 in Python weekday numbering)
    weekday = timestamps.weekday
    weekend_factor = np.where((weekday == 4) | (weekday == 5), -25.0, 0.0)

    # Random operational variability
    power_noise = rng.normal(0, 8, HOURS_PER_YEAR)

    gross_power = np.clip(
        power_base + power_temp + demand_curve + weekend_factor + power_noise,
        GROSS_MW_MIN,
        GROSS_MW_MAX,
    )

    # ── 3. CO2 Concentration (%) ────────────────────────────────────────
    #   NGCC flue gas CO2 varies with load:
    #   • Part-load → higher excess air → lower CO2 (3–6 %)
    #   • Full-load → near-stoichiometric → higher CO2 (10–15 %)
    #   Correlation with gross power: higher load ↔ higher CO2
    load_fraction = (gross_power - GROSS_MW_MIN) / (GROSS_MW_MAX - GROSS_MW_MIN)

    co2_base = CO2_MIN + (CO2_MAX - CO2_MIN) * load_fraction ** 0.8

    # Operational noise (combustion variability, fuel quality)
    co2_noise = rng.normal(0, 0.6, HOURS_PER_YEAR)

    co2_concentration = np.clip(co2_base + co2_noise, CO2_MIN, CO2_MAX)

    # ── 4. Energy Price (SAR/kWh) ───────────────────────────────────────
    #   SEC tiered structure reflecting Saudi industrial tariffs:
    #   • Off-peak (22:00–08:00): ~0.18 SAR/kWh
    #   • Shoulder (08:00–12:00, 17:00–22:00): ~0.22 SAR/kWh
    #   • Peak (12:00–17:00): ~0.26–0.32 SAR/kWh
    #   Summer multiplier: up to 1.3× in Jun–Sep
    #   Random spot-market variation: ±10 %
    price_base = np.where(
        (hours >= 22) | (hours < 8),
        PRICE_OFF_PEAK,                                         # off-peak
        np.where(
            (hours >= 12) & (hours < 17),
            PRICE_PEAK,                                         # peak
            PRICE_SHOULDER,                                     # shoulder
        )
    ).astype(float)

    # Summer premium (Jun–Sep, months 6–9): tariff surcharge ~15–30 %
    summer_multiplier = np.where(
        (months >= 6) & (months <= 9),
        1.0 + 0.15 * np.sin(np.pi * (months - 6) / 3),        # peaks in Aug
        1.0,
    )

    # Spot-market noise
    price_noise = rng.normal(0, 0.015, HOURS_PER_YEAR)

    energy_price = np.clip(
        price_base * summer_multiplier + price_noise,
        0.10,       # floor: no lower than 0.10 SAR/kWh
        0.42,       # ceiling: extreme peak
    )

    # ── 5. SIL Efficiency Score ─────────────────────────────────────────
    #   Score = CO2_Concentration / Energy_Price
    #   Higher → more CO2 available per unit of energy cost → better time to capture
    sil_score = co2_concentration / energy_price

    # ── 6. Capture Cost ($/tonne CO2) ───────────────────────────────────
    #   Inversely proportional to CO2 concentration (more dilute = costlier).
    #   Also affected by ambient temperature (higher temp → lower solvent
    #   absorption efficiency, higher regeneration energy).
    #
    #   Model: cost = base_cost / (CO2 ** 0.5) * temp_factor
    co2_norm = (co2_concentration - CO2_MIN) / (CO2_MAX - CO2_MIN)  # 0→1
    temp_factor = 1.0 + 0.15 * (ambient_temp - temp_annual_mean) / temp_annual_amp

    capture_cost_raw = CAPTURE_COST_MAX - (CAPTURE_COST_MAX - CAPTURE_COST_MIN) * co2_norm ** 0.7
    capture_cost = np.clip(
        capture_cost_raw * temp_factor + rng.normal(0, 1.0, HOURS_PER_YEAR),
        CAPTURE_COST_MIN,
        CAPTURE_COST_MAX,
    )

    # ── 7. Optimal Capture Windows (top 20 % of SIL Score) ─────────────
    score_threshold = np.percentile(sil_score, OPTIMAL_PERCENTILE)
    is_optimal = sil_score >= score_threshold

    # ── 8. Flexible CCS Status — Sequential State Machine ────────────
    #   Realistic operational constraints:
    #   • MIN_ACTIVE_HOURS  = 4  (thermal equilibrium of stripper reboiler)
    #   • MIN_COOLDOWN_HOURS = 2  (solvent circuit depressurization)
    #   • SOLVENT_BUFFER_CAP = 100% (rich-solvent tank capacity)
    #   • Buffer fill rate   ~ 8 %/hr during Solvent_Storage
    #   • Buffer drain rate  ~ 12 %/hr during Active (regen processes backlog)
    #   • When buffer >= 90 %, force Active to drain
    #   • Startup hour gets +3 % extra energy penalty
    #   • Shutdown hour gets reduced 5 % penalty (controlled cooldown)
    #
    #   Decision thresholds (pre-computed from full-year data):
    price_p80 = np.percentile(energy_price, 80)
    co2_median = np.median(co2_concentration)

    MIN_ACTIVE_HOURS = 4
    MIN_COOLDOWN_HOURS = 2
    BUFFER_FILL_RATE = 8.0      # % per hour in Solvent_Storage
    BUFFER_DRAIN_RATE = 12.0    # % per hour in Active (regen)
    BUFFER_FORCE_REGEN = 90.0   # force Active when buffer hits this

    # State arrays (sequential loop -- cannot vectorize due to state deps)
    n = HOURS_PER_YEAR
    ccs_status = np.empty(n, dtype='U16')
    ccs_transition = np.empty(n, dtype='U16')
    ccs_block_id = np.zeros(n, dtype=int)
    solvent_buffer = np.zeros(n, dtype=float)

    # State machine variables
    current_state = "Standby"     # starting state
    hours_in_state = 999          # large so first transition is allowed
    cooldown_remaining = 0        # hours of mandatory cooldown left
    buffer_level = 0.0            # rich-solvent tank level (0-100 %)
    block_counter = 0             # increments on each state change
    active_block_length = 0       # tracks planned length of current Active block

    for h in range(n):
        # What the SIL algorithm WANTS to do this hour (unconstrained)
        if is_optimal[h] or buffer_level >= BUFFER_FORCE_REGEN:
            desired = "Active"
        elif (energy_price[h] > price_p80
              and co2_concentration[h] > co2_median
              and buffer_level < BUFFER_FORCE_REGEN):
            desired = "Solvent_Storage"
        else:
            desired = "Standby"

        # ── Apply operational constraints ──────────────────────────────

        # If currently Active and haven't met minimum run time, stay Active
        if current_state == "Active" and hours_in_state < MIN_ACTIVE_HOURS:
            new_state = "Active"
        # If in cooldown after shutdown, must stay Standby
        elif cooldown_remaining > 0:
            new_state = "Standby"
        # If currently in Solvent_Storage, can switch freely (absorber is light)
        elif current_state == "Solvent_Storage":
            new_state = desired
        # Otherwise, honour the desired state
        else:
            new_state = desired

        # ── Detect state transitions ──────────────────────────────────
        if new_state != current_state:
            # Leaving Active -> enter cooldown
            if current_state == "Active":
                cooldown_remaining = MIN_COOLDOWN_HOURS
            block_counter += 1
            hours_in_state = 0
            current_state = new_state
        else:
            hours_in_state += 1

        # Decrement cooldown
        if cooldown_remaining > 0 and new_state == "Standby":
            cooldown_remaining -= 1

        # ── Determine transition sub-state ────────────────────────────
        if new_state == "Active":
            if hours_in_state == 0:
                transition = "Startup"
            else:
                transition = "Running"
        elif new_state == "Solvent_Storage":
            transition = "Absorbing"
        else:
            if cooldown_remaining > 0:
                transition = "Cooldown"
            else:
                transition = "Idle"

        # ── Update solvent buffer ─────────────────────────────────────
        if new_state == "Solvent_Storage":
            buffer_level = min(100.0, buffer_level + BUFFER_FILL_RATE)
        elif new_state == "Active":
            buffer_level = max(0.0, buffer_level - BUFFER_DRAIN_RATE)
        # Standby: buffer stays (no leak, sealed tank)

        # ── Record ────────────────────────────────────────────────────
        ccs_status[h] = new_state
        ccs_transition[h] = transition
        ccs_block_id[h] = block_counter
        solvent_buffer[h] = round(buffer_level, 1)

    # ── Mark shutdown transitions retroactively ──────────────────────
    #   The last hour of each Active block is re-labelled "Shutdown"
    for h in range(n - 1):
        if ccs_status[h] == "Active" and ccs_status[h + 1] != "Active":
            ccs_transition[h] = "Shutdown"
    # Handle the very last hour
    if ccs_status[-1] == "Active":
        ccs_transition[-1] = "Shutdown"

    # ── 9. Energy Penalty & Net Power Output ────────────────────────────
    #   Active-Running : 10-15 % (scales with CO2 norm)
    #   Active-Startup : base + 3 % extra (thermal ramp-up)
    #   Active-Shutdown: flat 5 % (controlled cooldown)
    #   Solvent_Storage: 3-5 % (absorber fans + pumps, no regen)
    #   Standby        : 0 %
    penalty_active_base = ENERGY_PENALTY_MIN + (
        (ENERGY_PENALTY_MAX - ENERGY_PENALTY_MIN) * co2_norm
    )
    penalty_solvent = 0.03 + 0.02 * co2_norm       # 3-5 %

    energy_penalty = np.where(
        (ccs_status == "Active") & (ccs_transition == "Startup"),
        penalty_active_base + 0.03,                 # startup: base + 3 %
        np.where(
            (ccs_status == "Active") & (ccs_transition == "Shutdown"),
            0.05,                                   # shutdown: flat 5 %
            np.where(
                ccs_status == "Active",
                penalty_active_base,                # running: normal 10-15 %
                np.where(
                    ccs_status == "Solvent_Storage",
                    penalty_solvent,                # absorber only: 3-5 %
                    0.0,                            # standby: 0 %
                ),
            ),
        ),
    )

    net_power = gross_power * (1.0 - energy_penalty)

    # ── Assemble DataFrame ───────────────────────────────────────────────
    df = pd.DataFrame({
        "Timestamp":                timestamps,
        "Hour_of_Day":              hours,
        "Day_of_Year":              day_of_year,
        "Month":                    months,
        "Ambient_Temperature_C":    np.round(ambient_temp, 1),
        "Gross_Power_Output_MW":    np.round(gross_power, 1),
        "CO2_Concentration_pct":    np.round(co2_concentration, 2),
        "Energy_Price_SAR_kWh":     np.round(energy_price, 4),
        "SIL_Efficiency_Score":     np.round(sil_score, 2),
        "Capture_Cost_USD_tonne":   np.round(capture_cost, 2),
        "Optimal_Capture_Window":   is_optimal,
        "CCS_Status":               ccs_status,
        "CCS_Transition":           ccs_transition,
        "CCS_Block_ID":             ccs_block_id,
        "Solvent_Buffer_pct":       solvent_buffer,
        "Energy_Penalty_pct":       np.round(energy_penalty * 100, 2),
        "Net_Power_Output_MW":      np.round(net_power, 1),
    })

    return df


def print_summary(df: pd.DataFrame) -> None:
    """Print a concise summary of the generated dataset to the console."""
    sep = "=" * 72
    print(f"\n{sep}")
    print("  SIL Flexible CCS -- Jubail NGCC Synthetic Dataset Summary")
    print(f"{sep}\n")

    print(f"  Rows               : {len(df):,}")
    print(f"  Timeframe          : {df['Timestamp'].iloc[0]} to {df['Timestamp'].iloc[-1]}")
    print(f"  Columns            : {len(df.columns)}")
    print()

    # Key variable ranges
    stats = {
        "Ambient Temperature (C)":   ("Ambient_Temperature_C",   "{:.1f}"),
        "Gross Power Output (MW)":   ("Gross_Power_Output_MW",   "{:.1f}"),
        "CO2 Concentration (%)":     ("CO2_Concentration_pct",   "{:.2f}"),
        "Energy Price (SAR/kWh)":    ("Energy_Price_SAR_kWh",    "{:.4f}"),
        "SIL Efficiency Score":      ("SIL_Efficiency_Score",    "{:.2f}"),
        "Capture Cost ($/tonne)":    ("Capture_Cost_USD_tonne",  "{:.2f}"),
        "Energy Penalty (%)":        ("Energy_Penalty_pct",      "{:.2f}"),
        "Net Power Output (MW)":     ("Net_Power_Output_MW",     "{:.1f}"),
        "Solvent Buffer (%)":        ("Solvent_Buffer_pct",      "{:.1f}"),
    }

    print("  {:<30s}  {:>10s}  {:>10s}  {:>10s}".format(
        "Variable", "Min", "Mean", "Max"))
    print("  " + "-" * 64)
    for label, (col, fmt) in stats.items():
        mn = df[col].min()
        avg = df[col].mean()
        mx = df[col].max()
        print("  {:<30s}  {:>10s}  {:>10s}  {:>10s}".format(
            label, fmt.format(mn), fmt.format(avg), fmt.format(mx)))

    print()

    # CCS status distribution
    status_counts = df["CCS_Status"].value_counts()
    total = len(df)
    print("  CCS Status Distribution:")
    for status in ["Active", "Solvent_Storage", "Standby"]:
        count = status_counts.get(status, 0)
        pct = count / total * 100
        bar = "#" * int(pct / 2)
        print(f"    {status:<18s}  {count:>5,} hrs  ({pct:5.1f}%)  {bar}")

    print()

    # CCS transition distribution
    trans_counts = df["CCS_Transition"].value_counts()
    print("  CCS Transition Distribution:")
    for tr in ["Startup", "Running", "Shutdown", "Absorbing", "Cooldown", "Idle"]:
        count = trans_counts.get(tr, 0)
        print(f"    {tr:<14s}  {count:>5,} hrs")

    print()

    # Operational block analysis
    n_blocks = df["CCS_Block_ID"].max()
    active_blocks = df[df["CCS_Status"] == "Active"].groupby("CCS_Block_ID").size()
    if len(active_blocks) > 0:
        print(f"  CCS Operational Blocks:")
        print(f"    Total blocks (all types): {n_blocks}")
        print(f"    Active blocks           : {len(active_blocks)}")
        print(f"    Avg Active block length : {active_blocks.mean():.1f} hrs")
        print(f"    Min Active block length : {active_blocks.min()} hrs")
        print(f"    Max Active block length : {active_blocks.max()} hrs")
    print()

    # Solvent buffer stats
    buf = df["Solvent_Buffer_pct"]
    print(f"  Solvent Buffer (Rich-Solvent Tank):")
    print(f"    Max level reached      : {buf.max():.1f} %")
    print(f"    Avg level (non-zero)   : {buf[buf > 0].mean():.1f} %" if (buf > 0).any() else "    Never used")
    print(f"    Hours buffer > 0       : {(buf > 0).sum():,}")
    print()

    # Optimal window stats
    optimal = df[df["Optimal_Capture_Window"]]
    print(f"  Optimal Capture Windows  : {len(optimal):,} hours (top 20 %)")
    print(f"    Avg SIL Score          : {optimal['SIL_Efficiency_Score'].mean():.2f}")
    print(f"    Avg CO2                : {optimal['CO2_Concentration_pct'].mean():.2f} %")
    print(f"    Avg Energy Price       : {optimal['Energy_Price_SAR_kWh'].mean():.4f} SAR/kWh")
    print(f"    Avg Capture Cost       : ${optimal['Capture_Cost_USD_tonne'].mean():.2f}/tonne")

    print()

    # Energy penalty impact
    active_mask = df["CCS_Status"] == "Active"
    if active_mask.any():
        avg_gross = df.loc[active_mask, "Gross_Power_Output_MW"].mean()
        avg_net = df.loc[active_mask, "Net_Power_Output_MW"].mean()
        avg_penalty = df.loc[active_mask, "Energy_Penalty_pct"].mean()
        startup_penalty = df.loc[df["CCS_Transition"] == "Startup", "Energy_Penalty_pct"].mean()
        print(f"  Energy Penalty (Active CCS):")
        print(f"    Avg Gross Output       : {avg_gross:.1f} MW")
        print(f"    Avg Net Output         : {avg_net:.1f} MW")
        print(f"    Avg Penalty (running)  : {avg_penalty:.2f} %")
        print(f"    Avg Penalty (startup)  : {startup_penalty:.2f} %")
        print(f"    Avg MW Lost            : {avg_gross - avg_net:.1f} MW")

    print(f"\n{sep}\n")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n  Generating Jubail NGCC Flexible CCS dataset (8,760 hourly rows)...")
    df = generate_jubail_ngcc_dataset(seed=SEED)

    # Save to CSV
    output_path = "sil_jubail_ngcc_dataset.csv"
    df.to_csv(output_path, index=False)
    print(f"  [OK] Saved to {output_path}")

    # Print summary
    print_summary(df)

    # Quick preview
    print("  First 5 rows:\n")
    print(df.head().to_string(index=False))
    print("\n  Last 5 rows:\n")
    print(df.tail().to_string(index=False))
    print()
