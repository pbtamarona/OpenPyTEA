"""Demo: value errors in five cost_correlations.csv rows taken via Leal Perez (2019) Table 6.2.

Compares the cost the package gives today with the cost from the original sources
(Pandolfo 2014 Table 8.3; Manzolini et al. 2013 Table 3; Parkinson et al. 2017).
Costs are in each row's own cost year (no CEPCI escalation), USD.
"""

from openpytea.equipment import CostCorrelationDB

HP_TO_MW = 0.745700e-3   # 1 hp = 0.7457 kW
EUR_USD_2008 = 1.4708    # ECB annual average 2008 (CSV convention: cost-year average rate)
PANDOLFO_EUR_PER_USD = 0.735  # Pandolfo (2014) p. 89: USD prices converted at 0.735 EUR/USD

# key: (S0, C0 in USD, exponent, cost year, what changes)
proposed = {
    "h2_compressor_pandolfo_1987": (
        1 * HP_TO_MW, 0.0012e6 / PANDOLFO_EUR_PER_USD, 0.82, 1987,
        "S0 = 1 hp (not 1 MWe); C0 = 0.0012 MEUR back to USD at Pandolfo's 0.735"),
    "mea_ccs_technology_2011": (
        38.4, 29.0e6 * EUR_USD_2008, 0.80, 2008,
        "C0 = 29.0 MEUR (2008), not 28.95 MEUR (2011)"),
    "co2_compressor_manzolini_2011": (
        13.0, 9.9e6 * EUR_USD_2008, 0.67, 2008,
        "C0 = 9.9 MEUR (2008), not 9.95 MEUR (2011)"),
    "burner_parkinson_2016": (
        81.3, 0.16e6, 0.60, 2016,
        "C0 = USD 0.16M as Parkinson states (thesis copied USD as EUR, CSV converted again)"),
    "electric_arc_furnace_parkinson_2016": (
        175.0, 0.77 * 64.4e6, 0.60, 2016,
        "C0 = 77% x USD 64.4M = USD 49.6M (thesis converted to EUR at 0.88, CSV back at 1.11)"),
}

# Typical sizes, in each row's CSV units
sizes = {
    "h2_compressor_pandolfo_1987": [1.0, 10.0],          # MW
    "mea_ccs_technology_2011": [38.4, 100.0],            # kg/s CO2 captured
    "co2_compressor_manzolini_2011": [13.0, 30.0],       # MW
    "burner_parkinson_2016": [81.3],                     # m^3
    "electric_arc_furnace_parkinson_2016": [175.0],      # MWe
}

# Old CSV values (before the fix), for comparison: key: (b, n, cost year)
old = {
    "h2_compressor_pandolfo_1987": (1200.0, 0.82, 1987),
    "mea_ccs_technology_2011": (2173693.911, 0.8, 2011),
    "co2_compressor_manzolini_2011": (2480252.151, 0.67, 2011),
    "burner_parkinson_2016": (12687.86748, 0.6, 2016),
    "electric_arc_furnace_parkinson_2016": (2202687.19, 0.6, 2016),
}
new_key = {"mea_ccs_technology_2011": "mea_ccs_manzolini_2008",
           "co2_compressor_manzolini_2011": "co2_compressor_manzolini_2008"}

db = CostCorrelationDB()
for key, (s0, c0, f, year, why) in proposed.items():
    b_old, n_old, y_old = old[key]
    k = new_key.get(key, key)
    print(f"\n{key} -> {k}\n  {why}")
    print(f"  cost year: {y_old} -> {year}")
    for s in sizes[key]:
        before = b_old * s ** n_old
        s_new = s / HP_TO_MW if key.startswith("h2_") else s  # MW -> hp input
        expected = c0 * (s / s0) ** f
        package, _, y = db.evaluate(k, s_new)
        assert y == year and abs(package / expected - 1) < 1e-6, (k, package, expected)
        print(f"  S = {s:>6}: before {before:>14,.0f}   now {package:>14,.0f}   ratio {package / before:8.2f}x")
print("\nPackage now matches the source values for all five rows.")
