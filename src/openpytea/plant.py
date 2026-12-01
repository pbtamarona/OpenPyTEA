import math
import warnings

import numpy as np
import pandas as pd
from copy import deepcopy
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any, List, Dict, Literal, Optional, TypedDict
from scipy.optimize import root_scalar

from openpytea.equipment import CompositeEquipment, Equipment

# Operator wage [currency/h] used when operator_hourly_rate sets no "rate"
DEFAULT_OPERATOR_HOURLY_RATE = 38.11


# ----------------------------------------------------------------------
# Configuration types: annotate a config as ``config: PlantConfig = {...}``
# and IDEs complete its keys and values and flag typos. They only describe
# the dict; Plant still accepts any plain dict at runtime. Every key is
# optional (total=False), and values allow None because None removes a
# nested key in update_configuration.
# ----------------------------------------------------------------------

# A scalar, or an array of scenario values
Number = float | Sequence[float] | np.ndarray

Country = Literal[
    "United States", "Canada", "Mexico", "Brazil", "China", "Japan",
    "Southeast Asia", "Australia", "India", "Middle East", "France",
    "Germany", "Italy", "Netherlands", "Russia", "United Kingdom",
]
# All regions; which ones are valid depends on the country
Region = Literal[
    "Gulf Coast", "East Coast", "West Coast", "Midwest",  # United States
    "Ontario", "Fort McMurray",                           # Canada
    "imported", "indigenous",                             # China
]


class Dependency(TypedDict, total=False):
    """Makes a quantity follow others.

    Example: ``{"depends_on": {"production:methanol": 9.3}}``.
    """
    depends_on: dict[str, float]
    offset: float


class Uncertainty(TypedDict, total=False):
    """Monte Carlo distribution of one input."""
    dist_id: int
    std: float
    min: float
    max: float
    loc: float
    mean: float
    scale: float
    shape: float | Sequence[float]
    minimum: float
    maximum: float
    noise: float
    dependency: Dependency | None


class OpexInput(TypedDict, total=False):
    """One ``variable_opex_inputs`` entry."""
    consumption: Number
    price: Number
    consumption_uncertainty: Uncertainty | None
    price_uncertainty: Uncertainty | None
    consumption_dependency: Dependency | None


class ProductInput(TypedDict, total=False):
    """One ``plant_products`` entry; the first product is the main one."""
    production: Number
    price: Number
    production_uncertainty: Uncertainty | None
    price_uncertainty: Uncertainty | None
    production_dependency: Dependency | None


class OperatorRate(TypedDict, total=False):
    """``operator_hourly_rate``, e.g. ``{"rate": 35}``."""
    rate: Number
    rate_uncertainty: Uncertainty | None
    dependency: Dependency | None


class ProjectUncertainties(TypedDict, total=False):
    fixed_capital_factor: Uncertainty | None
    fixed_opex_factor: Uncertainty | None
    project_lifetime: Uncertainty | None
    interest_rate: Uncertainty | None
    plant_utilization: Uncertainty | None
    tax_rate: Uncertainty | None


class FixedCapitalFactors(TypedDict, total=False):
    osbl: float | None
    de: float | None
    contingency: float | None


class FixedCapitalComponents(TypedDict, total=False):
    osbl: float | None
    dne: float | None
    contingency: float | None


class FixedOpexFactors(TypedDict, total=False):
    supervision: float | None
    direct_salary_overhead: float | None
    laboratory_charges: float | None
    maintenance: float | None
    taxes_insurance: float | None
    rent_of_land: float | None
    environmental_charges: float | None
    operating_supplies: float | None
    general_plant_overhead: float | None
    working_capital: float | None
    working_capital_interest: float | None
    patents_royalties: float | None
    distribution_selling: float | None
    rnd: float | None


class FixedOpexComponents(TypedDict, total=False):
    supervision_costs: float | None
    direct_salary_overhead: float | None
    laboratory_charges: float | None
    maintenance_costs: float | None
    taxes_insurance_costs: float | None
    rent_of_land_costs: float | None
    environmental_charges: float | None
    operating_supplies: float | None
    general_plant_overhead: float | None
    interest_working_capital: float | None
    patents_royalties: float | None
    distribution_selling_costs: float | None
    RnD_costs: float | None


class Depreciation(TypedDict, total=False):
    method: Literal["straight_line", "declining_balance", "macrs"]
    life: float | None
    db_factor: float
    salvage_fraction: float
    macrs_class: Literal[3, 5, 7, 10, 15, 20]
    convention: Literal["half_year"]
    service_start_year: int | None


class PlantConfig(TypedDict, total=False):
    """
    The settings dict ``Plant`` takes. See the configuration reference in
    the Plant user guide for what each key means and its default.
    """
    plant_name: str
    process_type: Literal["Solids", "Fluids", "Mixed"]
    country: Country
    region: Region | None
    currency: str
    exchange_rate: Number
    loc_factor: Number | None
    equipment: Sequence[Equipment | CompositeEquipment]
    interest_rate: Number
    project_lifetime: Number
    plant_utilization: Number
    tax_rate: Number
    working_capital: Number | None
    depreciation: Depreciation | None
    capex_ramp: Sequence[float] | None
    production_ramp: Sequence[float] | None
    fixed_opex_ramp: Sequence[float] | None
    variable_opex_ramp: Sequence[float] | None
    additional_capex_years: Mapping[str, int] | Sequence[int] | np.ndarray | None
    additional_capex_cost: Mapping[str, float] | Sequence[float] | np.ndarray | None
    production_type: Literal["continuous", "batch"]
    operators_per_shift: Number | None
    operators_hired: Number | None
    operator_hourly_rate: OperatorRate | Number
    working_weeks_per_year: Number
    working_shifts_per_week: Number
    operating_shifts_per_day: Number
    fc: Number | None
    fp: Number | None
    fixed_capital_factors: FixedCapitalFactors
    fixed_capital_components: FixedCapitalComponents
    fixed_opex_factors: FixedOpexFactors
    fixed_opex_components: FixedOpexComponents
    variable_opex_inputs: dict[str, OpexInput | None]
    plant_products: dict[str, ProductInput | None]
    project_uncertainties: ProjectUncertainties


class Plant:
    """
    Plant class for techno-economic analysis of industrial processing plants.
    This class models capital costs, operating expenses, revenue, and
    financial metrics for chemical/process plants. It supports multiple
    process types (Solids, Fluids, Mixed), geographic locations with regional
    cost factors, and comprehensive cash flow analysis.
    Attributes:
        processTypes (dict): Cost multipliers for different process categories
                            (OS, DE, X).
        locFactors (dict): Geographic location factors for capital cost
                            adjustments.
        config (dict): Copy of the configuration as given at creation. It is
            a snapshot: update_configuration() and direct attribute edits do
            not change it. For the current settings use
            ``to_dict()["plant_configuration"]``.
        Configuration Parameters:
            name (str): Plant name identifier.
            process_type (str): Type of process
                                ("Solids", "Fluids", or "Mixed").
            country (str): Country location for cost factor lookup.
                            Default: "United States".
            region (str): Regional area within country. Default: "Gulf Coast".
            currency (str): Currency code (e.g., "USD"). Default: "USD".
            exchange_rate (float): Conversion factor to base currency.
                                    Default: 1.0.
            interest_rate (float): Discount rate for NPV calculations.
                                    Default: 0.09.
            project_lifetime (int or array): Plant operating life in years.
                                            Default: 20.
            plant_utilization (float): Capacity utilization factor (0-1).
                                        Default: 1.
            tax_rate (float): Corporate tax rate for cash flow. Default: 0.
            working_capital (float or None): Working capital requirement.
                                                Auto-calculated if None.
            depreciation (dict or None): Depreciation method configuration.
        Cash Flow Profiles:
            capex_ramp (list or None): Fraction of fixed capital spent in each
                construction year. Must be a 1-D list of non-negative numbers
                that sum to 1.0. Length must be less than project_lifetime.
                Working capital is drawn in the final construction year and
                released at the end of the project.
                Default: [0.3, 0.6, 0.1] (3-year build).
            production_ramp (list or None): Nameplate capacity utilisation
                fraction for each project year (0–1). Values must be between
                0 and 1. If shorter than project_lifetime the remaining years
                are set to 1.0 (full capacity). Length must not exceed
                project_lifetime.
                Default: [0, 0, 0.4, 0.8] (full capacity from year 4 on).
            fixed_opex_ramp (list or None): Fraction of the annual fixed
                OPEX charged in each project year (>= 0; values above 1
                model start-up overspend). Years beyond the list are 1.0.
                Length must not exceed project_lifetime.
                Default: None (full fixed OPEX from the first production
                year on, none during construction).
            variable_opex_ramp (list or None): Fraction of the annual
                variable OPEX charged in each project year, with the same
                rules as fixed_opex_ramp. Default: None (follows
                production_ramp).
        Capital Cost Factors:
            loc_factor (float or None): Location factor applied to ISBL.
                                        Overrides country/region lookup when
                                        set. Default: None.
            fixed_capital_factors (dict): Override the multipliers used to
                calculate individual fixed capital components. Any subset of
                keys may be supplied; omitted keys fall back to processTypes
                defaults.
                Keys and defaults (process-type dependent):
                    "osbl"        – fraction of ISBL       (e.g. 0.3 for Fluids)
                    "de"          – fraction of ISBL+OSBL  (e.g. 0.3 for Fluids)
                    "contingency" – fraction of ISBL+OSBL  (e.g. 0.1 for all types)
            fixed_capital_components (dict): Override the computed cost value
                of individual fixed capital components directly. Takes
                precedence over fixed_capital_factors for the same component.
                Keys match attribute names:
                    "osbl", "dne", "contingency"
        Labor & Operations:
            operators_per_shift (int or None): Manual input or auto-calculated.
            operators_hired (int or None): Total operators needed;
                                            auto-calculated if None.
            production_type (str): "continuous" or "batch". Only affects
                calculate_operators_per_shift, applying the chart's minimum
                of 3 operators/shift for batch processes. Does not change
                capital, OPEX, or cash-flow calculations elsewhere, which are
                indifferent to production mode. Default: "continuous".
            operator_hourly_rate (dict or float): Wage rate for operators,
                e.g. ``{"rate": 25}``. Monte Carlo uncertainty goes in a
                nested ``"rate_uncertainty"`` dict (same ``std``/``min``/
                ``max``/``dist_id`` fields as ``price_uncertainty`` etc.);
                the legacy flat layout (those fields alongside ``"rate"``)
                is still accepted.
            working_weeks_per_year (int): Annual working weeks. Default: 49.
            working_shifts_per_week (int): Shifts per week. Default: 5.
            operating_shifts_per_day (int): Daily operating shifts. Default: 3.
        Equipment & Economics:
            equipment_list (list): Equipment objects with cost data.
            variable_opex_inputs (dict): Variable operating cost inputs
                                        (consumption, price).
            plant_products (dict): Product specifications
                                    (production rate, price).
            fc (float): Fixed capital cost multiplier for installed costs.
            fp (float): Fixed OPEX cost multiplier.
        Fixed OPEX Customisation:
            fixed_opex_factors (dict): Override the multipliers used to
                calculate individual fixed OPEX components. Any subset of keys
                may be supplied; omitted keys fall back to defaults.
                Keys and defaults:
                    "supervision"           – 0.25 × operating_labor_costs
                    "direct_salary_overhead"– 0.50 × (labor + supervision)
                    "laboratory_charges"    – 0.10 × operating_labor_costs
                    "maintenance"           – 0.05 × ISBL
                    "taxes_insurance"       – 0.015 × ISBL
                    "rent_of_land"          – 0.015 × (ISBL + OSBL)
                    "environmental_charges" – 0.01  × (ISBL + OSBL)
                    "operating_supplies"    – 0.009 × ISBL
                    "general_plant_overhead"– 0.65  × (labor + supervision
                                                        + direct_salary_overhead)
                    "working_capital"       – 0.15 × fixed_capital
                    "working_capital_interest"
                                            – 0.0 × working_capital
                                              (>0 = debt-funded convention)
                    "patents_royalties"     – 0.02 × cash cost of production
                    "distribution_selling"  – 0.02 × cash cost of production
                    "rnd"                   – 0.03 × cash cost of production
            fixed_opex_components (dict): Override the computed cost value of
                individual fixed OPEX components directly. Takes precedence
                over fixed_opex_factors for the same component. Downstream
                components that depend on an overridden value use the
                overridden value in their own calculation.
                Keys match attribute names:
                    "supervision_costs", "direct_salary_overhead",
                    "laboratory_charges", "maintenance_costs",
                    "taxes_insurance_costs", "rent_of_land_costs",
                    "environmental_charges", "operating_supplies",
                    "general_plant_overhead", "interest_working_capital",
                    "patents_royalties", "distribution_selling_costs",
                    "RnD_costs"
        Additional Capex:
            additional_capex_cost (dict or list): One-off capital costs,
                named as ``{"exploration": 1e6, ...}`` or unnamed as a list.
            additional_capex_years (dict or list): Project year of each
                cost: ``{"exploration": 10, ...}`` with the same names (or
                a list in the same order), or a list matching an unnamed
                cost list.
        Monte Carlo:
            project_uncertainties (dict): Per-parameter uncertainty settings
                for Monte Carlo simulation. Each key maps to a sub-dict with
                optional fields ``std``, ``min``, and ``max``. Omitting a key
                uses the built-in default distribution. Setting ``std=0``
                disables sampling for that parameter (default for
                plant_utilization and tax_rate). Supported keys:
                    "fixed_capital_factor" – std=0.3,  min=0.25, max=1.75
                    "fixed_opex_factor"    – std=0.3,  min=0.25, max=1.75
                    "project_lifetime"     – std=5,    min/max auto (±2σ, ≥5)
                    "interest_rate"        – std=0.03, min/max auto (±2σ, ≥0.02)
                    "plant_utilization"    – std=0     (fixed unless overridden)
                    "tax_rate"             – std=0     (fixed unless overridden)
            monte_carlo_inputs (dict or None): Stochastic input distributions
                populated after running monte_carlo().
            monte_carlo_metrics (dict or None): Distribution results populated
                after running monte_carlo().
    Example:
        >>> config: PlantConfig = {  # annotation optional; any dict works
        ...     "plant_name": "Example Plant",
        ...     "process_type": "Fluids",
        ...     "country": "United States",
        ...     "region": "Gulf Coast",
        ...     "equipment": [equipment_obj],
        ...     "plant_products": {"product_A": {"production": 100,
                                    "price": 50}},
        ... }
        >>> plant = Plant(config)
        >>> plant.calculate_all(print_results=True)
        >>> npv = plant.calculate_npv()
    """
    processTypes = {
        "Solids": {"OS": 0.4, "DE": 0.2, "X": 0.1},
        "Fluids": {"OS": 0.3, "DE": 0.3, "X": 0.1},
        "Mixed": {"OS": 0.4, "DE": 0.25, "X": 0.1},
    }

    locFactors = {
        "United States": {
            "Gulf Coast": 1.00,
            "East Coast": 1.04,
            "West Coast": 1.07,
            "Midwest": 1.02,
        },
        "Canada": {"Ontario": 1.00, "Fort McMurray": 1.60},
        "Mexico": 1.03,
        "Brazil": 1.14,
        "China": {"imported": 1.12, "indigenous": 0.61},
        "Japan": 1.26,
        "Southeast Asia": 1.12,
        "Australia": 1.21,
        "India": 1.02,
        "Middle East": 1.07,
        "France": 1.13,
        "Germany": 1.11,
        "Italy": 1.14,
        "Netherlands": 1.19,
        "Russia": 1.53,
        "United Kingdom": 1.02,
    }

    # Settings set in __init__ from the configuration (see _SCALARS), so
    # type checkers and IDEs know them. Numbers may hold scenario arrays.
    name: str
    process_type: str
    country: str
    region: str | None
    currency: str
    exchange_rate: float
    working_capital: Any  # number or array; None until computed if not given
    interest_rate: float
    project_lifetime: int
    plant_utilization: float
    tax_rate: float
    depreciation: dict | None
    operators_per_shift: float | None
    operators_hired: float | None
    production_type: str
    working_weeks_per_year: float
    working_shifts_per_week: float
    operating_shifts_per_day: float
    additional_capex_years: Any  # {name: year}, list or array, or None
    additional_capex_cost: Any  # {name: cost}, list or array, or None
    fc: float | None
    fp: float | None
    capex_ramp: Sequence[float] | None
    production_ramp: Sequence[float] | None
    fixed_opex_ramp: Sequence[float] | None
    variable_opex_ramp: Sequence[float] | None
    loc_factor: float | None
    operator_hourly_rate: dict
    project_uncertainties: dict
    variable_opex_inputs: dict
    plant_products: dict
    fixed_opex_factors: dict
    fixed_opex_components: dict

    def __init__(self, configuration: PlantConfig | dict):
        """Initialize plant from a configuration dictionary."""
        # Snapshot of the input as given; never updated afterwards
        self.config = deepcopy(configuration)
        configuration = _own_copy(configuration)

        for key, (attr, default) in _SCALARS.items():
            setattr(self, attr, configuration.get(key, default))
        # User-provided working capital is kept as-is; an auto-computed
        # one must track fixed_capital on every recalculation
        self._working_capital_fixed = self.working_capital is not None

        self.equipment_list = configuration.get("equipment", [])
        for key in ("operator_hourly_rate", "project_uncertainties",
                    "variable_opex_inputs", "plant_products",
                    "fixed_opex_factors", "fixed_opex_components"):
            setattr(self, key, configuration.get(key, {}))
        _validate_project_uncertainties(self.project_uncertainties)
        self.fixed_capital_factors = (
            configuration.get("fixed_capital_factors") or {}
        )
        self.fixed_capital_components = (
            configuration.get("fixed_capital_components") or {}
        )

        self.monte_carlo_inputs = None
        self.monte_carlo_metrics = None

    def update_configuration(self, configuration: PlantConfig | dict):
        """
        Update plant parameters while preserving nested structures.

        Top-level scalar keys overwrite existing values. Nested dicts
        (``variable_opex_inputs``, ``plant_products``, ``operator_hourly_rate``,
        ``project_uncertainties``, ``fixed_opex_factors``,
        ``fixed_capital_factors``) are deep-merged rather than replaced.
        Inside these nested dicts, a value of ``None`` removes that key,
        e.g. ``{"variable_opex_inputs": {"steam": None}}`` drops steam.
        Top-level ``None`` (e.g. ``"loc_factor": None``) still just sets
        the scalar to ``None``.

        Parameters
        ----------
        configuration : dict
            Partial or full plant configuration. Only supplied keys are updated.

        Notes
        -----
        ``plant.config`` keeps the configuration as given at creation and is
        not changed here; ``to_dict()["plant_configuration"]`` gives the
        current settings.
        """
        configuration = _own_copy(configuration)

        for key, (attr, _) in _SCALARS.items():
            if key in configuration:
                setattr(self, attr, configuration[key])
        if "equipment" in configuration:
            self.equipment_list = configuration["equipment"]
        if "working_capital" in configuration:
            self._working_capital_fixed = self.working_capital is not None

        for key in ("fixed_capital_factors", "fixed_capital_components",
                    "fixed_opex_factors", "fixed_opex_components"):
            if key in configuration:
                merged = {**getattr(self, key), **configuration[key]}
                setattr(self, key,
                        {k: v for k, v in merged.items() if v is not None})

        # merge nested dicts without clobbering; None deletes the key
        def recursive_update(original, updates):
            for key, value in updates.items():
                if value is None:
                    original.pop(key, None)
                elif isinstance(value, dict) and isinstance(
                    original.get(key), dict
                ):
                    recursive_update(original[key], value)
                else:
                    original[key] = value

        def clear_superseded_uncertainty(original, updates,
                                          dep_key, unc_key=None):
            """
            Drop an entry's pre-existing *absolute-value* uncertainty spec
            when ``updates`` turns it into a dependency-driven one.

            Merging (rather than replacing) is right for ordinary config,
            but an item's absolute-value uncertainty stops being meaningful
            the moment it becomes a dependent: its value is then set by the
            dependency, and its uncertainty block is reinterpreted as
            *additive noise* around that. Leftover ``std``/``scale`` would
            raise a confusing error naming a key the caller never wrote,
            and leftover ``min``/``max`` would silently be re-read as
            noise-band bounds -- shifting the dependent off its DAG line
            with no warning at all. So a call that introduces ``dep_key``
            clears the stale keys first, leaving only what that call
            itself specifies.

            ``unc_key`` names the nested sub-dict holding the spec for
            process items (e.g. ``"consumption_uncertainty"``); economic
            scalars keep those fields inline, so it is ``None`` for them.
            """
            for name, incoming in updates.items():
                # None removes the dependency, so nothing is superseded
                if not isinstance(incoming, dict) or incoming.get(dep_key) is None:
                    continue
                existing = original.get(name)
                if not isinstance(existing, dict):
                    continue
                if unc_key is None:
                    for stale in _ABSOLUTE_UNCERTAINTY_KEYS:
                        existing.pop(stale, None)
                elif isinstance(existing.get(unc_key), dict):
                    for stale in _ABSOLUTE_UNCERTAINTY_KEYS:
                        existing[unc_key].pop(stale, None)

        # (attribute, dependency key, nested uncertainty sub-dict key)
        for key, dep_key, unc_key in (
            ("variable_opex_inputs", "consumption_dependency",
             "consumption_uncertainty"),
            ("plant_products", "production_dependency",
             "production_uncertainty"),
            ("operator_hourly_rate", "dependency", None),
            ("project_uncertainties", "dependency", None),
        ):
            if key not in configuration:
                continue
            updates = configuration[key]
            if getattr(self, key, None) is None:
                setattr(self, key, {})
            original = getattr(self, key)
            if key == "operator_hourly_rate":
                # a single entry, not a dict of named entries
                clear_superseded_uncertainty(
                    {key: original}, {key: updates}, dep_key,
                )
            else:
                clear_superseded_uncertainty(
                    original, updates, dep_key, unc_key,
                )
            recursive_update(original, updates)

        if "project_uncertainties" in configuration:
            _validate_project_uncertainties(self.project_uncertainties)

        self._warn_dangling_dependencies()

    def _warn_dangling_dependencies(self):
        """Warn about dependencies that point at a missing opex item or product."""
        from openpytea.helpers import _collect_dependency_specs

        existing = {"consumption": self.variable_opex_inputs,
                    "production": self.plant_products}
        for (kind, name), dep in _collect_dependency_specs(self).items():
            weights = dep.get("depends_on") if isinstance(dep, dict) else None
            for spec in weights or {}:
                parent_kind, _, parent = str(spec).partition(":")
                # malformed specs are left for the analyses to report
                if parent_kind in existing and parent not in existing[parent_kind]:
                    warnings.warn(
                        f"{kind}:{name} depends on {spec}, which no longer "
                        "exists; remove that dependency too, or analyses "
                        "(monte_carlo, tornado_data, ...) will fail.",
                        stacklevel=3,
                    )

    def calculate_purchased_cost(self, print_results=False):
        """
        Sum equipment purchased costs with exchange rate conversion.

        Parameters
        ----------
        print_results : bool, optional
            Print a per-equipment cost breakdown. Default is False.

        Returns
        -------
        float
            Total purchased cost in plant currency.
        """
        self.purchased_cost = sum(
            equipment.purchased_cost
            for equipment in self.equipment_list
        ) * self.exchange_rate

        if print_results:
            # Print the results
            print("Purchased cost estimation")
            print("===================================")
            for equipment in self.equipment_list:
                cost = equipment.purchased_cost * self.exchange_rate
                print(
                    f"  - {equipment.name}: {cost:,.2f} "
                    f"{self.currency}"
                )
            print("===================================")
            print(
                f"Total Purchased Cost: "
                f"{self.purchased_cost:,.2f} {self.currency}"
            )
        else:
            return self.purchased_cost

    def _used_region(self):
        """Region if the country has regional factors, else None."""
        if isinstance(self.locFactors.get(self.country), dict):
            return self.region
        return None

    def _resolve_loc_factor(self) -> float:
        """
        Resolve the location factor from explicit override or country/region lookup.

        Returns
        -------
        float
            Resolved location factor.

        Raises
        ------
        ValueError
            If the plant's country or region is not found in ``locFactors``
            and no explicit ``loc_factor`` is set.
        """
        if self.loc_factor is not None:
            return self.loc_factor

        if self.country not in self.locFactors:
            raise ValueError(
                f"Country not found: {self.country}. "
                f"Available countries: {list(self.locFactors.keys())}"
            )

        loc_factor = self.locFactors[self.country]
        if isinstance(loc_factor, dict):
            if self.region in loc_factor:
                return loc_factor[self.region]
            else:
                raise ValueError(
                    f"Region not found: {self.region}. "
                    f"Available regions: {list(loc_factor.keys())}"
                )
        return loc_factor

    def calculate_isbl(self, fc=1.0, print_results=False):
        """
        Calculate Inside Battery Limits (ISBL) cost.

        Sums direct equipment costs and applies the location factor and the
        installed cost multiplier ``fc``.

        Parameters
        ----------
        fc : float, optional
            Installed cost multiplier. Default is 1.0.
        print_results : bool, optional
            Print a per-equipment cost breakdown. Default is False.

        Returns
        -------
        float
            ISBL cost in plant currency.

        Raises
        ------
        ValueError
            If the plant's country or region is not found in ``locFactors``
            and no explicit ``loc_factor`` is set.
        """
        self.isbl = (
            sum(
                equipment.direct_cost
                for equipment in self.equipment_list
            )
            * self._resolve_loc_factor()
            * fc
            * self.exchange_rate
        )

        if print_results:
            # Print the resultS
            print("ISBL cost estimation")
            print("===================================")
            for equipment in self.equipment_list:
                print(
                    f"  - {equipment.name}: "
                    f"{equipment.direct_cost*self.exchange_rate:,.2f} "
                    f"{self.currency}"
                )
            print("===================================")
            print(f"Total ISBL: {self.isbl:,.2f} {self.currency}")
        else:
            return self.isbl

    def calculate_fixed_capital(
        self,
        fc=None,
        additional_capex: bool = False,
        print_results=False,
    ):
        """
        Calculate total fixed capital investment.

        Includes ISBL, OSBL, design & engineering, and contingency. Factors
        can be overridden via ``fixed_capital_factors`` / ``fixed_capital_components``
        set on the plant.

        Parameters
        ----------
        fc : float or None, optional
            Installed cost multiplier. None keeps the plant's configured
            multiplier (1.0 if never set).
        additional_capex : bool, optional
            Include additional CAPEX items in the printed summary. Default is False.
        print_results : bool, optional
            Print a cost breakdown. Default is False.

        Returns
        -------
        float
            Total fixed capital cost in plant currency.

        Raises
        ------
        ValueError
            If ``process_type`` is not one of the supported process types.
        """
        # None means "keep the configured factor", not "reset to 1.0" --
        # a bare call must not clobber a plant configured with fc != 1
        if fc is not None:
            self.fc = fc
        elif self.fc is None:
            self.fc = 1.0
        self.calculate_isbl(self.fc)

        if self.process_type not in self.processTypes:
            raise ValueError(
                f"Unsupported process_type '{self.process_type}'. "
                f"Valid types: {list(self.processTypes)}"
            )

        params = self.processTypes[self.process_type]
        f = {
            "osbl": params["OS"],
            "de": params["DE"],
            "contingency": params["X"],
            **{k: v for k, v in self.fixed_capital_factors.items() if v is not None},
        }
        c = {k: v for k, v in self.fixed_capital_components.items() if v is not None}

        self.osbl = c.get("osbl", f["osbl"] * self.isbl)
        self.dne = c.get("dne", f["de"] * (self.isbl + self.osbl))
        self.contigency = c.get(
            "contingency", f["contingency"] * (self.isbl + self.osbl)
        )
        self.fixed_capital = (
            self.isbl
            + self.osbl
            + self.dne
            + self.contigency
        )

        if print_results:
            items = _additional_capex_items(
                self.additional_capex_cost, self.additional_capex_years
            ) if additional_capex else None
            print("Capital cost estimation")
            print("===================================")
            print(f"ISBL: {self.isbl:,.2f} {self.currency}")
            print(f"OSBL: {self.osbl:,.2f} {self.currency}")
            print(f"Design and engineering: {self.dne:,.2f} {self.currency}")
            print(f"Contingency: {self.contigency:,.2f} {self.currency}")
            if items is not None:
                names, costs, _ = items
                # Named items one by one, unnamed ones as one sum
                for name, cost in (zip(names, costs) if names
                                   else [("Additional CAPEX", costs.sum())]):
                    print(f"{name}: {cost:,.2f} {self.currency}")
            print("===================================")
            total_capex = self.fixed_capital + (
                items[1].sum() if items is not None else 0
            )
            print(
                f"Fixed capital investment: "
                f"{total_capex:,.2f} {self.currency}"
            )
        else:
            return self.fixed_capital

    def calculate_variable_opex(self, print_results=False):
        """
        Calculate annual variable operating costs.

        Iterates over ``variable_opex_inputs`` and computes cost as
        consumption × price × 365 × plant_utilization for each item.

        Parameters
        ----------
        print_results : bool, optional
            Print a per-item cost breakdown. Default is False.

        Returns
        -------
        float
            Total annual variable OPEX in plant currency.
        """
        self.variable_production_costs = 0
        self.variable_opex_breakdown = {}

        for (
            item,
            details,
        ) in self.variable_opex_inputs.items():
            consumption = details.get("consumption", 0)
            price = details.get("price", 0)

            cost = (
                consumption
                * price
                * 365
                * self.plant_utilization
            )
            self.variable_opex_breakdown[item] = cost
            self.variable_production_costs += cost

        if print_results:
            print("Variable production costs estimation")
            print("===================================")
            for (
                item,
                cost,
            ) in self.variable_opex_breakdown.items():
                item_name = item.replace(
                    "_", " "
                ).capitalize()
                print(
                    f"  - {item_name}: {cost:,.2f} {self.currency} per year"
                )
            print("===================================")
            print(
                f"Total Variable OPEX: "
                f"{self.variable_production_costs:,.2f}"
                f" {self.currency} per year"
            )
        else:
            return self.variable_production_costs

    def calculate_revenue(self, print_results=False):
        """
        Calculate annual revenue from plant products.

        Iterates over ``plant_products`` and computes revenue as
        production × price × 365 × plant_utilization for each product.

        Parameters
        ----------
        print_results : bool, optional
            Print a per-product revenue breakdown. Default is False.

        Returns
        -------
        float
            Total annual revenue in plant currency.
        """
        self.revenue = 0
        self.revenue_breakdown = {}

        self.main_product = (
            next(iter(self.plant_products))
            if self.plant_products
            else None
        )

        for product, details in self.plant_products.items():
            production = details.get("production", 0)
            price = details.get("price", 0)

            revenue = (
                production
                * price
                * 365
                * self.plant_utilization
            )
            self.revenue_breakdown[product] = revenue
            self.revenue += revenue

        if print_results:
            print("Revenue estimation")
            print("===================================")
            for (
                product,
                revenue,
            ) in self.revenue_breakdown.items():
                product_name = product.replace(
                    "_", " "
                ).capitalize()
                print(
                    f"  - {product_name}: {revenue:,.2f} "
                    f"{self.currency} per year"
                )
            print("===================================")
            print(
                f"Total Revenue: {self.revenue:,.2f} {self.currency} per year"
            )
        else:
            return self.revenue

    def calculate_operators_per_shift(
        self,
        no_fluid_process=None,
        no_solid_process=None,
    ):
        """
        Estimate the number of operators required per shift.

        Uses the empirical correlation from Turton et al. where it is valid
        (no_solid_process <= 2), and falls back to the rule-based method from
        Towler & Sinnott, *Chemical Engineering Design* (Fig. 8.12) for
        processes with more than 2 solids-handling sections. For batch
        processes (``self.production_type == "batch"``), the chart specifies
        a minimum of 3 operators per shift rather than a formula — this is
        applied as a floor on top of the correlation, not a replacement for
        it.

        Note ``self.production_type`` only affects this staffing estimate.
        It does not make the rest of the package (fixed capital, variable/
        fixed OPEX, cash flow, NPV/IRR, LCOP) batch-aware — those all operate
        on annualized quantities and are indifferent to production mode.
        Batch-specific effects like parallel trains or cycle-time-driven
        equipment sizing are not modeled here and must be reflected by the
        user directly in ``equipment_list``.

        Parameters
        ----------
        no_fluid_process : int or None, optional
            Number of fluid (gas or liquid) / mixed process steps. Auto-counted
            if None.
        no_solid_process : int or None, optional
            Number of solid/mixed process steps. Auto-counted if None.

        Returns
        -------
        float
            Estimated operators per shift.
        """
        if self.operators_per_shift is not None:
            return self.operators_per_shift

        if self.production_type not in ("continuous", "batch"):
            raise ValueError(
                f"Unsupported production_type '{self.production_type}'. "
                "Expected 'continuous' or 'batch'."
            )
        is_batch = self.production_type == "batch"

        # Process steps = equipment of a matching process type, not
        # counting pumps and vessels
        excluded_cats = {"Pumps", "Pressure vessels"}
        if no_fluid_process is None:
            no_fluid_process = sum(
                eq.process_type in {"Fluids", "Mixed"}
                and eq.category not in excluded_cats
                for eq in self.equipment_list
            )
        if no_solid_process is None:
            no_solid_process = sum(
                eq.process_type in {"Solids", "Mixed"}
                and eq.category not in excluded_cats
                for eq in self.equipment_list
            )

        # --- Beyond Turton's validated range: fall back to chart rule
        # "3 shift positions + 1 for every solids-handling section"
        if no_solid_process > 2:
            operators_per_shift = 3.0 + no_solid_process
        else:
            # --- Turton et al. correlation
            operators_per_shift = (
                6.29 + 31.7 * (no_solid_process ** 2) + 0.23 * no_fluid_process
            ) ** 0.5

        # --- Batch processes: minimum of 3, but never lower than the
        # correlation/rule-based estimate above
        if is_batch:
            operators_per_shift = max(3.0, operators_per_shift)

        return operators_per_shift

    def calculate_operators_hired(
        self, no_fluid_process=None, no_solid_process=None
    ):
        """
        Calculate the total number of operators to hire.

        Accounts for the ratio of operating shifts per year to working shifts
        per year. Returns ``operators_hired`` directly if set manually.

        Parameters
        ----------
        no_fluid_process : int or None, optional
            Number of fluid/mixed process steps. Passed to
            ``calculate_operators_per_shift`` if needed.
        no_solid_process : int or None, optional
            Number of solid/mixed process steps. Passed to
            ``calculate_operators_per_shift`` if needed.

        Returns
        -------
        int
            Total operators to hire.
        """
        if self.operators_hired is not None:
            return self.operators_hired

        else:
            operators_per_shifts = (
                self.calculate_operators_per_shift(
                    no_fluid_process, no_solid_process
                )
            )

            operating_shifts_per_year = (
                365 * self.operating_shifts_per_day
            )

            working_shifts_per_year = (
                self.working_weeks_per_year
                * self.working_shifts_per_week
            )

            operators_hired = math.ceil(
                operators_per_shifts
                * operating_shifts_per_year
                / working_shifts_per_year
            )
            return operators_hired

    def calculate_operating_labor(
        self, no_fluid_process=None, no_solid_process=None
    ):
        """
        Calculate total annual operating labor costs.

        Parameters
        ----------
        no_fluid_process : int or None, optional
            Number of fluid/mixed process steps. Auto-counted if None.
        no_solid_process : int or None, optional
            Number of solid/mixed process steps. Auto-counted if None.

        Returns
        -------
        float
            Annual operating labor cost in plant currency.
        """
        operators_hired = self.calculate_operators_hired(
            no_fluid_process, no_solid_process
        )

        working_shifts_per_year = (
            self.working_weeks_per_year
            * self.working_shifts_per_week
        )
        working_hours_per_year = working_shifts_per_year * (
            24 / self.operating_shifts_per_day
        )

        rate = _operator_rate(self.operator_hourly_rate)

        self.operating_labor_costs = (
            operators_hired * working_hours_per_year * rate
        )
        return self.operating_labor_costs

    def calculate_fixed_opex(
        self, fp=None, print_results=False
    ):
        """
        Calculate fixed operating expenses (OPEX).

        Computes supervision, salary overhead, laboratory charges, maintenance,
        taxes & insurance, rent, environmental charges, operating supplies,
        general plant overhead, working capital interest, patents & royalties,
        distribution & selling, and R&D costs. Factors and individual component
        values can be overridden via ``fixed_opex_factors`` and
        ``fixed_opex_components`` set on the plant.

        Parameters
        ----------
        fp : float or None, optional
            Fixed OPEX multiplier applied to the total. None keeps the
            plant's configured multiplier (1.0 if never set).
        print_results : bool, optional
            Print a full fixed OPEX breakdown. Default is False.

        Returns
        -------
        float
            Total annual fixed OPEX in plant currency.
        """
        # None means "keep the configured factor", not "reset to 1.0"
        if fp is not None:
            self.fp = fp
        elif self.fp is None:
            self.fp = 1.0

        self.calculate_fixed_capital(fc=self.fc)
        self.calculate_variable_opex()
        self.calculate_operating_labor()

        _defaults = {
            "supervision": 0.25,
            "direct_salary_overhead": 0.5,
            "laboratory_charges": 0.10,
            "maintenance": 0.05,
            "taxes_insurance": 0.015,
            "rent_of_land": 0.015,
            "environmental_charges": 0.01,
            "operating_supplies": 0.009,
            "general_plant_overhead": 0.65,
            "working_capital": 0.15,
            "working_capital_interest": 0.0,
            "patents_royalties": 0.02,
            "distribution_selling": 0.02,
            "rnd": 0.03,
        }
        f = {
            **_defaults,
            **{k: v for k, v in self.fixed_opex_factors.items() if v is not None},
        }
        c = {k: v for k, v in self.fixed_opex_components.items() if v is not None}

        self.supervision_costs = c.get(
            "supervision_costs",
            f["supervision"] * self.operating_labor_costs,
        )
        self.direct_salary_overhead = c.get(
            "direct_salary_overhead",
            f["direct_salary_overhead"] * (
                self.operating_labor_costs + self.supervision_costs
            ),
        )
        self.laboratory_charges = c.get(
            "laboratory_charges",
            f["laboratory_charges"] * self.operating_labor_costs,
        )
        self.maintenance_costs = c.get(
            "maintenance_costs",
            f["maintenance"] * self.isbl,
        )
        self.taxes_insurance_costs = c.get(
            "taxes_insurance_costs",
            f["taxes_insurance"] * self.isbl,
        )
        self.rent_of_land_costs = c.get(
            "rent_of_land_costs",
            f["rent_of_land"] * (self.isbl + self.osbl),
        )
        self.environmental_charges = c.get(
            "environmental_charges",
            f["environmental_charges"] * (self.isbl + self.osbl),
        )
        self.operating_supplies = c.get(
            "operating_supplies",
            f["operating_supplies"] * self.isbl,
        )
        self.general_plant_overhead = c.get(
            "general_plant_overhead",
            f["general_plant_overhead"] * (
                self.operating_labor_costs
                + self.supervision_costs
                + self.direct_salary_overhead
            ),
        )

        # Only a user-provided working capital is kept as-is; an
        # auto-computed one is recomputed here so it tracks the
        # current fixed_capital (which may have changed, or be a
        # per-sample array in Monte Carlo runs)
        if not getattr(self, "_working_capital_fixed", False):
            self.working_capital = (
                f["working_capital"] * self.fixed_capital
            )
        # Default 0: the cash flow already carries working capital as an
        # investment, and the two have the same present value. A non-zero
        # rate selects the debt-funded convention instead (Towler &
        # Sinnott, 2022, Ch. 8), which drops the draw/release in
        # calculate_cash_flow.
        self.interest_working_capital = c.get(
            "interest_working_capital",
            f["working_capital_interest"] * self.working_capital,
        )

        self.fixed_production_costs = (
            self.operating_labor_costs
            + self.supervision_costs
            + self.direct_salary_overhead
            + self.laboratory_charges
            + self.maintenance_costs
            + self.taxes_insurance_costs
            + self.rent_of_land_costs
            + self.environmental_charges
            + self.operating_supplies
            + self.general_plant_overhead
            + self.interest_working_capital
        )

        cash_cost_markup = (
            f["patents_royalties"]
            + f["distribution_selling"]
            + f["rnd"]
        )
        cash_cost_of_production = (
            self.variable_production_costs
            + self.fixed_production_costs
        ) / (1 - cash_cost_markup)

        self.patents_royalties = c.get(
            "patents_royalties",
            f["patents_royalties"] * cash_cost_of_production,
        )
        self.distribution_selling_costs = c.get(
            "distribution_selling_costs",
            f["distribution_selling"] * cash_cost_of_production,
        )
        self.RnD_costs = c.get(
            "RnD_costs",
            f["rnd"] * cash_cost_of_production,
        )

        self.fixed_production_costs += (
            self.patents_royalties
            + self.distribution_selling_costs
            + self.RnD_costs
        )
        self.fixed_production_costs *= self.fp

        if print_results:
            # Print the results
            print("Fixed production costs estimation")
            print("===================================")
            for _, attr, label in _FIXED_OPEX_ITEMS:
                print(
                    f"{label}: "
                    f"{getattr(self, attr):,.2f} {self.currency} per year"
                )
            print("===================================")
            print(
                f"Fixed OPEX: {self.fixed_production_costs:,.2f} "
                f"{self.currency} per year"
            )

        else:
            return self.fixed_production_costs

    def calculate_cash_flow(
        self, print_results: bool = False
    ):
        """
        Build a year-by-year cash flow table.

        Applies the CAPEX ramp, production ramp, depreciation schedule,
        and tax lag to produce annual capital cost, revenue, cash cost,
        gross profit, depreciation, taxable income, tax paid, and net cash
        flow arrays. Supports vectorised (Monte Carlo) inputs when
        ``project_lifetime``, ``interest_rate``, etc. are arrays.

        Parameters
        ----------
        print_results : bool, optional
            Return a formatted ``pd.DataFrame.style`` for scalar scenarios.
            Default is False.

        Returns
        -------
        pd.DataFrame.style or None
            Styled cash flow table when ``print_results=True`` and inputs are
            scalar; None otherwise (results stored as instance arrays).

        Raises
        ------
        ValueError
            If ``project_lifetime < 3``, any of the ramps is invalid, or no
            plant products are defined.

        Notes
        -----
        By default operating costs follow Towler & Sinnott Table 9.2:
        variable costs scale with the production ramp, while fixed costs
        are charged in full from the first production year onwards and are
        not charged during construction. ``fixed_opex_ramp`` and
        ``variable_opex_ramp`` override either schedule.

        Income tax follows the Towler & Sinnott 1-year lag: tax on year
        ``n``'s taxable income is paid in year ``n + 1``. Because the
        table ends at the project lifetime, the tax on the final
        operating year's profit would be settled one year *after* the
        project ends and is therefore never included -- a deliberate
        simplification of that convention which slightly flatters NPV.
        Extend ``project_lifetime`` by one year if you need the last
        settlement inside the analysis horizon.

        Only the fixed capital is depreciated. Additional CAPEX is charged
        in the capital cost row in its year but never depreciated, so it
        gets no tax deduction: tax paid is slightly overstated and NPV and
        IRR slightly understated whenever additional CAPEX is configured.
        """
        # 0) Upstream calcs (fixed OPEX runs fixed capital and variable
        # OPEX itself)
        self.calculate_fixed_opex(fp=self.fp)
        self.calculate_revenue()

        # --- Normalize shapes ---
        lifetime = np.atleast_1d(
            self.project_lifetime
        ).astype(int)
        if np.any(lifetime < 3):
            raise ValueError(
                "All project_lifetime values must be ≥3."
            )
        n_samples = lifetime.shape[0]
        n_years = np.max(lifetime)

        fixed_capital = np.atleast_1d(
            self.fixed_capital
        ).astype(float)
        fixed_opex = np.atleast_1d(
            self.fixed_production_costs
        ).astype(float)
        var_opex = np.atleast_1d(
            self.variable_production_costs
        ).astype(float)
        interest = np.atleast_1d(self.interest_rate).astype(
            float
        )

        # Broadcast all scalars to same length
        def broadcast(x):
            return np.broadcast_to(x, n_samples)

        fixed_capital, fixed_opex, var_opex, interest = map(
            broadcast,
            (fixed_capital, fixed_opex, var_opex, interest),
        )

        # --- Initialize result arrays ---
        shape = (n_samples, n_years)
        capex = np.zeros(shape)
        additional_capex = np.zeros(shape)
        main_revenue = np.zeros(shape)
        side_revenue = np.zeros(shape)
        revenue = np.zeros(shape)
        cash_cost = np.zeros(shape)
        gross_profit = np.zeros(shape)
        depreciation = np.zeros(shape)
        taxable_income = np.zeros(shape)
        tax_paid = np.zeros(shape)
        cash_flow = np.zeros(shape)
        prod_array = np.zeros(shape)

        # --- Resolve and validate CAPEX ramp ---
        if self.capex_ramp is not None:
            capex_ramp = _as_ramp(self.capex_ramp, "capex_ramp")
            if np.any(capex_ramp < 0):
                raise ValueError(
                    "All values in capex_ramp must be >= 0."
                )
            if not np.isclose(capex_ramp.sum(), 1.0, atol=1e-6):
                raise ValueError(
                    "capex_ramp must sum to 1.0 "
                    f"(got {capex_ramp.sum():.6f})."
                )
            if len(capex_ramp) >= n_years:
                raise ValueError(
                    f"capex_ramp has {len(capex_ramp)} entries but "
                    f"project_lifetime is only {n_years}; at least 1 "
                    "year must remain for production."
                )
        else:
            capex_ramp = np.array([0.3, 0.6, 0.1])

        # --- Resolve and validate production ramp ---
        if self.production_ramp is not None:
            prod_ramp = _as_ramp(self.production_ramp, "production_ramp")
            if np.any(prod_ramp < 0) or np.any(prod_ramp > 1):
                raise ValueError(
                    "All values in production_ramp must be between "
                    "0 and 1."
                )
            if len(prod_ramp) > n_years:
                raise ValueError(
                    f"production_ramp has {len(prod_ramp)} entries "
                    f"but project_lifetime is only {n_years}."
                )
        else:
            prod_ramp = np.array([0, 0, 0.4, 0.8])

        ramp = np.concatenate(
            (prod_ramp, np.ones(max(0, n_years - len(prod_ramp))))
        )[:n_years]

        # --- CAPEX profile + WC draw/release ---
        for yr, frac in enumerate(capex_ramp):
            if yr < n_years:
                capex[:, yr] += fixed_capital * frac
        # Working capital is priced either as this draw/release or as
        # interest in fixed OPEX, never both: same present value.
        # calculate_fixed_opex ran above, so a non-zero charge means the
        # debt-funded convention was chosen and the draw/release is off.
        financed = bool(
            np.any(np.asarray(self.interest_working_capital,
                              dtype=float) != 0.0)
        )
        if not financed:
            wc_year = len(capex_ramp) - 1
            if wc_year < n_years:
                capex[:, wc_year] += self.working_capital
            # Release in each sample's own final year, not the longest
            # sample's (n_years is the max lifetime across samples)
            working_capital = np.broadcast_to(
                np.atleast_1d(self.working_capital).astype(float),
                n_samples,
            )
            capex[np.arange(n_samples), lifetime - 1] -= working_capital

        # --- Add additional CAPEX at specified years ---
        items = _additional_capex_items(
            self.additional_capex_cost, self.additional_capex_years
        )
        if items is not None:
            _, extra_costs, extra_years = items
            for cost, year in zip(extra_costs, extra_years):
                # Ignore invalid years
                if year < 1 or year > n_years:
                    continue

                # Apply only to samples whose lifetime includes this year
                alive_mask = lifetime >= year

                # Arrays are 0-indexed; NumPy will broadcast the scalar cost
                additional_capex[alive_mask, year - 1] += cost
        # Kept apart as well so simple payback time can leave it out
        capex += additional_capex

        # --- Production ramp ---
        if (
            not self.plant_products
            or self.main_product is None
        ):
            raise ValueError(
                "No plant_products defined; "
                "cannot build cash flow / production profile."
            )

        self.daily_prod = self.plant_products[
            self.main_product
        ]["production"]
        nameplate = (
            self.daily_prod * 365.0 * self.plant_utilization
        )

        # --- Revenue & cost arrays ---
        def per_sample(x):
            # scalar or per-sample array -> column broadcasting over years
            return np.asarray(x, dtype=float)[..., None]

        main = self.plant_products[self.main_product]
        prod_array[:] = per_sample(nameplate) * ramp
        if main.get("price") is not None:
            main_revenue[:] = prod_array * per_sample(main["price"])
        side_revenue[:] = sum(
            per_sample(props["production"] * 365.0 * self.plant_utilization)
            * ramp
            * per_sample(props.get("price", 0))
            for name, props in self.plant_products.items()
            if name != self.main_product
        )
        revenue[:] = main_revenue + side_revenue
        # Towler & Sinnott Table 9.2: fixed costs are charged in full from
        # the first production year onwards (never during construction);
        # only variable costs follow the ramp. cumsum latches on at start-up
        # so a later zero-production year (turnaround) still pays fixed OPEX.
        # fixed_opex_ramp / variable_opex_ramp override either schedule.
        def opex_ramp(name, default):
            value = getattr(self, name, None)
            if value is None:
                return default
            r = _as_ramp(value, name)
            if np.any(r < 0):
                raise ValueError(f"All values in {name} must be >= 0.")
            if len(r) > n_years:
                raise ValueError(
                    f"{name} has {len(r)} entries but project_lifetime "
                    f"is only {n_years}."
                )
            return np.concatenate((r, np.ones(n_years - len(r))))

        fixed_ramp = opex_ramp("fixed_opex_ramp", np.cumsum(ramp) > 0)
        var_ramp = opex_ramp("variable_opex_ramp", ramp)
        cash_cost[:] = (
            per_sample(fixed_opex) * fixed_ramp
            + per_sample(var_opex) * var_ramp
        )
        gross_profit[:] = revenue - cash_cost

        # --- Depreciation (each sample has its own config) ---
        dep_cfg = getattr(self, "depreciation", None)
        # Placed in service when the plant first produces (no production
        # at all: n_years, i.e. nothing is depreciated)
        first_prod = int(np.argmax(ramp > 0)) if np.any(ramp > 0) else n_years
        for i in range(n_samples):
            capex_dict = {
                yr: frac * fixed_capital[i]
                for yr, frac in enumerate(capex_ramp)
            }
            depreciation[i, : lifetime[i]] = (
                build_depreciation_array(
                    project_life=lifetime[i],
                    capex_by_year=capex_dict,
                    dep_cfg=dep_cfg,
                    first_production_year=first_prod,
                )
            )

        # --- Tax (with 1-year lag; nothing is paid in year 1) ---
        taxable_income[:] = gross_profit - depreciation
        prev = taxable_income[:, :-1]
        tax_paid[:, 1:] = np.where(
            prev > 0, per_sample(self.tax_rate) * prev, 0
        )

        # --- Zero out years past each sample's own lifetime ---
        # Each sample's table must end at its own lifetime (a scalar run
        # of that lifetime has no rows past it); columns only reach
        # n_years because samples share one array. capex needs no mask:
        # the capex ramp, additional-capex years (alive_mask above), and
        # the working-capital release all land within each lifetime.
        alive = (
            np.arange(n_years)[None, :] < lifetime[:, None]
        )
        for arr in (
            prod_array,
            main_revenue,
            side_revenue,
            revenue,
            cash_cost,
            gross_profit,
            taxable_income,
            tax_paid,
        ):
            arr *= alive
        cash_flow[:] = gross_profit - tax_paid - capex

        # --- Save arrays to instance ---
        self.capital_cost_array = capex
        self.additional_capex_array = additional_capex
        self.side_revenue_array = side_revenue
        self.main_revenue_array = main_revenue
        self.revenue_array = revenue
        self.cash_cost_array = cash_cost
        self.gross_profit_array = gross_profit
        self.depreciation_array = depreciation
        self.taxable_income_array = taxable_income
        self.tax_paid_array = tax_paid
        self.cash_flow = cash_flow
        self.prod_array = prod_array

        # --- Optional: return formatted summary if scalar case ---
        if print_results and n_samples == 1:
            years = np.arange(1, n_years + 1)
            data = {
                "Year": years,
                f"Capital cost [{self.currency}]": capex[0],
                f"Revenue [{self.currency}]": revenue[0],
                f"Cash cost [{self.currency}]": cash_cost[0],
                f"Gross profit [{self.currency}]": gross_profit[0],
                f"Depreciation [{self.currency}]": depreciation[0],
                f"Taxable income [{self.currency}]": taxable_income[0],
                f"Tax paid [{self.currency}]": tax_paid[0],
                f"Cash flow [{self.currency}]": cash_flow[0],
            }
            df = pd.DataFrame(data)
            fmt = {
                c: "{:,.2f}"
                for c in df.columns
                if c not in ["Year"]
            }
            return df.style.format(fmt)

    def calculate_npv(self, print_results: bool = False):
        """
        Calculate Net Present Value (NPV) of the project cash flows.

        Discounts each year's cash flow at ``interest_rate`` and returns the
        cumulative NPV at the end of the project lifetime. Supports vectorised
        inputs for Monte Carlo scenarios.

        Parameters
        ----------
        print_results : bool, optional
            Print a year-by-year present value and cumulative NPV table.
            Default is False.

        Returns
        -------
        float or np.ndarray
            Final NPV (scalar) or array of NPVs across scenarios.

        Raises
        ------
        ValueError
            If ``interest_rate`` is an array whose length does not match the
            number of cash flow scenarios.
        """
        self.calculate_cash_flow()
        npv = self._npv()

        if print_results:
            print(
                f"Year | "
                f"Present Value [{self.currency}] |"
                f" Cumulative NPV [{self.currency}]"
            )
            print("-------------------------------------------")
            for year, pv, cum_npv in zip(
                range(1, self.pv_array.shape[1] + 1),
                self.pv_array[0],
                self.npv_array[0],
            ):
                print(
                    f"{year:4d} | {float(pv):15,.2f} | {float(cum_npv):15,.2f}"
                )

        return npv

    def _npv(self):
        """NPV from the cash flow as last built; callers rebuild it first."""
        # Ensure 2D cash_flow: [n_scenarios, n_years]
        cf = np.asarray(self.cash_flow, dtype=float)
        if cf.ndim == 1:
            cf = cf[None, :]  # [1, n_years]

        n_scenarios, n_years = cf.shape
        years = np.arange(1, n_years + 1, dtype=float)

        # Interest rate: scalar or per-scenario
        r = np.atleast_1d(self.interest_rate).astype(float)
        if r.size == 1:
            # Same rate for all scenarios
            discount_factors = (
                1.0 + r[0]
            ) ** years  # [n_years]
        else:
            if r.size != n_scenarios:
                raise ValueError(
                    "interest_rate must be scalar or have length equal to "
                    "the number of scenarios in cash_flow."
                )
            # Per-scenario rates
            discount_factors = (1.0 + r)[:, None] ** years[
                None, :
            ]  # [n_scenarios, n_years]

        # Broadcast division: cf / discount_factors
        pv_array = cf / discount_factors
        npv_array = np.cumsum(pv_array, axis=-1)

        self.pv_array = (
            pv_array  # shape [n_scenarios, n_years]
        )
        self.npv_array = (
            npv_array  # shape [n_scenarios, n_years]
        )

        final_npv = npv_array[:, -1]

        if final_npv.size == 1:
            self.npv = float(final_npv[0])
            return self.npv

        return final_npv

    def _discounted_totals(self):
        """
        Discounted sums of capital cost, cash cost, side revenue and
        production over the project years, one entry per sample (a single
        entry when inputs are scalar). Year ``t`` (1-based) is discounted
        by ``(1 + interest_rate) ** t``; years past a sample's lifetime
        are zero in the cash-flow arrays, so they add nothing.
        """
        n_years = self.cash_cost_array.shape[1]
        rate = np.atleast_1d(np.asarray(self.interest_rate, dtype=float))
        discount = (1 + rate)[:, None] ** np.arange(1, n_years + 1)
        return tuple(
            np.sum(np.asarray(arr, dtype=float) / discount, axis=1)
            for arr in (self.capital_cost_array, self.cash_cost_array,
                        self.side_revenue_array, self.prod_array)
        )

    def calculate_levelized_cost(self, print_results=False):
        """
        Calculate the levelized cost of production (LCOP).

        Discounts capital costs, operating costs, and production over the
        project lifetime at ``interest_rate``. Side-product revenues are
        subtracted before dividing by discounted production.

        This is a **pre-tax** break-even price: ``tax_rate`` is not used.
        It equals the selling price that sets NPV = 0 only when
        ``tax_rate = 0``; with a non-zero tax rate the true break-even
        price is higher.

        Parameters
        ----------
        print_results : bool, optional
            Print the mean levelized cost. Default is False.

        Returns
        -------
        float or np.ndarray
            Levelized cost per unit of main product (scalar or array).
        """
        self.calculate_cash_flow()
        self._levelized_cost()

        if print_results:
            print(
                f"Levelized cost: {np.mean(self.levelized_cost):,.3f} "
                f"{self.currency}/unit"
            )
        else:
            return self.levelized_cost

    def _levelized_cost(self):
        """LCOP from the cash flow as last built; callers rebuild it
        first."""
        disc_capex, disc_opex, disc_side_rev, disc_prod = (
            self._discounted_totals()
        )
        lcop = np.maximum(
            (disc_capex + disc_opex - disc_side_rev) / disc_prod, 0
        )

        is_array = isinstance(self.project_lifetime, (list, np.ndarray))
        self.levelized_cost = lcop if is_array else lcop[0]
        return self.levelized_cost

    def calculate_simple_payback_time(self, additional_capex: bool = False,
                                      print_results: bool = False):
        """
        Calculate simple payback time.

        Divides total fixed capital (optionally including additional CAPEX) by
        the mean annual cash flow across revenue-generating years. This ignores
        the timing of the cash flows; see ``calculate_payback_time`` for the
        year the cumulative cash flow actually turns positive.

        Parameters
        ----------
        additional_capex : bool, optional
            Include additional CAPEX in the total investment. Default is False.
            Either way the mean annual cash flow leaves additional CAPEX out,
            so it is counted once at most.
        print_results : bool, optional
            Print the simple payback time. Default is False.

        Returns
        -------
        float or np.ndarray
            Simple payback time in years (``nan`` if no revenue-generating
            years exist, or if the mean cash flow is not positive).
        """
        self.calculate_cash_flow()
        self._simple_payback_time(additional_capex)

        if print_results:
            self._print_payback("Simple payback time",
                                self.simple_payback_time)
        else:
            return self.simple_payback_time

    def _simple_payback_time(self, additional_capex=False):
        """Simple payback time from the cash flow as last built; callers
        rebuild it first."""
        # One row per sample (a single row when inputs are scalar)
        revenue = np.atleast_2d(np.asarray(self.revenue_array, dtype=float))
        cash_flow = np.atleast_2d(
            np.asarray(self.cash_flow, dtype=float)
            + self.additional_capex_array
        )
        # Per sample: only what the cash flow actually spent
        extra = (self.additional_capex_array.sum(axis=1)
                 if additional_capex else 0.0)
        total_fixed_capital = np.broadcast_to(
            np.asarray(self.fixed_capital, dtype=float) + extra,
            len(cash_flow),
        )

        pbt = np.full(len(cash_flow), np.nan)
        for i, (cf, rev) in enumerate(zip(cash_flow, revenue)):
            revenue_generating_years = cf[rev > 0]
            if len(revenue_generating_years) == 0:
                continue
            average_annual_cash_flow = np.mean(revenue_generating_years)
            if average_annual_cash_flow > 0:
                pbt[i] = total_fixed_capital[i] / average_annual_cash_flow

        is_array = isinstance(self.project_lifetime, (list, np.ndarray))
        self.simple_payback_time = pbt if is_array else pbt[0]
        return self.simple_payback_time

    def calculate_payback_time(self, print_results: bool = False):
        """
        Calculate payback time as the cumulative cash flow break-even year.

        Walks the undiscounted cumulative cash flow from project start and
        returns the point where it first crosses back above zero after having
        been negative, linearly interpolated between the two surrounding
        years. Additional CAPEX needs no flag here: it is already part of the
        cash flow. See ``calculate_simple_payback_time`` for the ratio of
        fixed capital to mean annual cash flow, which ignores timing.

        Parameters
        ----------
        print_results : bool, optional
            Print the payback time. Default is False.

        Returns
        -------
        float or np.ndarray
            Break-even year on an axis where 0 is project start (``nan`` if
            the project never goes into debt, or never recovers).
        """
        self.calculate_cash_flow()
        self._payback_time()

        if print_results:
            self._print_payback("Payback time", self.payback_time)
        else:
            return self.payback_time

    def _payback_time(self):
        """Payback time from the cash flow as last built; callers rebuild
        it first."""
        cash_flow = np.atleast_2d(np.asarray(self.cash_flow, dtype=float))

        pbt = np.full(len(cash_flow), np.nan)
        for i, cf in enumerate(cash_flow):
            # Year 0 is project start, before any cash has moved
            cumulative = np.concatenate(([0.0], np.cumsum(cf)))
            crossings = np.flatnonzero(
                (cumulative[:-1] < 0) & (cumulative[1:] >= 0)
            )
            if crossings.size == 0:
                continue
            k = int(crossings[0])
            span = cumulative[k + 1] - cumulative[k]
            frac = (-cumulative[k] / span) if span != 0 else 0.0
            pbt[i] = k + frac

        is_array = isinstance(self.project_lifetime, (list, np.ndarray))
        self.payback_time = pbt if is_array else pbt[0]
        return self.payback_time

    @staticmethod
    def _print_payback(label, value):
        """Print a scalar payback figure, or the mean across samples."""
        if np.ndim(value) == 0:
            print(f"{label}: {value:.2f} years")
        else:
            print(f"{label}: mean = {np.nanmean(value):.2f} years")


    def calculate_roi(self, additional_capex: bool = False,
                      print_results: bool = False):
        """
        Calculate Return on Investment (ROI).

        Computes total net profit over the project lifetime as a percentage of
        total investment (fixed capital + working capital, optionally including
        additional CAPEX), annualised by project lifetime.

        Parameters
        ----------
        additional_capex : bool, optional
            Include additional CAPEX in total investment. Default is False.
        print_results : bool, optional
            Print the ROI value. Default is False.

        Returns
        -------
        float or np.ndarray
            ROI as a percentage (scalar or array across scenarios).
        """
        self.calculate_cash_flow()
        self._roi(additional_capex)

        if print_results:
            if np.ndim(self.roi) == 0:
                print(f"Return of investment: {self.roi:.2f}%")
            else:
                print(
                    f"Return of investment: mean = {np.nanmean(self.roi):.2f}%"
                )
        else:
            return self.roi

    def _roi(self, additional_capex=False):
        """ROI from the cash flow as last built; callers rebuild it first."""
        # One row per sample (a single row when inputs are scalar)
        net_profit = np.atleast_2d(
            np.asarray(self.gross_profit_array, dtype=float)
            - np.asarray(self.tax_paid_array, dtype=float)
        )
        # Per sample: only what the cash flow actually spent
        extra = (self.additional_capex_array.sum(axis=1)
                 if additional_capex else 0.0)
        total_investment = (
            np.asarray(self.fixed_capital, dtype=float)
            + extra
            + np.asarray(self.working_capital, dtype=float)
        )
        roi = (
            np.sum(net_profit, axis=1) * 100
            / (np.asarray(self.project_lifetime, dtype=float)
               * total_investment)
        )

        is_array = isinstance(self.project_lifetime, (list, np.ndarray))
        self.roi = roi if is_array else roi[0]
        return self.roi

    def calculate_irr(self, print_results: bool = False):
        """
        Calculate the Internal Rate of Return (IRR).

        Finds the discount rate at which NPV equals zero using Brent's method.
        Returns ``nan`` if no sign change is found (no valid IRR exists).

        Parameters
        ----------
        print_results : bool, optional
            Print the IRR value. Default is False.

        Returns
        -------
        float or np.ndarray
            IRR as a fraction (e.g. 0.15 = 15%), or ``nan`` if undefined.
        """
        self.calculate_cash_flow()
        self._irr()

        if print_results:
            if np.isscalar(self.irr):
                if math.isfinite(self.irr):
                    print(
                        f"Internal Rate of Return: {self.irr * 100:.2f}%"
                    )
                else:
                    print("Internal Rate of Return: undefined")
            else:
                finite_vals = self.irr[np.isfinite(self.irr)]
                if len(finite_vals) > 0:
                    print(
                        f"Internal Rate of Return: mean = "
                        f"{np.mean(finite_vals) * 100:.2f}%"
                    )
                else:
                    print("Internal Rate of Return: undefined")
        else:
            return self.irr

    def _irr(self):
        """IRR from the cash flow as last built; callers rebuild it first."""
        # ponytail: grid scan + bracket + brentq; np.roots(cf[::-1]) like
        #   numpy_financial.irr, ndim==1 branch dead
        cf = np.asarray(self.cash_flow, dtype=float)

        def _irr_from_cash_flow(cf_1d):
            n = cf_1d.size
            if n == 0:
                return float("nan")

            if not (np.any(cf_1d < 0) and np.any(cf_1d > 0)):
                return float("nan")

            years = np.arange(n, dtype=float) + 1

            def npv_at(r: float) -> float:
                if r <= -1.0:
                    return np.inf
                return float(np.sum(cf_1d / (1.0 + r) ** years))

            grid = np.concatenate(
                [
                    np.linspace(-0.95, -0.01, 120, endpoint=True),
                    np.array([0.0]),
                    np.linspace(0.01, 10.0, 240, endpoint=True),
                ]
            )

            npv_vals = np.array([npv_at(r) for r in grid])

            bracket = None
            for i in range(len(grid) - 1):
                a, b = grid[i], grid[i + 1]
                fa, fb = npv_vals[i], npv_vals[i + 1]
                if not np.isfinite(fa) or not np.isfinite(fb):
                    continue
                if fa == 0.0:
                    bracket = (a - 1e-6, a + 1e-6)
                    break
                if np.sign(fa) != np.sign(fb):
                    bracket = (a, b)
                    break

            if bracket is None:
                a = 0.01
                b = 10.0
                fa = npv_at(a)
                fb = npv_at(b)
                while (
                    np.isfinite(fb)
                    and np.sign(fa) == np.sign(fb)
                    and b < 1000.0
                ):
                    b *= 1.5
                    fb = npv_at(b)

                if np.isfinite(fb) and np.sign(fa) != np.sign(fb):
                    bracket = (a, b)

            if bracket is None:
                return float("nan")

            try:
                sol = root_scalar(
                    npv_at,
                    bracket=bracket,
                    method="brentq",
                    xtol=1e-10,
                    rtol=1e-10,
                    maxiter=200,
                )
                return (
                    sol.root
                    if sol.converged and math.isfinite(sol.root)
                    else float("nan")
                )
            except Exception:
                return float("nan")

        if cf.ndim == 1:
            self.irr = _irr_from_cash_flow(cf)
        else:
            irr_vals = np.array(
                [_irr_from_cash_flow(cf_i) for cf_i in cf],
                dtype=float,
            )

            if irr_vals.size == 1:
                self.irr = float(irr_vals[0])
            else:
                self.irr = irr_vals
        return self.irr

    def calculate_all(self, additional_capex=False, print_results=False):
        """
        Run all financial calculations sequentially.

        Calls ``calculate_fixed_capital``, ``calculate_variable_opex``,
        ``calculate_fixed_opex``, ``calculate_revenue``, ``calculate_cash_flow``,
        ``calculate_npv``, ``calculate_levelized_cost``,
        ``calculate_simple_payback_time``, ``calculate_payback_time``,
        ``calculate_roi``, and ``calculate_irr``.

        Parameters
        ----------
        additional_capex : bool, optional
            Pass through to ``calculate_fixed_capital``,
            ``calculate_simple_payback_time`` and ``calculate_roi``.
            Default is False.
        print_results : bool, optional
            Print results from each sub-calculation. Default is False.
        """
        self.calculate_fixed_capital(fc=self.fc,
                                     additional_capex=additional_capex,
                                     print_results=print_results)
        self.calculate_variable_opex(print_results=print_results)
        self.calculate_fixed_opex(fp=self.fp, print_results=print_results)
        self.calculate_revenue(print_results=print_results)
        self.calculate_cash_flow(print_results=print_results)
        self.calculate_npv(print_results=print_results)
        self.calculate_levelized_cost(print_results=print_results)
        self.calculate_simple_payback_time(
            additional_capex=additional_capex,
            print_results=print_results)
        self.calculate_payback_time(print_results=print_results)
        self.calculate_roi(additional_capex=additional_capex,
                           print_results=print_results)
        self.calculate_irr(print_results=print_results)

    def to_dict(self):
        """
        Serialize plant configuration and all computed metrics to a dict.

        Returns
        -------
        dict
            Nested dictionary with sections: ``plant_configuration``,
            ``equipment_summary``, ``capital_costs``, ``variable_opex``,
            ``fixed_opex``, ``revenue``, ``cash_flow``, and ``metrics``.
        """
        def as_list(x):
            return x.tolist() if isinstance(x, np.ndarray) else x

        equipment_items = []
        for eq in self.equipment_list:
            equipment_items.append({
                "name": getattr(eq, "name", None),
                "category": getattr(eq, "category", None),
                "type": getattr(eq, "type", None),
                "num_units": int(getattr(eq, "num_units", 1)),
                "purchased_cost": float(getattr(eq, "purchased_cost", 0.0)),
                "direct_cost": float(getattr(eq, "direct_cost", 0.0)),
            })

        plant_dict = {
            "plant_configuration": {
                "plant_name": self.name,
                "process_type": self.process_type,
                "country": self.country,
                "region": self._used_region(),
                "currency": self.currency,
                "exchange_rate": self.exchange_rate,
                "interest_rate": self.interest_rate,
                "project_lifetime": self.project_lifetime,
                "plant_utilization": self.plant_utilization,
                "tax_rate": self.tax_rate,
                "operator_hourly_rate": deepcopy(self.operator_hourly_rate),
                "operators_per_shift": self.operators_per_shift,
                "operators_hired": self.operators_hired,
                "production_type": self.production_type,
                "working_weeks_per_year": self.working_weeks_per_year,
                "working_shifts_per_week": self.working_shifts_per_week,
                "operating_shifts_per_day": self.operating_shifts_per_day,
                "plant_products": deepcopy(self.plant_products),
                "variable_opex_inputs": deepcopy(self.variable_opex_inputs),
                "working_capital": self.working_capital,
                "additional_capex_cost": deepcopy(
                    as_list(self.additional_capex_cost)
                ),
                "additional_capex_years": deepcopy(
                    as_list(self.additional_capex_years)
                ),
                "fc": self.fc,
                "fp": self.fp,
                "depreciation": deepcopy(self.depreciation),
            },
            "equipment_summary": {
                "count": len(equipment_items),
                "items": equipment_items,
            },
            "capital_costs": {
                "isbl": float(getattr(self, "isbl", 0.0)),
                "osbl": float(getattr(self, "osbl", 0.0)),
                "design_and_engineering": float(getattr(self, "dne", 0.0)),
                "contingency": float(getattr(self, "contigency", 0.0)),
                "fixed_capital": float(getattr(self, "fixed_capital", 0.0)),
                "working_capital": float(getattr(self, "working_capital", 0.0))
                if self.working_capital is not None else None,
                "additional_capex_cost": as_list(self.additional_capex_cost),
                "additional_capex_years": as_list(
                    self.additional_capex_years
                ),
            },
            "variable_opex": {
                "breakdown": deepcopy(
                    getattr(self, "variable_opex_breakdown", {})
                    ),
                "total": float(
                    getattr(self, "variable_production_costs", 0.0)
                    ),
            },
            "fixed_opex": {
                **{
                    key: float(getattr(self, attr, 0.0))
                    for key, attr, _ in _FIXED_OPEX_ITEMS
                },
                "total": float(getattr(self, "fixed_production_costs", 0.0)),
            },
            "revenue": {
                "main_product": getattr(self, "main_product", None),
                "breakdown": deepcopy(getattr(self, "revenue_breakdown", {})),
                "total": float(getattr(self, "revenue", 0.0)),
            },
            "cash_flow": {
                "cash_flow": getattr(self, "cash_flow", None).tolist()
                if hasattr(self, "cash_flow") and self.cash_flow is not None
                else None
            },
            "metrics": {
                "levelized_cost": float(getattr(self, "levelized_cost", 0.0))
                if hasattr(self, "levelized_cost") else None,
                "npv": float(self.calculate_npv())
                if hasattr(self, "cash_flow") else None,
                "roi": float(getattr(self, "roi", 0.0))
                if hasattr(self, "roi") else None,
                "payback_time": float(getattr(self, "payback_time", 0.0))
                if hasattr(self, "payback_time") else None,
                "simple_payback_time":
                float(getattr(self, "simple_payback_time", 0.0))
                if hasattr(self, "simple_payback_time") else None,
                "irr": float(getattr(self, "irr", 0.0))
                if hasattr(self, "irr") else None,
            },
        }

        items = _additional_capex_items(
            self.additional_capex_cost, self.additional_capex_years
        )
        if items is not None and len(items[1]) > 0:
            plant_dict["metrics"]["roi_with_additional_capex"] = float(
                self.calculate_roi(additional_capex=True)
            )
            plant_dict["metrics"][
                "simple_payback_time_with_additional_capex"
            ] = float(
                self.calculate_simple_payback_time(additional_capex=True)
            )

        return plant_dict

    def __str__(self):
        """Pretty string representation of all plant configuration inputs."""

        # Helper for formatting dicts cleanly
        import json

        def fmt(obj):
            if obj is None:
                return "None"
            if isinstance(obj, dict):
                return json.dumps(obj, indent=4)
            return str(obj)

        # Equipment formatting
        if self.equipment_list:
            eq_strings = []
            for i, eq in enumerate(self.equipment_list):
                label = getattr(
                    eq,
                    "name",
                    f"{eq.__class__.__name__}({i})",
                )
                cost = getattr(eq, "direct_cost", "N/A")
                eq_strings.append(
                    f"    - {label}: direct_cost={cost}"
                )
            eq_block = "\n".join(eq_strings)
        else:
            eq_block = "    None"

        # Results sections: only the values already calculated
        def num(v, scale=1.0):
            v = np.asarray(v, dtype=float) * scale
            if v.ndim == 0:
                return f"{float(v):,.3f}"
            return f"mean = {np.nanmean(v):,.3f}"

        cur = self.currency
        sections = [
            ("Estimated CAPEX", [
                (f"ISBL [{cur}]", "isbl", 1.0),
                (f"OSBL [{cur}]", "osbl", 1.0),
                (f"Design & Engineering [{cur}]", "dne", 1.0),
                (f"Contingency [{cur}]", "contigency", 1.0),
                (f"Fixed Capital [{cur}]", "fixed_capital", 1.0),
            ]),
            ("Estimated OPEX", [
                (f"Variable OPEX [{cur}/yr]",
                 "variable_production_costs", 1.0),
                (f"Fixed OPEX [{cur}/yr]", "fixed_production_costs", 1.0),
            ]),
            ("Metrics", [
                (f"Levelized Cost [{cur}/unit]", "levelized_cost", 1.0),
                (f"NPV [{cur}]", "npv", 1.0),
                ("Simple Payback Time [yr]", "simple_payback_time", 1.0),
                ("Payback Time [yr]", "payback_time", 1.0),
                ("ROI [%]", "roi", 1.0),
                ("IRR [%]", "irr", 100.0),
            ]),
        ]
        results_block = ""
        for title, rows in sections:
            lines = [
                f"  {label + ':':<32}{num(getattr(self, attr), scale)}"
                for label, attr, scale in rows
                if getattr(self, attr, None) is not None
            ]
            if lines:
                results_block += f"\n{title}:\n" + "\n".join(lines) + "\n"

        region = self._used_region()
        location = f"{self.country} / {region}" if region else self.country
        return (
            f"Plant Configuration\n"
            f"{'-'*40}\n"
            f"Plant Name:                 {self.name}\n"
            f"Process Type:               {self.process_type}\n"
            f"Country / Region:           {location}\n"
            f"Interest Rate:              {self.interest_rate}\n"
            f"Project Lifetime (years):   {self.project_lifetime}\n"
            f"Plant Utilization:          {self.plant_utilization}\n"
            f"Tax Rate:                   {self.tax_rate}\n"
            f"Working Capital:            {self.working_capital}\n"
            f"Depreciation Settings:      {fmt(self.depreciation)}\n"
            f"\n"
            f"Operator Labor Inputs\n"
            f"  Hourly Rate:              {fmt(self.operator_hourly_rate)}\n"
            f"  Operators per Shift:      {self.operators_per_shift}\n"
            f"  Operators Hired:          {self.operators_hired}\n"
            f"  Working Weeks / Year:     {self.working_weeks_per_year}\n"
            f"  Working Shifts / Week:    {self.working_shifts_per_week}\n"
            f"  Operating Shifts / Day:   {self.operating_shifts_per_day}\n"
            f"\n"
            f"Products\n"
            f"{fmt(self.plant_products)}\n"
            f"\n"
            f"Variable OPEX Inputs:\n{fmt(self.variable_opex_inputs)}\n"
            f"\n"
            f"Additional CAPEX:\n"
            f"  Years:                    {self.additional_capex_years}\n"
            f"  Costs:                    {self.additional_capex_cost}\n"
            f"\n"
            f"Equipment List:\n{eq_block}\n"
            f"\n"
            f"Cost Multipliers:\n"
            f"  fc (installed cost factor): {self.fc}\n"
            f"  fp (fixed OPEX factor):     {self.fp}\n"
            f"{results_block}"
        )


# Depreciation models
# MACRS half-year convention percentage tables (IRS Pub 946).
# https://www.irs.gov/pub/irs-pdf/p946.pdf
# Values are FRACTIONS (not %). Sum to 1.0 within rounding.
_MACRS_HALF_YEAR: Dict[int, List[float]] = {
    3: [0.3333, 0.4445, 0.1481, 0.0741],
    5: [0.2000, 0.3200, 0.1920, 0.1152, 0.1152, 0.0576],
    7: [
        0.1429,
        0.2449,
        0.1749,
        0.1249,
        0.0893,
        0.0892,
        0.0893,
        0.0446,
    ],
    10: [
        0.1000,
        0.1800,
        0.1440,
        0.1152,
        0.0922,
        0.0737,
        0.0655,
        0.0655,
        0.0656,
        0.0328,
    ],
    15: [
        0.0500,
        0.0950,
        0.0855,
        0.0770,
        0.0693,
        0.0623,
        0.0590,
        0.0590,
        0.0591,
        0.0590,
        0.0591,
        0.0590,
        0.0591,
        0.0590,
        0.0591,
        0.0295,
    ],
    20: [
        0.0375,
        0.07219,
        0.06677,
        0.06177,
        0.05713,
        0.05285,
        0.04888,
        0.04522,
        0.04462,
        0.04461,
        0.04462,
        0.04461,
        0.04462,
        0.04461,
        0.04462,
        0.04461,
        0.04462,
        0.04461,
        0.04462,
        0.04461,
        0.02231,
    ],
}


# Depreciation config keys and their defaults (the "depreciation" dict of a
# plant config may override any of them; other keys are ignored)
_DEP_DEFAULTS = {
    # "straight_line", "declining_balance" or "macrs"
    "method": "straight_line",
    # useful life in years (straight_line / declining_balance); None means
    # min(15, project_life - service_start_year)
    "life": None,
    "db_factor": 2.0,  # declining_balance multiplier (2.0 = 200% DDB)
    "salvage_fraction": 0.0,  # of the initial cost (straight_line / DB)
    "macrs_class": 7,  # MACRS property class, a key of _MACRS_HALF_YEAR
    "convention": "half_year",  # MACRS convention (only half_year)
    # year index when the asset enters service; None means the first year
    # with production > 0 (2 when no production ramp is known)
    "service_start_year": None,
}


# Fixed OPEX line items: (to_dict key, Plant attribute, printed label)
_FIXED_OPEX_ITEMS = (
    ("operating_labor", "operating_labor_costs", "Operating labor costs"),
    ("supervision", "supervision_costs", "Supervision costs"),
    ("direct_salary_overhead", "direct_salary_overhead",
     "Direct salary overhead"),
    ("laboratory_charges", "laboratory_charges", "Laboratory charges"),
    ("maintenance", "maintenance_costs", "Maintenance costs"),
    ("taxes_insurance", "taxes_insurance_costs", "Taxes and insurance costs"),
    ("rent_of_land", "rent_of_land_costs", "Rent of land costs"),
    ("environmental_charges", "environmental_charges",
     "Environmental charges"),
    ("operating_supplies", "operating_supplies", "Operating supplies"),
    ("general_plant_overhead", "general_plant_overhead",
     "General plant overhead"),
    ("interest_working_capital", "interest_working_capital",
     "Interest on working capital"),
    ("patents_royalties", "patents_royalties", "Patents and royalties"),
    ("distribution_selling", "distribution_selling_costs",
     "Distribution and selling costs"),
    ("rnd", "RnD_costs", "R&D costs"),
)

# Plain Plant attributes: config key -> (attribute name, __init__ default).
# update_configuration overwrites each one whose key it is given.
_SCALARS = {
    "plant_name": ("name", ""),
    "process_type": ("process_type", None),
    "country": ("country", "United States"),
    "region": ("region", "Gulf Coast"),
    "currency": ("currency", "USD"),
    "exchange_rate": ("exchange_rate", 1.0),
    "working_capital": ("working_capital", None),
    "interest_rate": ("interest_rate", 0.09),
    "project_lifetime": ("project_lifetime", 20),
    "plant_utilization": ("plant_utilization", 1),
    "tax_rate": ("tax_rate", 0),
    "depreciation": ("depreciation", None),
    "operators_per_shift": ("operators_per_shift", None),
    "operators_hired": ("operators_hired", None),
    "production_type": ("production_type", "continuous"),
    "working_weeks_per_year": ("working_weeks_per_year", 49),
    "working_shifts_per_week": ("working_shifts_per_week", 5),
    "operating_shifts_per_day": ("operating_shifts_per_day", 3),
    "additional_capex_years": ("additional_capex_years", None),
    "additional_capex_cost": ("additional_capex_cost", None),
    "fc": ("fc", None),
    "fp": ("fp", None),
    "capex_ramp": ("capex_ramp", None),
    "production_ramp": ("production_ramp", None),
    "fixed_opex_ramp": ("fixed_opex_ramp", None),
    "variable_opex_ramp": ("variable_opex_ramp", None),
    "loc_factor": ("loc_factor", None),
}

_UNCERTAINTY_KEYS = {
    "fixed_capital_factor",
    "fixed_opex_factor",
    "project_lifetime",
    "interest_rate",
    "plant_utilization",
    "tax_rate",
}
# Uncertainty fields that describe an item's own *absolute* value. They stop
# being meaningful once that item becomes a dependent (its value then comes
# from the dependency, and its uncertainty block means additive noise), so a
# config update that introduces a dependency clears any left over from before
# -- see Plant.update_configuration.clear_superseded_uncertainty.
_ABSOLUTE_UNCERTAINTY_KEYS = {
    "dist_id", "loc", "mean", "scale", "std", "shape",
    "min", "max", "minimum", "maximum",
}

_UNCERTAINTY_SUB_KEYS = {"std", "min", "max"} | {
    "dist_id", "loc", "scale", "shape", "minimum", "maximum", "dependency",
    # Scale parameter spelled for a dependent's own additive noise; required
    # in place of "std"/"scale" once "dependency" is set (see
    # analysis._reject_std_scale_for_dependent).
    "noise",
}
# param -> (test for an invalid min/max bound, the rule it breaks)
_BOUND_RULES = {
    "fixed_capital_factor": (lambda v: v <= 0, "must be > 0"),
    "fixed_opex_factor": (lambda v: v <= 0, "must be > 0"),
    "interest_rate": (lambda v: v <= 0, "must be > 0"),
    "project_lifetime": (lambda v: v < 1, "must be ≥ 1"),
    "plant_utilization": (lambda v: not (0 <= v <= 1),
                          "must be between 0 and 1"),
    "tax_rate": (lambda v: not (0 <= v <= 1), "must be between 0 and 1"),
}


def _validate_project_uncertainties(cfg: dict) -> None:
    if not cfg:
        return
    if not isinstance(cfg, dict):
        raise TypeError(
            "'project_uncertainties' must be a dict, "
            f"got {type(cfg).__name__}."
        )
    unknown = set(cfg) - _UNCERTAINTY_KEYS
    if unknown:
        raise ValueError(
            f"Unknown key(s) in 'project_uncertainties': {sorted(unknown)}. "
            f"Valid keys: {sorted(_UNCERTAINTY_KEYS)}."
        )
    for param, sub in cfg.items():
        if not isinstance(sub, dict):
            raise TypeError(
                f"'project_uncertainties['{param}']' must be a dict, "
                f"got {type(sub).__name__}."
            )
        unknown_sub = set(sub) - _UNCERTAINTY_SUB_KEYS
        if unknown_sub:
            raise ValueError(
                f"Unknown key(s) in 'project_uncertainties['{param}']': "
                f"{sorted(unknown_sub)}. "
                f"Valid keys: {sorted(_UNCERTAINTY_SUB_KEYS)}."
            )
        for key, val in sub.items():
            if key == "dependency":
                # A DAG dependency block ({"depends_on": ..., "offset": ...});
                # its shape is validated by analysis._resolve_quantity_dependencies,
                # which has the full plant to resolve references against.
                if not isinstance(val, dict):
                    raise TypeError(
                        f"'project_uncertainties['{param}']['dependency']' "
                        f"must be a dict, got {type(val).__name__}."
                    )
                continue
            if not isinstance(val, (int, float)):
                raise TypeError(
                    f"'project_uncertainties['{param}']['{key}']' must be "
                    f"a number, got {type(val).__name__}."
                )
        if "std" in sub and sub["std"] < 0:
            raise ValueError(
                f"'project_uncertainties['{param}']['std']' must be ≥ 0, "
                f"got {sub['std']}."
            )
        for lo, hi in (("min", "max"), ("minimum", "maximum")):
            if lo in sub and hi in sub and sub[lo] >= sub[hi]:
                raise ValueError(
                    f"'project_uncertainties['{param}']': '{lo}' "
                    f"({sub[lo]}) must be less than '{hi}' ({sub[hi]})."
                )
        # The range checks below assume min/max bound the parameter's own
        # absolute value. For a dependent that value comes from the
        # dependency instead, and min/max bound its additive *noise* around
        # zero -- so they legitimately go negative, and these rules would
        # reject every valid noise band. Skip them for dependents.
        if "dependency" in sub or param not in _BOUND_RULES:
            continue
        is_bad, rule = _BOUND_RULES[param]
        for bound in ("min", "max", "minimum", "maximum"):
            if bound in sub and is_bad(sub[bound]):
                raise ValueError(
                    f"'project_uncertainties['{param}']['{bound}']' "
                    f"{rule}, got {sub[bound]}."
                )


def _own_copy(configuration):
    """
    Deep-copy a configuration so the plant never shares dicts or lists with
    the caller (or another plant built or updated from the same dict).
    Equipment is kept by reference: users edit those objects in place.

    ``operator_hourly_rate`` is stored as a dict, as documented: ``None``
    becomes ``{}`` (the default rate) and a bare number ``r`` becomes
    ``{"rate": r}``, so merging updates into it and sampling its "rate"
    work whichever form was given.
    """
    own = {
        key: value if key == "equipment" else deepcopy(value)
        for key, value in configuration.items()
    }
    if "operator_hourly_rate" in own:
        rate_cfg = own["operator_hourly_rate"]
        if rate_cfg is None:
            own["operator_hourly_rate"] = {}
        elif not isinstance(rate_cfg, dict):
            own["operator_hourly_rate"] = {"rate": rate_cfg}
    return own


def _operator_rate(rate_cfg):
    """
    The operator wage an ``operator_hourly_rate`` setting stands for:
    its "rate", or DEFAULT_OPERATOR_HOURLY_RATE when none is set. Accepts
    the dict form and, for attributes set directly, ``None`` or a number.
    The plant and the sensitivity tools both read the rate through this,
    so they always vary the rate the plant actually uses.
    """
    if isinstance(rate_cfg, dict):
        return rate_cfg.get("rate", DEFAULT_OPERATOR_HOURLY_RATE)
    if rate_cfg is None:
        return DEFAULT_OPERATOR_HOURLY_RATE
    return rate_cfg if isinstance(rate_cfg, np.ndarray) else float(rate_cfg)


def _additional_capex_items(cost, years):
    """
    ``(names, costs, years)`` of the additional CAPEX, or None when unset.
    Accepts named dicts (``{"exploration": 1e6}`` with
    ``{"exploration": 10}``; years may also be a list in the same order)
    or the unnamed matching lists, whose names are None.
    """
    if cost is None or years is None:
        return None
    names = None
    if isinstance(cost, dict):
        names = list(cost)
        if isinstance(years, dict):
            if set(years) != set(names):
                raise ValueError(
                    "additional_capex_years must name the same items as "
                    f"additional_capex_cost (cost: {sorted(names)}, "
                    f"years: {sorted(years)})."
                )
            years = [years[n] for n in names]
        cost = list(cost.values())
    elif isinstance(years, dict):
        raise ValueError(
            "additional_capex_years is a dict but additional_capex_cost is "
            "not; give the costs as {name: cost} too."
        )
    cost = np.atleast_1d(np.asarray(cost, dtype=float))
    years = np.atleast_1d(np.asarray(years)).astype(int)
    if cost.shape[0] != years.shape[0]:
        raise ValueError(
            "The number of additional_capex_years must match the number "
            "of additional_capex_cost entries."
        )
    return names, cost, years


def _as_ramp(value, name):
    """``value`` as a non-empty 1-D float array, else ValueError."""
    try:
        ramp = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a list or array of numbers.")
    if ramp.ndim != 1 or len(ramp) == 0:
        raise ValueError(f"{name} must be a non-empty 1-D list or array.")
    return ramp


def _normalize_dep_config(
    project_life: int, dep_cfg: Optional[dict], first_production_year: int = 2
) -> SimpleNamespace:
    """
    Normalize and validate a depreciation configuration.
    This function builds a namespace of the :data:`_DEP_DEFAULTS` keys from a
    dictionary of configuration parameters, applies sensible defaults, and
    validates
    the configuration based on the depreciation method and project life.
    Args:
        project_life (int): The expected life of the project in years.
            Used to set a sensible default for the depreciation life
            if not specified.
        dep_cfg (Optional[dict]): A dictionary containing depreciation
            configuration parameters. Keys should be :data:`_DEP_DEFAULTS`
            keys; others are ignored. If None, defaults are applied.
        first_production_year (int): Used as service_start_year when the
            configuration does not set one. Default: 2.
    Returns:
        SimpleNamespace: A validated depreciation configuration with every
            :data:`_DEP_DEFAULTS` key set as an attribute.
    Raises:
        ValueError: If the MACRS convention is not "half_year" when
            using the "macrs" depreciation method.
        ValueError: If the specified MACRS class is not supported.
            Only classes defined in _MACRS_HALF_YEAR are accepted.
    Notes:
        - If cfg.life is not specified, it defaults to
            min(15, project_life - service_start_year) -- capped at the
            usable horizon so the default configuration always fully
            depreciates within the project.
        - Only the "half_year" MACRS convention is currently supported.
        - MACRS class validation only occurs when the depreciation
            method is "macrs".
    """
    cfg = SimpleNamespace(**{
        **_DEP_DEFAULTS,
        **{k: v for k, v in (dep_cfg or {}).items() if k in _DEP_DEFAULTS},
    })
    if cfg.service_start_year is None:
        cfg.service_start_year = first_production_year

    # Sensible defaults: cap the default life at the usable horizon
    # (assets enter service at service_start_year) so the out-of-the-box
    # config never strands book value past the end of the project. A
    # user-specified life is taken as-is -- a statutory life longer than
    # the project is legitimate (see build_depreciation_array's warning).
    if cfg.life is None:
        cfg.life = max(
            1, min(15, project_life - cfg.service_start_year)
        )
    if cfg.method == "macrs":
        if cfg.convention != "half_year":
            raise ValueError(
                "Only half_year MACRS convention is supported currently."
            )
        if cfg.macrs_class not in _MACRS_HALF_YEAR:
            raise ValueError(
                f"Unsupported MACRS class {cfg.macrs_class}. "
                f"Choose one of {sorted(_MACRS_HALF_YEAR.keys())}."
            )
    return cfg


def _straight_line_schedule(
    basis: float,
    life: int,
    salvage_frac: float,
    horizon: int,
) -> np.ndarray:
    """
    Calculate a straight-line depreciation schedule over a given horizon.

    This function computes an annual depreciation amount based
    on the asset basis, useful life, and salvage value, then
    creates a schedule array that distributes this depreciation a
    cross the analysis horizon.

    Args:
        basis: The initial cost or basis of the asset.
        life: The useful life of the asset in years.
        salvage_frac: The salvage value as a fraction of the basis (0 to 1).
        horizon: The analysis horizon in years.

    Returns:
        A numpy array of shape (horizon,) containing the annual depreciation
        amounts. The array is zero-filled for years beyond the asset's useful
        life.

    Notes:
        - Depreciation is distributed equally across the asset's useful life.
        - When the full life fits within the horizon, a float-rounding
        correction on the final depreciation year ensures the schedule sums
        exactly to the total depreciable amount. A schedule truncated by the
        horizon keeps only the statutory annual amounts -- the undepreciated
        tail is not written off within the analysis.
    """
    salvage = basis * salvage_frac
    dep_total = basis - salvage
    annual = dep_total / life
    sched = np.zeros(horizon, dtype=float)
    years = min(life, horizon)
    sched[:years] = annual
    # Float-rounding fix only, and only when the full life fits the
    # horizon. A truncated schedule (horizon < life) must NOT be topped
    # up: each year may deduct only the statutory annual amount, so the
    # undepreciated tail is simply not written off within the project
    # (build_depreciation_array warns when that happens).
    if horizon >= life and years > 0:
        diff = dep_total - sched.sum()
        if abs(diff) > 1e-6:
            sched[years - 1] += diff
    return sched


def _declining_balance_schedule(
    basis: float,
    life: int,
    factor: float,
    salvage_frac: float,
    horizon: int,
) -> np.ndarray:
    """
    Calculate a declining balance depreciation schedule with salvage
    value protection.

    This function computes a depreciation schedule using a declining
    balance method that switches to straight-line depreciation
    when beneficial, ensuring the asset depreciates from its basis
    to its salvage value over the specified life.

    Parameters
    ----------
    basis : float
        The initial cost or book value of the asset.
    basis : float
        The initial cost or book value of the asset.
    life : int
        The useful life of the asset in years.
    factor : float
        The declining balance factor
        (typically 1 or 2 for standard or double declining balance).
    salvage_frac : float
        The salvage value as a fraction of the basis
        (e.g., 0.1 for 10% salvage).
    horizon : int
        The time horizon in years for which to generate the schedule.

    Returns
    -------
    np.ndarray
        A 1D array of shape (horizon,) containing the depreciation
        amount for each year. Values are zero for years beyond
        the asset's life.

    Notes
    -----
    - The depreciation method automatically switches between declining balance
        and straight-line when straight-line yields a higher depreciation
        amount.
    - The schedule respects the salvage value, preventing
        depreciation below it.
    - When the full life fits within the horizon, a float-rounding
        correction ensures the total depreciation equals (basis - salvage)
        within numerical precision. A schedule truncated by the horizon is
        not topped up with the un-recovered balance.
    """
    salvage = basis * salvage_frac
    remaining = basis
    sched = np.zeros(horizon, dtype=float)
    for y in range(min(life, horizon)):
        # Candidate DB amount
        db = remaining * (factor / life)
        # Candidate SL amount on remaining (including salvage protection)
        years_left = life - y
        sl_total_left = max(0.0, remaining - salvage)
        sl = (
            sl_total_left / years_left
            if years_left > 0
            else 0.0
        )
        dep = max(
            0.0, min(max(db, sl), remaining - salvage)
        )  # cannot dip below salvage
        sched[y] = dep
        remaining -= dep
    # Float-rounding correction only, and only when the full life fits
    # the horizon -- a truncated schedule must not be topped up with the
    # un-recovered balance (see _straight_line_schedule)
    if horizon >= life:
        diff = (basis - salvage) - sched.sum()
        if abs(diff) > 1e-6:
            last = (
                np.nonzero(sched)[0][-1] if sched.any() else 0
            )
            sched[last] += diff
    return sched


def _macrs_schedule(
    basis: float, macrs_class: int, horizon: int
) -> np.ndarray:
    """
    Generate a MACRS depreciation schedule for an asset.

    This function calculates the annual depreciation amounts using the Modified
    Accelerated Cost Recovery System (MACRS) half-year convention over a
    specified time horizon.

    Args:
        basis (float): The initial cost basis of the asset to be depreciated.
        macrs_class (int): The MACRS asset class that determines the
                        depreciation percentages and recovery period.
        horizon (int): The number of years over which to generate the
                        depreciation schedule.

    Returns:
        np.ndarray: An array of depreciation amounts for each year
                    in the horizon. The sum of all depreciation amounts
                    equals the basis (within floating-point tolerance).

    Notes:
        - If the standard MACRS schedule is shorter than the horizon,
            the schedule is padded with zeros for remaining years.
        - If the standard MACRS schedule is longer than the horizon,
            it is truncated.
        - A rounding adjustment is applied to the final year to ensure
            the total depreciation does not exceed the basis.
    """
    pct = _MACRS_HALF_YEAR[macrs_class]
    sched = np.array(pct, dtype=float) * basis
    if len(sched) < horizon:
        sched = np.pad(sched, (0, horizon - len(sched)))
    else:
        sched = sched[:horizon]
    # Rounding fix to make sure we don't exceed basis:
    if sched.sum() - basis > 1e-6:
        sched[-1] -= sched.sum() - basis
    return sched


def build_depreciation_array(
    project_life: int,
    capex_by_year: Dict[int, float],
    dep_cfg: Optional[dict] = None,
    first_production_year: int = 2,
) -> np.ndarray:
    """
    Build a depreciation schedule array over the project lifecycle.
    Calculates annual depreciation amounts for capital expenditures using the
    specified depreciation method. Supports multiple depreciation methods
    including straight-line,
    declining balance, and MACRS.
    Parameters
    ----------
    project_life : int
        The total duration of the project in years.
    capex_by_year : Dict[int, float]
        Dictionary mapping year to capital expenditure amount for that year.
    dep_cfg : Optional[dict], optional
        Depreciation configuration dictionary containing method, life,
        salvage fraction, and method-specific parameters.
        If None, uses normalized default configuration.
        Default is None.
    first_production_year : int, optional
        Service start year used when dep_cfg does not set
        ``service_start_year``. Default is 2.
    Returns
    -------
    np.ndarray
        1D array of shape (project_life,) containing annual depreciation
        amounts. Values are floats representing depreciation in each year.
    Raises
    ------
    ValueError
        If the depreciation method specified in dep_cfg is not one of the
        supported methods: 'straight_line', 'declining_balance', or 'macrs'.
    Notes
    -----
    - Capital expenditures are placed in service starting at the configured
        service start year.
    - Depreciation schedules respect the project horizon after placement
        in service.
    - Zero amounts and expired horizons are skipped without error.
    """
    cfg = _normalize_dep_config(project_life, dep_cfg, first_production_year)
    dep = np.zeros(project_life, dtype=float)
    expected_total = 0.0
    written_off_total = 0.0

    for capex_year, amount in capex_by_year.items():
        # place-in-service timing
        start = max(cfg.service_start_year, capex_year)
        horizon = max(0, project_life - start)
        if horizon <= 0 or amount == 0:
            continue

        if cfg.method == "straight_line":
            sched = _straight_line_schedule(
                amount,
                cfg.life,
                cfg.salvage_fraction,
                horizon,
            )
        elif cfg.method == "declining_balance":
            sched = _declining_balance_schedule(
                amount,
                cfg.life,
                cfg.db_factor,
                cfg.salvage_fraction,
                horizon,
            )
        elif cfg.method == "macrs":
            sched = _macrs_schedule(
                amount, cfg.macrs_class, horizon
            )
        else:
            raise ValueError(
                f"Unknown depreciation method: {cfg.method}"
            )

        if cfg.method == "macrs":
            expected_total += amount
        else:
            expected_total += amount * (1.0 - cfg.salvage_fraction)
        written_off_total += sched.sum()

        dep[start: start + len(sched)] += sched

    stranded = expected_total - written_off_total
    if stranded > max(1e-6, 1e-9 * expected_total):
        # Message kept free of amounts so the default warnings filter
        # collapses it to a single line across Monte Carlo samples
        warnings.warn(
            "Depreciation life exceeds the usable horizon (project "
            "lifetime minus service start year), so part of the "
            "depreciable basis is not written off within the project. "
            "This is legitimate for a statutory life longer than the "
            "project, but shorten the depreciation life or extend the "
            "project lifetime if a full write-off is intended.",
            UserWarning,
            stacklevel=2,
        )

    return dep
