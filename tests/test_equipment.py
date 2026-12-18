import re

import pandas as pd
import pytest
from openpytea import CompositeEquipment, Equipment, equipment_options
from openpytea.equipment import (_CATEGORY_ALIASES, _RENAMED_KEYS,
                                 _TYPE_ALIASES, CostCorrelationDB,
                                 _current_category, _current_type)

DB = CostCorrelationDB().df


def test_cost_db_does_not_mutate_input_dataframe():
    from openpytea.equipment import COST_DB_DF

    custom = COST_DB_DF.copy()
    custom.columns = [c.upper() for c in custom.columns]
    before = custom.columns.tolist()

    db = CostCorrelationDB(custom)

    assert custom.columns.tolist() == before  # caller's frame untouched
    assert all(c == c.lower() for c in db.df.columns)  # copy normalized


def test_num_units_multiplies_correlation_cost():
    one = Equipment(
        name="Fridge",
        param=180,
        process_type="Fluids",
        category="Utilities",
        type="Packaged mechanical refrigerator",
    )
    three = Equipment(
        name="Fridge",
        param=180,
        process_type="Fluids",
        category="Utilities",
        type="Packaged mechanical refrigerator",
        num_units=3,
    )
    assert one.num_units == 1
    assert three.num_units == 3
    assert three.purchased_cost == pytest.approx(3 * one.purchased_cost)
    assert three.direct_cost == pytest.approx(3 * one.direct_cost)


def test_num_units_does_not_multiply_direct_purchased_cost():
    eq = Equipment(
        name="Pump",
        param=1.0,
        process_type="Fluids",
        category="Pumps",
        purchased_cost=10_000,
        cost_year=2024,
        num_units=3,
    )
    # A direct purchased_cost is the total for all units; num_units is a label
    assert eq.num_units == 3
    assert eq.purchased_cost == pytest.approx(10_000)


def test_auto_parallel_units_unchanged_without_num_units():
    comp = Equipment(
        name="Air Compressor",
        param=50_000,
        process_type="Fluids",
        category="Compressors, fans, & blowers",
        type="Compressor, centrifugal",
    )
    # The database splits the duty into parallel units and the returned
    # cost already covers them; num_units reports that count.
    assert comp.num_units == 2
    half = Equipment(
        name="Air Compressor",
        param=25_000,
        process_type="Fluids",
        category="Compressors, fans, & blowers",
        type="Compressor, centrifugal",
    )
    assert comp.purchased_cost == pytest.approx(2 * half.purchased_cost)


@pytest.mark.parametrize("kwargs, error, match", [
    # fuzzy match on a category
    ({"category": "Reactor"}, KeyError, "Did you mean 'Reactors'"),
    ({"category": "Compressors, fans and blowers"}, KeyError,
     "Did you mean 'Compressors, fans, & blowers'"),
    # types are suggested only from within the given category
    ({"category": "Pumps", "type": "centrifugal pump"}, KeyError,
     "type 'centrifugal pump' for category 'Pumps'. Did you mean 'Centrifugal'"),
    # a partial word matches by substring
    ({"category": "Pumps", "type": "gear"}, KeyError,
     "Did you mean 'External gear'"),
    # nothing close: point to the lookup
    ({"category": "Pumps", "type": "zzz"}, KeyError,
     r"See openpytea.equipment_options\('Pumps'\)"),
    ({"category": "zzz"}, KeyError, r"See openpytea.equipment_options\(\)"),
    ({"category": "Pumps", "type": "Centrifugal", "process_type": "Fluid"},
     ValueError, "process_type 'Fluid'. Did you mean 'Fluids'"),
    ({"category": "Pumps", "type": "Centrifugal", "material": "304 stainless"},
     ValueError, "Did you mean '304 stainless steel'"),
])
def test_unknown_names_suggest_valid_ones(kwargs, error, match):
    kwargs = {"name": "X", "param": 10, "process_type": "Fluids", **kwargs}
    with pytest.raises(error, match=match):
        Equipment(**kwargs)


def test_composite_unknown_names_suggest_valid_ones():
    with pytest.raises(ValueError, match="Did you mean 'Fluids'"):
        CompositeEquipment(name="X", process_type="Fluid", components=[])
    with pytest.raises(ValueError, match="Did you mean 'composite'"):
        CompositeEquipment(name="X", process_type="Fluids",
                           installation="composit", components=[])


def test_equipment_options():
    categories = equipment_options()
    assert "Pumps" in categories and categories == sorted(categories)

    pumps = equipment_options("pumps")  # case-insensitive
    assert "Centrifugal" in pumps["type"].tolist()
    assert {"units", "s_lower", "s_upper", "default material"} <= set(pumps)

    # a listed type and its size range can be used as-is
    row = pumps.iloc[0]
    eq = Equipment(name="P", param=row["s_lower"], process_type="Fluids",
                   category="Pumps", type=row["type"])
    assert eq.purchased_cost > 0

    with pytest.raises(KeyError, match="Did you mean 'Reactors'"):
        equipment_options("Reactor")


def test_literal_hints_match_the_data():
    from typing import get_args
    from openpytea import Category, EquipmentType, Material, ProcessType

    # A failure here means the CSV or a factor table changed: update the
    # Literal in equipment.py to match
    assert set(get_args(ProcessType)) == set(Equipment.process_factors)
    assert set(get_args(Category)) == set(equipment_options())
    types = get_args(EquipmentType)
    assert len(types) == len(set(types))  # each name listed once
    assert set(types) == set(DB["type"].dropna())
    defaults = DB["default material"].dropna().str.strip()
    expected = (set(Equipment.material_factors) | set(defaults)) - {"n.a."}
    assert set(get_args(Material)) == expected


def test_cost_basis_values():
    assert set(DB["cost_basis"]) == {"purchased", "installed", "bare_module"}


def test_material_factor_is_relative_to_the_default_material():
    # A row priced in stainless steel: its own material adds nothing, any
    # other is the ratio of the two materials' factors
    fm = Equipment.material_factors

    def factor(material):
        return Equipment(
            name="X", param=100, process_type="Fluids", category="Reactors",
            cost_func="autoclave_stainless_steel_seider_2013",
            material=material).material_factor

    assert factor(None) == factor("Stainless steel") == 1.0
    assert factor("Monel") == pytest.approx(fm["Monel"] / fm["Stainless steel"])


def test_old_cost_func_key_spelling_still_resolves():
    kw = dict(name="P", param=1000, process_type="Fluids", category="Pumps")
    new = Equipment(cost_func="centrifugal_1-stage_3600_vsc_seider_2013", **kw)
    with pytest.warns(DeprecationWarning, match="renamed"):
        old = Equipment(cost_func="centrifugal_1-stage_3600_VSC_seider_2013", **kw)
    assert old.purchased_cost == new.purchased_cost


def test_old_type_spelling_with_extra_whitespace_still_matches():
    kw = dict(name="T", param=10, process_type="Fluids",
              category="Packings & adsorbents")
    new = Equipment(type="Pall rings, carbon steel, 1 in.", **kw)
    old = Equipment(type="Pall rings, carbon steel, 1 in. ", **kw)
    assert old.purchased_cost == new.purchased_cost


@pytest.mark.parametrize("old, new", _RENAMED_KEYS.items())
def test_renamed_keys_resolve_with_a_warning(old, new):
    row = DB.set_index("key").loc[new]
    param = row["s_lower"] if pd.notna(row["s_lower"]) else 1.0
    kw = dict(name="X", param=float(param), process_type="Fluids",
              category=row["category"])
    with pytest.warns(DeprecationWarning, match=re.escape(new)):
        renamed = Equipment(cost_func=old, **kw)
    assert renamed.purchased_cost == Equipment(cost_func=new, **kw).purchased_cost


@pytest.mark.parametrize("old, new", _CATEGORY_ALIASES.items())
def test_renamed_categories_resolve_with_a_warning(old, new):
    assert new in equipment_options()
    with pytest.warns(FutureWarning, match="renamed"):
        assert _current_category(old) == new
    with pytest.warns(FutureWarning, match="renamed"):
        assert equipment_options(old).equals(equipment_options(new))


@pytest.mark.parametrize("old, new", _TYPE_ALIASES.items())
def test_renamed_types_resolve_with_a_warning(old, new):
    assert new in set(DB["type"])
    with pytest.warns(FutureWarning, match="renamed"):
        assert _current_type(old) == new


# The first CSV row matching a category and type is its default correlation,
# so re-sorting the CSV silently switches these (often to other units)
@pytest.mark.parametrize("category, type, key", [
    ("Boilers, heaters, & furnaces", "Hot water heater",
     "hot_water_heater_turton_2001"),
    ("Boilers, heaters, & furnaces", "Pyrolysis furnace",
     "pyrolysis_furnace_turton_2001"),
    ("Boilers, heaters, & furnaces", "Reformer furnace",
     "reformer_furnace_turton_2001"),
    ("Boilers, heaters, & furnaces", "Steam boiler", "steam_boiler_turton_2001"),
    ("Conveyors", "Belt", "belt_conveyor_turton_2001"),
    ("Conveyors", "Pneumatic", "pneumatic_conveyor_turton_2001"),
    ("Conveyors", "Screw", "screw_conveyor_turton_2001"),
    ("Dryers", "Drum", "drum_dryer_turton_2001"),
    ("Dust collectors", "Electrostatic precipitator",
     "electrostatic_precipitator_turton_2001"),
    ("Evaporators", "Falling film", "falling_film_evaporator_turton_2001"),
    ("Filters", "Plate & frame", "plate_n_frame_filter_towler_2010"),
    ("Heat exchangers", "Plate & frame", "plate_frame_hx_towler_2010"),
    ("Heat exchangers", "Spiral plate", "spiral_plate_hx_turton_2001"),
    ("Heat exchangers", "Spiral tube", "spiral_tube_hx_turton_2001"),
    ("Motors & generators", "Internal combustion engine",
     "internal_combustion_engine_turton_2001"),
    ("Trays", "Bubble-cap", "bubble_cap_tray_towler_2010"),
    ("Trays", "Sieve", "sieve_tray_towler_2010"),
    ("Trays", "Valve", "valve_tray_towler_2010"),
    ("Turbines", "Gas turbine", "gas_turbine_turton_2001"),
])
def test_default_correlation_per_category_type(category, type, key):
    assert CostCorrelationDB().key_for_category_type(category, type) == key
