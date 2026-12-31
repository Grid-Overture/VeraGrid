# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
"""
Short-circuit data of a generator converted into a battery.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Set, Tuple

import numpy as np
import pandas as pd
import pytest

import VeraGridEngine.api as vg
from VeraGridEngine.Devices.Parents.editable_device import GCProp
from VeraGridEngine.Devices.Profiles import ProfileFloat
from VeraGridEngine.Devices.multi_circuit import SHORT_CIRCUIT_DATA_NOT_CARRIED, copy_short_circuit_data
from VeraGridEngine.IO.file_open import FileOpen
from VeraGridEngine.IO.file_save import FileSave
from VeraGridEngine.enumerations import GeneratorControlMode, LogSeverity, PrpCat, ShuntConnectionType

# datum of IEC 60909: (value that means "no data", a real value)
MACHINE_DATA: Dict[str, Tuple[float, float]] = {
    'Vnom': (0.0, 10.5),
    'Pfnom': (0.0, 0.85),
    'Xdpp': (1e-20, 0.17),
    'Rg': (1e-20, 0.0025),
    'Vreg_range': (0.0, 5.0),
    'Rn': (1e-20, 12.5),
    'Xn': (1e-20, 0.75),
}

# sequence impedances, which the conversion passes to the constructor of the battery
SEQUENCE_DATA: Dict[str, float] = {'R1': 0.01, 'X1': 0.2, 'R0': 0.02, 'X0': 0.1, 'R2': 0.03, 'X2': 0.25}

# value, other than the default, of each short-circuit property that the conversion does not carry
NOT_CARRIED: Dict[str, Any] = {
    'phA': False,
    'phB': False,
    'phC': False,
    'Xs': 0.1,
    'Xm': 3.0,
    'Rr': 0.02,
    'Xr': 0.15,
    'is_static_generator': True,
}


def make_grid() -> vg.MultiCircuit:
    """
    Two generators, G1 and G2, on the low-voltage bus of the transformer T1.

    :return: Grid without any datum of IEC 60909
    """
    grid = vg.MultiCircuit(Sbase=100.0)
    lv = grid.add_bus(vg.Bus(name='LV', Vnom=10.0, is_slack=True))
    hv = grid.add_bus(vg.Bus(name='HV', Vnom=110.0))
    impedances: Dict[str, float] = {name.lower(): value for name, value in SEQUENCE_DATA.items()}
    grid.add_generator(lv, vg.Generator(name='G1', P=20.0, Snom=60.0, **impedances))
    grid.add_generator(lv, vg.Generator(name='G2', P=10.0, Snom=40.0, **impedances))
    grid.add_transformer2w(vg.Transformer2W(name='T1', bus_from=hv, bus_to=lv, HV=110.0, LV=10.0,
                                            nominal_power=100.0, rate=100.0, r=0.005, x=0.12))
    return grid


def check_data(battery: vg.Battery, given: Dict[str, float]) -> None:
    """
    Compare the numeric data of a battery one by one.

    :param battery: Battery to check
    :param given: Data expected with a value; the others have to be at "no data"
    """
    for name, (no_data, _) in MACHINE_DATA.items():
        assert getattr(battery, name) == given.get(name, no_data), name
    for name, value in SEQUENCE_DATA.items():
        assert getattr(battery, name) == value, name


# ----------------------------------------------------------------------------------------------------------------------
# Data of IEC 60909
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('name', list(MACHINE_DATA))
def test_each_datum_is_kept(name: str) -> None:
    """One datum given alone reaches the battery, and the others stay at "no data"."""
    grid = make_grid()
    generator = grid.generators[0]
    value: float = MACHINE_DATA[name][1]
    setattr(generator, name, value)

    battery = grid.convert_generator_to_battery(generator)

    check_data(battery, {name: value})
    assert battery.unit_transformer is None


def test_all_the_data_are_kept_together() -> None:
    """Every datum and the link given at once, and the battery takes the place of the generator."""
    grid = make_grid()
    generator, other = grid.generators
    given: Dict[str, float] = {name: value for name, (_, value) in MACHINE_DATA.items()}
    for name, value in given.items():
        setattr(generator, name, value)
    generator.unit_transformer = grid.transformers2w[0]

    battery = grid.convert_generator_to_battery(generator)

    check_data(battery, given)
    assert battery.unit_transformer is grid.transformers2w[0]
    assert grid.generators == [other]
    assert grid.batteries == [battery]
    assert battery.idtag == generator.idtag
    assert battery.bus is generator.bus


def test_no_data_is_kept_as_no_data() -> None:
    """A generator without the data gives a battery without them, with the exact values that mean it."""
    grid = make_grid()

    battery = grid.convert_generator_to_battery(grid.generators[0])

    check_data(battery, {})
    assert battery.unit_transformer is None


def test_solid_earth_is_not_no_data() -> None:
    """A zero that is a real value, of the neutral or of the machine resistance, is still a zero."""
    grid = make_grid()
    generator = grid.generators[0]
    given: Dict[str, float] = {'Rn': 0.0, 'Xn': 0.0, 'Rg': 0.0}
    for name, value in given.items():
        setattr(generator, name, value)

    battery = grid.convert_generator_to_battery(generator)

    check_data(battery, given)


# ----------------------------------------------------------------------------------------------------------------------
# Connection of the neutral
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('impedance', [(1e-20, 1e-20), (0.0, 0.0), (12.5, 0.75)])
@pytest.mark.parametrize('conn', list(ShuntConnectionType))
def test_connection_is_kept(conn: ShuntConnectionType, impedance: Tuple[float, float]) -> None:
    """The battery is connected as the generator was, so its neutral impedance keeps its meaning."""
    grid = make_grid()
    generator = grid.generators[0]
    generator.conn = conn
    generator.Rn, generator.Xn = impedance

    battery = grid.convert_generator_to_battery(generator)

    assert battery.conn == conn
    assert battery.phN == (conn == ShuntConnectionType.NeutralStar)
    assert (battery.Rn, battery.Xn) == impedance


@pytest.mark.parametrize('conn', list(ShuntConnectionType))
@pytest.mark.parametrize('neutral', [True, False])
def test_neutral_given_apart_from_the_connection_is_kept(conn: ShuntConnectionType, neutral: bool) -> None:
    """Assigning conn also sets phN, but the battery keeps the phN of the generator."""
    grid = make_grid()
    generator = grid.generators[0]
    generator.conn = conn
    generator.phN = neutral

    battery = grid.convert_generator_to_battery(generator)

    assert battery.conn == conn
    assert battery.phN == neutral


# ----------------------------------------------------------------------------------------------------------------------
# Link to the unit transformer
# ----------------------------------------------------------------------------------------------------------------------

def test_shared_transformer_stays_shared_and_its_deletion_empties_both_links() -> None:
    """A battery and a generator can share the transformer, and both links follow its deletion."""
    grid = make_grid()
    transformer = grid.transformers2w[0]
    for generator in grid.generators:
        generator.unit_transformer = transformer

    battery = grid.convert_generator_to_battery(grid.generators[0])

    assert battery.unit_transformer is transformer
    assert grid.generators[0].unit_transformer is transformer

    grid.delete_transformer2w(transformer)

    assert battery.unit_transformer is None
    assert grid.generators[0].unit_transformer is None


def test_converted_grid_is_saved_and_loaded(tmp_path: Path) -> None:
    """The data and the link of the converted battery come back from a file."""
    grid = make_grid()
    generator = grid.generators[0]
    given: Dict[str, float] = {name: value for name, (_, value) in MACHINE_DATA.items()}
    for name, value in given.items():
        setattr(generator, name, value)
    generator.unit_transformer = grid.transformers2w[0]
    grid.convert_generator_to_battery(generator)

    file_name: str = str(tmp_path / 'converted.veragrid')
    logger = FileSave(grid, file_name).save()
    assert not logger.has_errors(), str(logger)
    file_open = FileOpen(file_name)
    loaded = file_open.open()

    assert [e for e in file_open.logger.entries if e.severity == LogSeverity.Error] == []
    assert [g.name for g in loaded.generators] == ['G2']
    assert [b.name for b in loaded.batteries] == ['G1']
    check_data(loaded.batteries[0], given)
    assert loaded.batteries[0].unit_transformer is loaded.transformers2w[0]


# ----------------------------------------------------------------------------------------------------------------------
# Data declared later
# ----------------------------------------------------------------------------------------------------------------------

class FutureGenerator(vg.Generator):
    """
    Generator with properties that do not exist today.
    """

    LOCAL_PROPERTY_DECLARATIONS: Tuple[GCProp, ...] = (
        GCProp(prop_name='future_sc', tpe=float, cat=[PrpCat.SC]),
        GCProp(prop_name='future_mixed', tpe=float, cat=[PrpCat.PF3, PrpCat.SC]),
        GCProp(prop_name='future_profiled', tpe=float, cat=[PrpCat.SC], profile_name='future_profiled_prof'),
        GCProp(prop_name='future_other', tpe=float, cat=[PrpCat.OPF]),
    )

    def __init__(self) -> None:
        """
        Every new property at 0
        """
        vg.Generator.__init__(self)
        self.future_sc: float = 0.0
        self.future_mixed: float = 0.0
        self.future_profiled: float = 0.0
        self.future_profiled_prof = ProfileFloat(default_value=0.0)
        self.future_other: float = 0.0


def test_data_declared_later_are_kept() -> None:
    """A new short-circuit property is carried by its declaration alone, whatever its other categories."""
    source = FutureGenerator()
    target = FutureGenerator()
    source.future_sc = 1.0
    source.future_mixed = 2.0
    source.future_profiled = 3.0
    source.future_profiled_prof.set(np.array([4.0, 5.0]))
    source.future_other = 6.0

    copy_short_circuit_data(source=source, target=target)

    assert (target.future_sc, target.future_mixed, target.future_profiled) == (1.0, 2.0, 3.0)
    assert target.future_profiled_prof.toarray().tolist() == [4.0, 5.0]
    assert target.future_other == 0.0


def test_every_short_circuit_property_is_accounted_for() -> None:
    """Every short-circuit property of a generator is one of those tested here, carried or not."""
    declared: Set[str] = {name for name, prop in vg.Generator().registered_properties.items()
                          if PrpCat.SC in prop.category}
    carried: Set[str] = set(MACHINE_DATA) | set(SEQUENCE_DATA) | {'unit_transformer', 'conn', 'phN'}

    assert set(SHORT_CIRCUIT_DATA_NOT_CARRIED) == set(NOT_CARRIED)
    assert declared - set(NOT_CARRIED) == carried
    assert set(NOT_CARRIED) <= declared


# ----------------------------------------------------------------------------------------------------------------------
# The rest of the conversion
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('name', list(NOT_CARRIED))
def test_what_is_not_carried_keeps_the_default_of_the_battery(name: str) -> None:
    """The short-circuit properties that the conversion did not carry are still not carried."""
    grid = make_grid()
    generator = grid.generators[0]
    default: Any = getattr(vg.Battery(), name)
    setattr(generator, name, NOT_CARRIED[name])
    assert getattr(generator, name) != default

    battery = grid.convert_generator_to_battery(generator)

    assert getattr(battery, name) == default


def test_other_data_and_profiles_are_converted_as_before() -> None:
    """The scalar values and the profiles that the conversion already carried, on a grid with time."""
    grid = make_grid()
    generator = grid.generators[0]
    values: Dict[str, Any] = {
        'P': 21.0, 'Q': 4.0, 'Pf': 0.9, 'Vset': 1.02, 'control_mode': GeneratorControlMode.Q,
        'Qmin': -15.0, 'Qmax': 16.0, 'Snom': 61.0, 'active': False, 'Pmin': 1.0, 'Pmax': 50.0,
        'Cost': 2.5, 'Sbase': 90.0, 'enabled_dispatch': False, 'mttf': 3.0, 'mttr': 4.0, 'capex': 5.0, 'opex': 6.0,
    }
    for name, value in values.items():
        setattr(generator, name, value)
    grid.format_profiles(pd.date_range('2026-01-01', periods=3, freq='h'))
    generator.P_prof = np.array([1.0, 2.0, 3.0])
    generator.Q_prof = np.array([0.1, 0.2, 0.3])
    generator.Vset_prof = np.array([1.0, 1.01, 1.02])
    generator.active_prof = np.array([True, False, True])
    generator.enabled_dispatch_prof = np.array([False, True, True])
    generator.must_run_prof = np.array([True, True, False])

    battery = grid.convert_generator_to_battery(generator)

    for name in values:
        assert getattr(battery, name) == getattr(generator, name), name
    for name in ('P_prof', 'Q_prof', 'Vset_prof', 'active_prof', 'enabled_dispatch_prof', 'must_run_prof'):
        profile = getattr(battery, name).toarray()
        assert profile.shape == (3,), name
        assert np.array_equal(profile, getattr(generator, name).toarray()), name
