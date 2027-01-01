# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
"""
Transformer data of IEC 60909-0:2016: the neutral impedance of each side and whether the taps are changed on load, in
transformers of two and three windings. Defaults, files, types and copies.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pytest

import VeraGridEngine.api as vg
from VeraGridEngine.basic_structures import Logger
from VeraGridEngine.Devices.Branches.tap_changer import TapChanger
from VeraGridEngine.Devices.Branches.winding import Winding
from VeraGridEngine.IO.file_open import FileOpen
from VeraGridEngine.IO.file_save import FileSave
from VeraGridEngine.enumerations import (FaultType, LogSeverity, MethodShortCircuit, PhasesShortCircuit, PrpCat,
                                         TapChangerSwitching, TapChangerTypes, WindingType)

# a real value of each neutral datum (Ohm), all different
NEUTRAL_DATA: Dict[str, float] = {'Rn_f': 0.5, 'Xn_f': 22.0, 'Rn_t': 12.5, 'Xn_t': 0.75}

NO_DATA: float = 1e-20

FILE_FORMATS: Tuple[str, ...] = ('.veragrid', '.xlsx', '.sqlite')

# formats in which VeraGrid saves the tap changer of a transformer
CHANGER_FORMATS: Tuple[str, ...] = ('.veragrid',)

GRIDS: Path = Path(__file__).parent.parent / 'data' / 'grids'


def make_grid() -> vg.MultiCircuit:
    """
    A generator at 110 kV feeds T1 (YNd), T2 (YNyn) and the three-winding transformer T3 (YNynd).

    :return: Grid without any of the new data
    """
    grid = vg.MultiCircuit(Sbase=100.0)
    hv = grid.add_bus(vg.Bus(name='HV', Vnom=110.0, is_slack=True))
    lv1 = grid.add_bus(vg.Bus(name='LV1', Vnom=10.0))
    lv2 = grid.add_bus(vg.Bus(name='LV2', Vnom=20.0))
    mv3 = grid.add_bus(vg.Bus(name='MV3', Vnom=33.0))
    lv3 = grid.add_bus(vg.Bus(name='LV3', Vnom=11.0))

    grid.add_generator(hv, vg.Generator(name='G1', P=20.0, Snom=300.0, r1=0.01, x1=0.1, r0=0.01, x0=0.05,
                                        r2=0.01, x2=0.1))

    sequences: Dict[str, float] = dict(r=0.005, x=0.12, r0=0.005, x0=0.1, r2=0.005, x2=0.12)
    grid.add_transformer2w(vg.Transformer2W(name='T1', bus_from=hv, bus_to=lv1, HV=110.0, LV=10.0, nominal_power=100.0,
                                            rate=100.0, conn_f=WindingType.GroundedStar, conn_t=WindingType.Delta,
                                            **sequences))
    grid.add_transformer2w(vg.Transformer2W(name='T2', bus_from=hv, bus_to=lv2, HV=110.0, LV=20.0, nominal_power=60.0,
                                            rate=60.0, tc_total_positions=5, tc_neutral_position=2, tc_dV=0.025,
                                            tc_type=TapChangerTypes.VoltageRegulation, **sequences))

    t3 = vg.Transformer3W(name='T3', bus1=hv, bus2=mv3, bus3=lv3, V1=110.0, V2=33.0, V3=11.0,
                          r12=0.015, x12=0.15, r23=0.022, x23=0.22, r31=0.017, x31=0.17,
                          rate12=100.0, rate23=60.0, rate31=30.0)
    t3.compute_delta_to_star()
    t3.fill_zero_sequence(0.03 + 0.3j, 0.05 + 0.5j, 0.04 + 0.4j)
    t3.winding3.conn_f = WindingType.Delta
    grid.add_transformer3w(t3)
    for winding in grid.windings:
        winding.R2, winding.X2 = winding.R, winding.X

    for bus in (lv1, lv2, mv3, lv3):
        grid.add_load(bus, vg.Load(name=f'D {bus.name}', P=6.0, Q=1.5, P1=2.0, P2=2.0, P3=2.0, Q1=0.5, Q2=0.5, Q3=0.5))

    grid.add_transformer_type(vg.TransformerType(name='TT', hv_nominal_voltage=110.0, lv_nominal_voltage=10.0,
                                                 nominal_power=100.0, short_circuit_voltage=12.0))
    return grid


def get_branches(grid: vg.MultiCircuit) -> List[vg.Transformer2W]:
    """Transformers of two windings and windings of those of three."""
    return list(grid.transformers2w) + list(grid.windings)


def fill_data(grid: vg.MultiCircuit) -> None:
    """Give a real value of every datum to every transformer, winding and type, different in each branch."""
    for k, elm in enumerate(get_branches(grid)):
        for name, value in NEUTRAL_DATA.items():
            setattr(elm, name, value + k)
        elm.tap_changer.switching = (TapChangerSwitching.OnLoad, TapChangerSwitching.OffLoad)[k % 2]
    grid.transformer_types[0].tc_switching = TapChangerSwitching.OnLoad


def get_data(grid: vg.MultiCircuit) -> List[Tuple[object, ...]]:
    """Every new datum of every transformer, winding and type, in order."""
    data: List[Tuple[object, ...]] = [(elm.name, elm.Rn_f, elm.Xn_f, elm.Rn_t, elm.Xn_t, elm.tap_changer.switching)
                                      for elm in get_branches(grid)]
    return data + [(tpe.name, tpe.tc_switching) for tpe in grid.transformer_types]


def save(grid: vg.MultiCircuit, file_name: Path) -> None:
    """Save a grid in the format of the extension."""
    logger = FileSave(grid, str(file_name)).save()
    assert not logger.has_errors(), str(logger)


def load(file_name: Path) -> Tuple[vg.MultiCircuit, Logger]:
    """
    Load a grid, without errors in the log.

    :param file_name: Name of the file
    :return: Grid, log
    """
    file_open = FileOpen(str(file_name))
    grid = file_open.open()
    assert grid is not None, str(file_open.logger)
    assert [e.msg for e in file_open.logger.entries if e.severity == LogSeverity.Error] == []
    return grid, file_open.logger


def edit_records(source: Path, target: Path, edit: Callable[[str, Dict[str, Any]], None]) -> None:
    """
    Copy a VeraGrid file changing the records of its transformers, windings and types.

    :param source: File to read
    :param target: File to write
    :param edit: Function that changes one record, given the kind of device and the record
    """
    edited: List[str] = list()
    with zipfile.ZipFile(source) as f_in, zipfile.ZipFile(target, 'w') as f_out:
        for name in f_in.namelist():
            content: bytes = f_in.read(name)
            kind: str = Path(name).stem
            if name.startswith('model_data/') and kind in ('transformer2w', 'windings', 'transformer_types'):
                records: List[Dict[str, Any]] = json.loads(content)
                for record in records:
                    edit(kind, record)
                    edited.append(kind)
                content = json.dumps(records).encode()
            else:
                pass
            f_out.writestr(name, content)
    assert sorted(edited) == ['transformer2w'] * 2 + ['transformer_types'] + ['windings'] * 3


# ----------------------------------------------------------------------------------------------------------------------
# Declaration
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('device_class', [vg.Transformer2W, Winding])
@pytest.mark.parametrize('name', list(NEUTRAL_DATA))
def test_declaration_of_each_neutral_datum(device_class: type, name: str) -> None:
    """Default, unit, category and coercion of each datum."""
    device = device_class()
    prop = device.registered_properties[name]

    assert getattr(device, name) == NO_DATA
    assert prop.units == 'Ohm'
    assert prop.tpe is float
    assert prop.category == [PrpCat.SC]
    assert not prop.has_profile()
    assert prop.definition != ''

    setattr(device, name, '12.5')
    assert getattr(device, name) == 12.5
    for wrong in (float('nan'), float('inf')):
        with pytest.raises(ValueError):
            setattr(device, name, wrong)
    assert getattr(device, name) == 12.5
    assert [getattr(device, other) for other in NEUTRAL_DATA if other != name] == [NO_DATA] * 3


def test_declaration_of_the_switching() -> None:
    """Unknown by default, in the changer, the transformer and the type, and only a member of the enumeration."""
    assert TapChanger().switching == TapChangerSwitching.Unknown
    assert vg.Transformer2W().tap_changer.switching == TapChangerSwitching.Unknown
    assert Winding().tap_changer.switching == TapChangerSwitching.Unknown

    tpe = vg.TransformerType()
    assert tpe.tc_switching == TapChangerSwitching.Unknown
    assert tpe.registered_properties['tc_switching'].tpe is TapChangerSwitching
    assert tpe.registered_properties['tc_switching'].category == [PrpCat.SC]

    changer = TapChanger(switching=TapChangerSwitching.OffLoad)
    for wrong in (True, False, None, 'OnLoad'):
        with pytest.raises(TypeError):
            changer.switching = wrong
    assert changer.switching == TapChangerSwitching.OffLoad


def test_constructors_take_each_datum() -> None:
    """The data are constructor arguments."""
    transformer = vg.Transformer2W(tc_switching=TapChangerSwitching.OnLoad, **NEUTRAL_DATA)
    assert {name: getattr(transformer, name) for name in NEUTRAL_DATA} == NEUTRAL_DATA
    assert transformer.tap_changer.switching == TapChangerSwitching.OnLoad
    assert vg.TransformerType(tc_switching=TapChangerSwitching.OffLoad).tc_switching == TapChangerSwitching.OffLoad


@pytest.mark.parametrize('device_class', [vg.Transformer2W, Winding, vg.TransformerType])
def test_no_name_is_declared_twice(device_class: type) -> None:
    """A property declared by a parent and by the device would hide one of them."""
    names = [prop.name for cls in device_class.__mro__ for prop in cls.__dict__.get('LOCAL_PROPERTY_DECLARATIONS', ())]
    assert len(names) == len(set(names))


def test_defaults_of_today_are_kept() -> None:
    """The data of the zero sequence and of the taps keep their defaults."""
    transformer = vg.Transformer2W()
    assert (transformer.R0, transformer.X0, transformer.G0, transformer.B0) == (1e-20, 1e-20, 1e-20, 1e-20)
    assert (transformer.conn_f, transformer.conn_t) == (WindingType.GroundedStar, WindingType.GroundedStar)
    changer = transformer.tap_changer
    assert (changer.total_positions, changer.neutral_position, changer.dV) == (5, 2, 0.01)
    assert changer.tc_type == TapChangerTypes.NoRegulation


# ----------------------------------------------------------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('extension', FILE_FORMATS)
def test_round_trip(tmp_path: Path, extension: str) -> None:
    """
    Every datum comes back in transformers, windings and types, except the switching in the table formats: VeraGrid
    does not save the tap changer in them, so it comes back whole as a default one, with its switching unknown.
    """
    grid = make_grid()
    fill_data(grid)
    save(grid, tmp_path / f'grid{extension}')
    loaded, _ = load(tmp_path / f'grid{extension}')

    if extension not in CHANGER_FORMATS:
        for elm in get_branches(grid):
            elm.tap_changer = TapChanger()
    else:
        pass
    assert len(get_data(loaded)) == 6
    assert get_data(loaded) == get_data(grid)
    for before, after in zip(get_branches(grid), get_branches(loaded)):
        assert (after.conn_f, after.conn_t) == (before.conn_f, before.conn_t)
        assert (after.R0, after.X0) == pytest.approx((before.R0, before.X0), rel=1e-12)  # .xlsx rounds the last digit
        assert after.tap_changer == before.tap_changer


@pytest.mark.parametrize('extension', FILE_FORMATS)
def test_round_trip_tells_no_data_from_zero(tmp_path: Path, extension: str) -> None:
    """A solid earth and no data are different in each side, as are off-load and unknown where the changer is saved."""
    grid = make_grid()
    t1, t2 = grid.transformers2w
    t1.Rn_f, t1.Xn_f = 0.0, 0.0
    t1.tap_changer.switching = TapChangerSwitching.OffLoad
    save(grid, tmp_path / f'grid{extension}')
    loaded, _ = load(tmp_path / f'grid{extension}')

    t1, t2 = loaded.transformers2w
    assert (t1.Rn_f, t1.Xn_f, t1.Rn_t, t1.Xn_t) == (0.0, 0.0, NO_DATA, NO_DATA)
    assert (t2.Rn_f, t2.Xn_f, t2.Rn_t, t2.Xn_t) == (NO_DATA,) * 4
    assert t1.tap_changer.switching == (TapChangerSwitching.OffLoad if extension in CHANGER_FORMATS
                                        else TapChangerSwitching.Unknown)
    assert t2.tap_changer.switching == TapChangerSwitching.Unknown


def test_file_without_the_data_opens_with_the_defaults(tmp_path: Path) -> None:
    """A file written before the data existed opens without errors and with "no data" everywhere."""
    grid = make_grid()
    defaults = get_data(grid)
    fill_data(grid)
    save(grid, tmp_path / 'new.veragrid')

    def remove_new_keys(kind: str, record: Dict[str, Any]) -> None:
        if kind == 'transformer_types':
            del record['tc_switching']
        else:
            del record['tap_changer']['switching']
            for name in NEUTRAL_DATA:
                del record[name]

    edit_records(tmp_path / 'new.veragrid', tmp_path / 'old.veragrid', remove_new_keys)
    loaded, _ = load(tmp_path / 'old.veragrid')

    assert get_data(loaded) == defaults
    assert [elm.X0 for elm in get_branches(loaded)] == [elm.X0 for elm in get_branches(grid)]


def test_grid_of_an_older_version_opens_with_the_defaults() -> None:
    """A grid of the repository with both kinds of transformer, saved before the data existed."""
    file_open = FileOpen(str(GRIDS / 'state-estimation' / 'test_state_estimation_pandapower.veragrid'))
    loaded = file_open.open()

    # the log of this grid has errors about its dynamic models, none about these data
    logged = {str(e.device_property) for e in file_open.logger.entries}
    assert logged.isdisjoint({*NEUTRAL_DATA, 'tap_changer', 'switching'})
    assert len(loaded.transformers2w) > 0 and len(loaded.windings) > 0
    for elm in get_branches(loaded):
        assert [getattr(elm, name) for name in NEUTRAL_DATA] == [NO_DATA] * 4
        assert elm.tap_changer.switching == TapChangerSwitching.Unknown


@pytest.mark.parametrize('value', ['Sometimes', None, 1, ['OnLoad']])
def test_unreadable_switching_is_logged_and_left_unknown(tmp_path: Path, value: object) -> None:
    """A value this version does not know does not stop the file from opening, nor touches the rest of the changer."""
    grid = make_grid()
    fill_data(grid)
    save(grid, tmp_path / 'good.veragrid')

    def spoil(kind: str, record: Dict[str, Any]) -> None:
        if kind != 'transformer_types' and record['name'] == 'T2':
            record['tap_changer']['switching'] = value
        else:
            pass

    edit_records(tmp_path / 'good.veragrid', tmp_path / 'bad.veragrid', spoil)
    loaded, logger = load(tmp_path / 'bad.veragrid')

    t1, t2 = loaded.transformers2w
    assert t2.tap_changer.switching == TapChangerSwitching.Unknown
    assert (t2.tap_changer.total_positions, t2.tap_changer.dV) == (5, 0.025)
    assert t1.tap_changer.switching == TapChangerSwitching.OnLoad
    assert [e.value for e in logger.entries if e.device_property == 'switching'] == [str(value)]


# ----------------------------------------------------------------------------------------------------------------------
# Meaning of the data
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('conn', list(WindingType))
@pytest.mark.parametrize('impedance', [(NO_DATA, NO_DATA), (0.0, 0.0), (12.5, 0.75)])
def test_conn_alone_says_whether_a_neutral_is_earthed(conn: WindingType, impedance: Tuple[float, float]) -> None:
    """Neither the impedance changes the connection or the zero sequence, nor the connection the impedance."""
    transformer = vg.Transformer2W(r0=0.01, x0=0.1)
    transformer.conn_f = conn
    transformer.Rn_f, transformer.Xn_f = impedance
    assert (transformer.conn_f, transformer.conn_t) == (conn, WindingType.GroundedStar)
    assert (transformer.R0, transformer.X0) == (0.01, 0.1)

    transformer.conn_f = WindingType.Delta
    assert (transformer.Rn_f, transformer.Xn_f) == impedance


@pytest.mark.parametrize('dV, total, neutral', [(0.025, 5, 2), (0.0125, 17, 8), (0.015, 10, 3), (0.05, 3, 0)])
def test_the_regulation_range_is_in_the_tap_table(dV: float, total: int, neutral: int) -> None:
    """1 ± pT of 6.7.2 is the inverse of the module of each tap, so pT needs no datum of its own."""
    changer = TapChanger(total_positions=total, neutral_position=neutral, dV=dV,
                         tc_type=TapChangerTypes.VoltageRegulation, switching=TapChangerSwitching.OffLoad)
    expected = 1.0 - (np.arange(total) - neutral) * dV
    np.testing.assert_allclose(1.0 / changer.tap_modules_array, expected, rtol=1e-12)


def test_a_changer_without_regulation_gives_no_range() -> None:
    """With NoRegulation, a default changer and one with real taps have the same table: pT is not known."""
    real = TapChanger(total_positions=5, neutral_position=2, dV=0.025)
    np.testing.assert_array_equal(real.tap_modules_array, np.ones(5))
    np.testing.assert_array_equal(real.tap_modules_array, TapChanger().tap_modules_array)


@pytest.mark.parametrize('hv_at_from', [True, False])
@pytest.mark.parametrize('switching', list(TapChangerSwitching))
def test_applying_a_type(hv_at_from: bool, switching: TapChangerSwitching) -> None:
    """A type brings its tap changer, switching included, and leaves the neutrals, which are of the installation."""
    hv, lv = vg.Bus(name='HV', Vnom=110.0), vg.Bus(name='LV', Vnom=10.0)
    transformer = vg.Transformer2W(bus_from=hv if hv_at_from else lv, bus_to=lv if hv_at_from else hv,
                                   HV=110.0, LV=10.0, tc_switching=TapChangerSwitching.OnLoad, **NEUTRAL_DATA)
    tpe = vg.TransformerType(hv_nominal_voltage=110.0, lv_nominal_voltage=10.0, nominal_power=40.0,
                             short_circuit_voltage=10.0, tc_switching=switching)

    transformer.apply_template(obj=tpe, Sbase=100.0)

    assert transformer.tap_changer.switching == switching
    assert {name: getattr(transformer, name) for name in NEUTRAL_DATA} == NEUTRAL_DATA

    # the changer is of the transformer, not of the type
    transformer.tap_changer.switching = TapChangerSwitching.OffLoad
    assert tpe.tc_switching == switching


# ----------------------------------------------------------------------------------------------------------------------
# Copies and comparison
# ----------------------------------------------------------------------------------------------------------------------

def test_copies_keep_the_data_and_are_independent() -> None:
    """Copies of a transformer, a winding, a type and a grid."""
    grid = make_grid()
    fill_data(grid)
    expected = get_data(grid)

    copied_grid = grid.copy()
    assert get_data(copied_grid) == expected

    for elm in get_branches(grid):
        copied = elm.copy()
        assert [getattr(copied, name) for name in NEUTRAL_DATA] == [getattr(elm, name) for name in NEUTRAL_DATA]
        assert copied.tap_changer.switching == elm.tap_changer.switching
        copied.Rn_f = 99.0
        copied.tap_changer.switching = TapChangerSwitching.Unknown
    copied_type = grid.transformer_types[0].copy()
    assert copied_type.tc_switching == TapChangerSwitching.OnLoad
    copied_type.tc_switching = TapChangerSwitching.Unknown

    for elm in get_branches(copied_grid):
        elm.Xn_f = 99.0
        elm.tap_changer.switching = TapChangerSwitching.Unknown
    assert get_data(grid) == expected


def test_comparisons_see_the_data() -> None:
    """The comparison of changers and of grids finds a changed datum."""
    assert TapChanger() == TapChanger()
    assert TapChanger(switching=TapChangerSwitching.OffLoad) != TapChanger()

    grid = make_grid()
    assert grid.compare_circuits(grid.copy())[0]

    other = grid.copy()
    other.transformers2w[0].Rn_t = 1.0
    assert not grid.compare_circuits(other)[0]

    other = grid.copy()
    other.windings[1].tap_changer.switching = TapChangerSwitching.OnLoad
    assert not grid.compare_circuits(other)[0]


# ----------------------------------------------------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------------------------------------------------

def compute(grid: vg.MultiCircuit) -> Dict[str, np.ndarray]:
    """
    Power flows, and a three-phase and an earth fault at every bus, with every AC short-circuit method that has them.

    :param grid: Grid to calculate
    :return: Results by name
    """
    pf_options = vg.PowerFlowOptions(control_q=False)
    pf = vg.power_flow(grid, pf_options)
    pf3 = vg.power_flow3ph(grid, pf_options)
    assert pf.converged and pf3.converged
    data: Dict[str, np.ndarray] = {'voltage': pf.voltage, 'Sf': pf.Sf, 'voltage_A': pf3.voltage_A}

    for method, fault in ((MethodShortCircuit.sequences, FaultType.LLL),
                          (MethodShortCircuit.sequences, FaultType.LG),
                          (MethodShortCircuit.phases, FaultType.LLL),
                          (MethodShortCircuit.phases, FaultType.LG),
                          (MethodShortCircuit.iec60909, FaultType.LLL)):
        grid.short_circuit_event.clear()
        for bus in grid.buses:
            phases = PhasesShortCircuit.a if fault == FaultType.LG else PhasesShortCircuit.abc
            grid.add_short_circuit_event(vg.ShortCircuitEvent(device=bus, name=bus.name, method=method,
                                                              fault_type=fault, phases=phases))
        driver = vg.ShortCircuitDriver(grid, vg.ShortCircuitOptions(), pf_options, pf, pf3)
        driver.run()
        key: str = f'{method}.{fault}'
        for name in ('ICurrent', 'SCpower', 'voltageA', 'voltage0', 'voltage1', 'IfA'):
            data[f'{key}.{name}'] = np.array(getattr(driver.results, name))
        assert np.any(data[f'{key}.SCpower'] != 0.0) or np.any(data[f'{key}.IfA'] != 0.0), key

    return data


def test_the_data_change_no_result() -> None:
    """No method of today reads the data: the results with all of them are those without any, bit by bit."""
    grid = make_grid()
    before = compute(grid)

    fill_data(grid)
    after = compute(grid)

    assert before.keys() == after.keys()
    for name, values in before.items():
        np.testing.assert_array_equal(after[name], values, err_msg=name)
