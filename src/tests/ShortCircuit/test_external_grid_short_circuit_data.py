# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
"""
Network-feeder data of IEC 60909-0:2016 declared in ExternalGrid: defaults, files, copies and results.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

import VeraGridEngine.api as vg
from VeraGridEngine.IO.file_open import FileOpen
from VeraGridEngine.IO.file_save import FileSave
from VeraGridEngine.enumerations import ExternalGridMode, LogSeverity, MethodShortCircuit, PrpCat, ShuntConnectionType

# datum: (unit, value that means "no data", a real value)
NETWORK_DATA: Dict[str, Tuple[str, float, float]] = {
    'Ikq_max': ('kA', 0.0, 38.0),
    'Ikq_min': ('kA', 0.0, 16.5),
    'RX_max': ('', 1e-20, 0.1),
    'RX_min': ('', 1e-20, 0.12),
    'Z0Z1_max': ('', 1e-20, 3.02),
    'Z0Z1_min': ('', 1e-20, 3.35),
    'R0X0_max': ('', 1e-20, 0.15),
    'R0X0_min': ('', 1e-20, 0.2),
    'c_max': ('', 0.0, 1.1),
    'c_min': ('', 0.0, 0.95),
}

# data whose zero is a real value, a pure reactance
REAL_ZEROS: Tuple[str, ...] = ('RX_max', 'RX_min', 'R0X0_max', 'R0X0_min')

FILE_FORMATS: Tuple[str, ...] = ('.veragrid', '.xlsx', '.sqlite')

GRIDS: Path = Path(__file__).parent.parent / 'data' / 'grids'

# kind of external grid: (mode, series and shunt parameters)
KINDS: Dict[str, Tuple[ExternalGridMode, Dict[str, float]]] = {
    'ideal slack': (ExternalGridMode.VD, dict()),
    'slack behind impedance': (ExternalGridMode.VD, dict(r=0.002, x=0.02, b=0.01)),
    'voltage control': (ExternalGridMode.PV, dict()),
    'boundary load': (ExternalGridMode.PQ, dict(r=0.002, x=0.02, g=0.001, b=0.01)),
}


def make_grid(mode: ExternalGridMode = ExternalGridMode.VD, **impedance: float) -> vg.MultiCircuit:
    """
    Two external grids, Q1 and Q2, at the ends of a 110 kV line with a generator and a load.

    :param mode: Mode of Q2; Q1 is a slack behind an impedance
    :param impedance: r, x, g and b of Q2 (p.u.)
    :return: Grid without any of the new data
    """
    grid = vg.MultiCircuit(Sbase=100.0)
    b1 = grid.add_bus(vg.Bus(name='B1', Vnom=110.0, is_slack=True))
    b2 = grid.add_bus(vg.Bus(name='B2', Vnom=110.0))
    b3 = grid.add_bus(vg.Bus(name='B3', Vnom=110.0))
    sequences: Dict[str, float] = dict(r0=0.03, x0=0.3, r2=0.01, x2=0.1)
    grid.add_line(vg.Line(name='L1', bus_from=b1, bus_to=b2, r=0.01, x=0.1, **sequences))
    grid.add_line(vg.Line(name='L2', bus_from=b2, bus_to=b3, r=0.01, x=0.1, **sequences))
    grid.add_generator(b1, vg.Generator(name='G1', P=20.0, Snom=60.0, r1=0.01, x1=0.2, r0=0.01, x0=0.1,
                                        r2=0.01, x2=0.2))
    grid.add_load(b2, vg.Load(name='D1', P=30.0, Q=5.0))
    grid.add_external_grid(b1, vg.ExternalGrid(name='Q1', mode=ExternalGridMode.VD, r=0.001, x=0.01))
    grid.add_external_grid(b3, vg.ExternalGrid(name='Q2', mode=mode, P=3.0, Q=1.0, **impedance))
    return grid


def fill_network_data(grid: vg.MultiCircuit) -> None:
    """Give a real value of every datum to every external grid."""
    for elm in grid.external_grids:
        for name, (_, _, value) in NETWORK_DATA.items():
            setattr(elm, name, value)


def round_trip(grid: vg.MultiCircuit, file_name: Path) -> List[vg.ExternalGrid]:
    """
    Save a grid in the format of the extension and load it, both without errors.

    :param grid: Grid to save
    :param file_name: Name of the file
    :return: External grids of the loaded grid
    """
    logger = FileSave(grid, str(file_name)).save()
    assert not logger.has_errors(), str(logger)
    return load(file_name).external_grids


def load(file_name: Path) -> vg.MultiCircuit:
    """Load a grid without errors."""
    file_open = FileOpen(str(file_name))
    grid = file_open.open()
    assert grid is not None, str(file_open.logger)
    assert [e for e in file_open.logger.entries if e.severity == LogSeverity.Error] == []
    return grid


# ----------------------------------------------------------------------------------------------------------------------
# Declaration
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('name', list(NETWORK_DATA))
def test_declaration_of_each_datum(name: str) -> None:
    """Default, unit, category, constructor argument and coercion of each datum."""
    unit, no_data, value = NETWORK_DATA[name]
    device = vg.ExternalGrid()
    prop = device.registered_properties[name]

    assert getattr(device, name) == no_data
    assert prop.units == unit
    assert prop.tpe is float
    assert prop.category == [PrpCat.SC]
    assert not prop.has_profile()
    assert f'{no_data:g} means no' in prop.definition or f'{no_data:g} or 0 means no' in prop.definition
    # the tables of the documentation are written in markdown
    assert '|' not in prop.definition

    setattr(device, name, str(value))
    assert getattr(device, name) == value

    for bad in (float('nan'), float('inf')):
        with pytest.raises(ValueError):
            setattr(device, name, bad)
    assert getattr(device, name) == value

    built = vg.ExternalGrid(**{name: value})
    for other, (_, other_no_data, _) in NETWORK_DATA.items():
        assert getattr(built, other) == (value if other == name else other_no_data)


def test_no_name_is_declared_twice() -> None:
    """The new names hide none of the parents, not even in a format that ignores the case, such as SQLite."""
    names: List[str] = [prop.name.lower() for prop in vg.ExternalGrid().property_list]
    assert len(names) == len(set(names))


def test_the_data_and_the_equivalent_impedance_are_independent() -> None:
    """The new data do not change r, x, g and b, nor the other way round."""
    device = vg.ExternalGrid(r=0.001, x=0.02, g=0.003, b=0.004)
    for name, (_, no_data, value) in NETWORK_DATA.items():
        assert getattr(device, name) == no_data
        setattr(device, name, value)
    assert (device.r, device.x, device.g, device.b) == (0.001, 0.02, 0.003, 0.004)

    device.r, device.x, device.g, device.b = 0.0, 0.0, 0.0, 0.0
    device.use_kw = True
    for name, (_, _, value) in NETWORK_DATA.items():
        assert getattr(device, name) == value


# ----------------------------------------------------------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('extension', FILE_FORMATS)
def test_round_trip(tmp_path: Path, extension: str) -> None:
    """Given data come back, and "no data" comes back exactly, in one file with both."""
    grid = make_grid()
    given, _ = grid.external_grids
    for name, (_, _, value) in NETWORK_DATA.items():
        setattr(given, name, value)

    given, absent = round_trip(grid, tmp_path / f'given{extension}')

    assert (given.name, absent.name) == ('Q1', 'Q2')
    assert (given.r, given.x) == (0.001, 0.01)
    for name, (_, no_data, value) in NETWORK_DATA.items():
        assert getattr(given, name) == value, name
        assert getattr(absent, name) == no_data, name


@pytest.mark.parametrize('extension', FILE_FORMATS)
def test_round_trip_tells_no_data_from_zero(tmp_path: Path, extension: str) -> None:
    """A pure reactance is still a zero, and giving only the maximum case leaves the minimum without data."""
    grid = make_grid()
    reactance, only_max = grid.external_grids
    for name in REAL_ZEROS:
        setattr(reactance, name, 0.0)
    for name, (_, _, value) in NETWORK_DATA.items():
        if name.endswith('_max'):
            setattr(only_max, name, value)

    reactance, only_max = round_trip(grid, tmp_path / f'zero{extension}')

    for name, (_, no_data, value) in NETWORK_DATA.items():
        assert getattr(reactance, name) == (0.0 if name in REAL_ZEROS else no_data), name
        assert getattr(only_max, name) == (value if name.endswith('_max') else no_data), name


@pytest.mark.parametrize('conn', [ShuntConnectionType.GroundedStar,
                                  ShuntConnectionType.FloatingStar,
                                  ShuntConnectionType.Delta])
def test_conn_alone_says_whether_there_is_a_zero_sequence_path(tmp_path: Path, conn: ShuntConnectionType) -> None:
    """The ratios never change conn, conn never changes the ratios, and both are saved."""
    grid = make_grid()
    given, absent = grid.external_grids
    assert given.conn == ShuntConnectionType.GroundedStar

    given.conn = conn
    absent.conn = conn
    given.Z0Z1_max, given.R0X0_max = 3.02, 0.0
    assert given.conn == conn

    given, absent = round_trip(grid, tmp_path / 'conn.veragrid')

    assert (given.conn, given.Z0Z1_max, given.R0X0_max) == (conn, 3.02, 0.0)
    assert (absent.conn, absent.Z0Z1_max, absent.R0X0_max) == (conn, 1e-20, 1e-20)


def test_file_without_the_data_opens_with_the_defaults(tmp_path: Path) -> None:
    """A file written before the data existed opens without errors and with "no data" everywhere."""
    grid = make_grid()
    fill_network_data(grid)
    round_trip(grid, tmp_path / 'new.veragrid')

    member: str = 'model_data/external_grid.model'
    with zipfile.ZipFile(tmp_path / 'new.veragrid') as f_in, zipfile.ZipFile(tmp_path / 'old.veragrid', 'w') as f_out:
        assert member in f_in.namelist()
        for name in f_in.namelist():
            content: bytes = f_in.read(name)
            if name == member:
                records: List[Dict[str, Any]] = json.loads(content)
                assert len(records) == 2
                for record in records:
                    for datum in NETWORK_DATA:
                        del record[datum]
                content = json.dumps(records).encode()
            else:
                pass
            f_out.writestr(name, content)

    for elm in load(tmp_path / 'old.veragrid').external_grids:
        assert elm.x == (0.01 if elm.name == 'Q1' else 0.0)
        for name, (_, no_data, _) in NETWORK_DATA.items():
            assert getattr(elm, name) == no_data


def test_grid_of_an_older_version_opens_with_the_defaults() -> None:
    """A grid of the repository saved by an older version, with five external grids."""
    loaded = FileOpen(str(GRIDS / 'micro_grid_NL_T1(original).gridcal')).open()

    assert len(loaded.external_grids) == 5
    for elm in loaded.external_grids:
        for name, (_, no_data, _) in NETWORK_DATA.items():
            assert getattr(elm, name) == no_data


# ----------------------------------------------------------------------------------------------------------------------
# Copies
# ----------------------------------------------------------------------------------------------------------------------

def test_copies_keep_the_data_and_are_independent() -> None:
    """A copied external grid, and those of a copied grid, have the same data; changing them leaves the original."""
    grid = make_grid()
    fill_network_data(grid)
    original = grid.external_grids[0]

    for copied in (original.copy(), grid.copy().external_grids[0]):
        assert copied is not original
        for name, (_, no_data, value) in NETWORK_DATA.items():
            assert getattr(copied, name) == value
            setattr(copied, name, no_data)
            assert getattr(original, name) == value


# ----------------------------------------------------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------------------------------------------------

def compute(grid: vg.MultiCircuit) -> Dict[str, np.ndarray]:
    """
    Power flows and a three-phase fault at every bus with every AC short-circuit method.

    :param grid: Grid to calculate
    :return: Results by name
    """
    pf_options = vg.PowerFlowOptions(control_q=False)
    pf = vg.power_flow(grid, pf_options)
    pf3 = vg.power_flow3ph(grid, pf_options)
    assert pf.converged and pf3.converged
    data: Dict[str, np.ndarray] = {'voltage': pf.voltage, 'Sf': pf.Sf, 'voltage_A': pf3.voltage_A}

    for method in (MethodShortCircuit.sequences, MethodShortCircuit.phases, MethodShortCircuit.iec60909):
        grid.short_circuit_event.clear()
        for bus in grid.buses:
            grid.add_short_circuit_event(vg.ShortCircuitEvent(device=bus, name=bus.name, method=method))
        driver = vg.ShortCircuitDriver(grid, vg.ShortCircuitOptions(), pf_options, pf, pf3)
        driver.run()
        for name in ('ICurrent', 'SCpower', 'voltageA', 'voltage1', 'IfA'):
            data[f'{method}.{name}'] = np.array(getattr(driver.results, name))
        data[f'{method}.log'] = np.array([entry.msg for entry in driver.logger.entries])

    return data


@pytest.mark.parametrize('kind', list(KINDS))
def test_the_data_change_no_result(kind: str) -> None:
    """No method of today reads the data: the results with all of them are those without any, bit by bit."""
    mode, impedance = KINDS[kind]
    grid = make_grid(mode=mode, **impedance)
    before = compute(grid)
    assert np.any(before[f'{MethodShortCircuit.sequences}.SCpower'] != 0.0)

    fill_network_data(grid)
    after = compute(grid)

    assert before.keys() == after.keys()
    for name, values in before.items():
        np.testing.assert_array_equal(after[name], values, err_msg=name)
