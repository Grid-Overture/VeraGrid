# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
"""
Synchronous-machine data of IEC 60909-0:2016 in SynchronousCompensator, shared with Generator: defaults, files, links
and copies.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pytest

import VeraGridEngine.api as vg
from VeraGridEngine.Devices.Parents.synchronous_machine_parent import SynchronousMachineParent
from VeraGridEngine.IO.file_open import FileOpen
from VeraGridEngine.IO.file_save import FileSave
from VeraGridEngine.enumerations import (DeviceType, FaultType, LogSeverity, MethodShortCircuit, PhasesShortCircuit,
                                         PrpCat, ShuntConnectionType)

# datum: (unit, value that means "no data", a real value); the 0 of Pfnom is the rated value of a compensator
MACHINE_DATA: Dict[str, Tuple[str, float, float]] = {
    'Vnom': ('kV', 0.0, 10.5),
    'Pfnom': ('', 0.0, 0.05),
    'Xdpp': ('p.u.', 1e-20, 0.2),
    'Rg': ('Ohm', 1e-20, 0.0025),
    'Vreg_range': ('%', 0.0, 5.0),
    'Rn': ('Ohm', 1e-20, 12.5),
    'Xn': ('Ohm', 1e-20, 0.75),
}

NEW_PROPERTIES: Tuple[str, ...] = tuple(MACHINE_DATA) + ('unit_transformer',)

FILE_FORMATS: Tuple[str, ...] = ('.veragrid', '.xlsx', '.sqlite')

GRIDS: Path = Path(__file__).parent.parent / 'data' / 'grids'


def make_grid() -> vg.MultiCircuit:
    """
    Compensators C1 and C2 behind T1, which the generator G1 and the battery B1 may share, and C3 behind T2.

    :return: Grid without any of the new data
    """
    grid = vg.MultiCircuit(Sbase=100.0)
    lv1 = grid.add_bus(vg.Bus(name='LV1', Vnom=10.0, is_slack=True))
    lv2 = grid.add_bus(vg.Bus(name='LV2', Vnom=10.0))
    hv = grid.add_bus(vg.Bus(name='HV', Vnom=110.0))
    far = grid.add_bus(vg.Bus(name='FAR', Vnom=110.0))

    impedances: Dict[str, float] = dict(r1=0.01, x1=0.2, r0=0.01, x0=0.1, r2=0.01, x2=0.2)
    grid.add_generator(lv1, vg.Generator(name='G1', P=20.0, Snom=60.0, **impedances))
    grid.add_battery(far, vg.Battery(name='B1', P=1.0, Snom=5.0, **impedances))
    for name, bus in (('C1', lv1), ('C2', lv1), ('C3', lv2)):
        grid.add_synchronous_compensator(bus, vg.SynchronousCompensator(name=name, Snom=40.0, R1=0.01, X1=0.2,
                                                                        R0=0.01, X0=0.1, R2=0.01, X2=0.2))

    grid.add_transformer2w(vg.Transformer2W(name='T1', bus_from=hv, bus_to=lv1, HV=110.0, LV=10.0,
                                            nominal_power=100.0, rate=100.0, r=0.005, x=0.12))
    grid.add_transformer2w(vg.Transformer2W(name='T2', bus_from=hv, bus_to=lv2, HV=110.0, LV=10.0,
                                            nominal_power=60.0, rate=60.0, r=0.005, x=0.2))
    grid.add_line(vg.Line(name='L1', bus_from=hv, bus_to=far, r=0.01, x=0.1, r0=0.03, x0=0.3, r2=0.01, x2=0.1))
    grid.add_load(far, vg.Load(name='D1', P=20.0, Q=5.0))
    return grid


def link_units(grid: vg.MultiCircuit) -> None:
    """Declare T1 as the unit transformer of C1 and C2, and T2 as the one of C3."""
    t1, t2 = grid.transformers2w
    for compensator, transformer in zip(grid.synchronous_compensators, (t1, t1, t2)):
        compensator.unit_transformer = transformer


def fill_machine_data(grid: vg.MultiCircuit) -> None:
    """Give a real value of every datum to every compensator."""
    for elm in grid.synchronous_compensators:
        for name, (_, _, value) in MACHINE_DATA.items():
            setattr(elm, name, value)


def save(grid: vg.MultiCircuit, file_name: Path) -> None:
    """Save a grid in the format of the extension."""
    logger = FileSave(grid, str(file_name)).save()
    assert not logger.has_errors(), str(logger)


def load(file_name: Path) -> Tuple[vg.MultiCircuit, List[str]]:
    """
    Load a grid.

    :param file_name: Name of the file
    :return: Grid, properties named by the errors of the log
    """
    file_open = FileOpen(str(file_name))
    grid = file_open.open()
    assert grid is not None, str(file_open.logger)
    return grid, [str(e.device_property) for e in file_open.logger.entries if e.severity == LogSeverity.Error]


def edit_compensators(source: Path, target: Path, edit: Callable[[List[Dict[str, Any]]], None]) -> None:
    """
    Copy a VeraGrid file changing the records of its compensators.

    :param source: File to read
    :param target: File to write
    :param edit: Function that changes the list of records
    """
    member: str = 'model_data/synchronous_compensator.model'
    with zipfile.ZipFile(source) as f_in, zipfile.ZipFile(target, 'w') as f_out:
        assert member in f_in.namelist()
        for name in f_in.namelist():
            content: bytes = f_in.read(name)
            if name == member:
                records: List[Dict[str, Any]] = json.loads(content)
                edit(records)
                content = json.dumps(records).encode()
            else:
                pass
            f_out.writestr(name, content)


def get_machine_types() -> List[DeviceType]:
    """
    Device types that declare a unit transformer.

    :return: List of DeviceType
    """
    return [elm.device_type for elms in vg.MultiCircuit().template_objects_dict.values() for elm in elms
            if 'unit_transformer' in elm.registered_properties]


# ----------------------------------------------------------------------------------------------------------------------
# Declaration
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('name', list(MACHINE_DATA))
def test_declaration_of_each_datum(name: str) -> None:
    """Default, unit, category and coercion of each datum."""
    unit, no_data, value = MACHINE_DATA[name]
    device = vg.SynchronousCompensator()
    prop = device.registered_properties[name]

    assert getattr(device, name) == no_data
    assert prop.units == unit
    assert prop.tpe is float
    assert prop.category == [PrpCat.SC]
    assert not prop.has_profile()
    assert prop.definition != ''

    setattr(device, name, str(value))
    assert getattr(device, name) == value

    for wrong in (float('nan'), float('inf')):
        with pytest.raises(ValueError):
            setattr(device, name, wrong)
    assert getattr(device, name) == value


def test_constructor_takes_each_datum() -> None:
    """The constructor takes the numeric data by name."""
    compensator = vg.SynchronousCompensator(**{name: value for name, (_, _, value) in MACHINE_DATA.items()})
    for name, (_, _, value) in MACHINE_DATA.items():
        assert getattr(compensator, name) == value


@pytest.mark.parametrize('name', NEW_PROPERTIES)
def test_the_declaration_is_the_one_of_the_generator(name: str) -> None:
    """The three machines hold the same declaration, not copies of it."""
    declared = SynchronousMachineParent.CLASS_REGISTERED_PROPERTIES[name]
    for device in (vg.Generator(), vg.Battery(), vg.SynchronousCompensator()):
        assert isinstance(device, SynchronousMachineParent)
        assert device.registered_properties[name] is declared


def test_no_name_is_declared_twice() -> None:
    """The new names hide none of the compensator or its parents."""
    names: List[str] = [prop.name for prop in vg.SynchronousCompensator().property_list]
    assert len(names) == len(set(names))


def test_zero_is_the_rated_power_factor_of_a_compensator(tmp_path: Path) -> None:
    """A new compensator has a rated power factor of 0, its definition says so, and giving it is the same."""
    grid = make_grid()
    given, default, _ = grid.synchronous_compensators
    given.Pfnom = 0.0
    assert given.Pfnom == default.Pfnom == 0.0
    assert 'in a synchronous compensator it is the rated value' in given.registered_properties['Pfnom'].definition

    save(grid, tmp_path / 'pf.veragrid')
    loaded, errors = load(tmp_path / 'pf.veragrid')
    assert errors == []
    assert [c.Pfnom for c in loaded.synchronous_compensators] == [0.0, 0.0, 0.0]


def test_defaults_of_today_are_kept() -> None:
    """The sequence impedances, the rating and the connection of a new compensator do not change."""
    compensator = vg.SynchronousCompensator()
    assert [getattr(compensator, name) for name in ('R1', 'X1', 'R0', 'X0', 'R2', 'X2', 'Snom', 'H')] \
        == [0.0, 0.2, 0.0, 0.1, 0.0, 0.2, 100.0, 1.5]
    assert compensator.conn == ShuntConnectionType.GroundedStar


def test_declaration_of_the_link() -> None:
    """The unit transformer is empty by default, and the user can choose it among those of the grid."""
    grid = make_grid()
    device = vg.SynchronousCompensator()

    assert device.unit_transformer is None
    assert device.registered_properties['unit_transformer'].editable

    _, lists = grid.get_dictionary_of_lists(DeviceType.SynchronousCompensatorDevice)
    assert lists[DeviceType.Transformer2WDevice] == grid.transformers2w


# ----------------------------------------------------------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('extension', FILE_FORMATS)
def test_round_trip_of_given_data(tmp_path: Path, extension: str) -> None:
    """Every datum and every link come back, and a shared transformer is one object of the loaded grid."""
    grid = make_grid()
    fill_machine_data(grid)
    link_units(grid)
    save(grid, tmp_path / f'given{extension}')

    loaded, errors = load(tmp_path / f'given{extension}')

    assert errors == []
    assert len(loaded.synchronous_compensators) == 3
    for elm in loaded.synchronous_compensators:
        for name, (_, _, value) in MACHINE_DATA.items():
            assert getattr(elm, name) == value, f'{elm.name}.{name}'

    t1, t2 = loaded.transformers2w
    assert [t.name for t in (t1, t2)] == ['T1', 'T2']
    assert [c.unit_transformer for c in loaded.synchronous_compensators] == [t1, t1, t2]


@pytest.mark.parametrize('extension', FILE_FORMATS)
def test_round_trip_tells_no_data_from_zero(tmp_path: Path, extension: str) -> None:
    """The "no data" values come back exactly, and a zero resistance or a solid earth is still a zero."""
    grid = make_grid()
    solid = grid.synchronous_compensators[1]
    solid.Rg = 0.0
    solid.Rn = 0.0
    solid.Xn = 0.0
    save(grid, tmp_path / f'zero{extension}')

    loaded, errors = load(tmp_path / f'zero{extension}')

    assert errors == []
    absent, solid, _ = loaded.synchronous_compensators
    for name, (_, no_data, _) in MACHINE_DATA.items():
        assert getattr(absent, name) == no_data, name
    assert absent.unit_transformer is None
    assert (solid.Rg, solid.Rn, solid.Xn) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize('conn', [ShuntConnectionType.GroundedStar,
                                  ShuntConnectionType.FloatingStar,
                                  ShuntConnectionType.Delta])
@pytest.mark.parametrize('impedance', [(1e-20, 1e-20), (0.0, 0.0), (12.5, 0.75)])
def test_conn_alone_says_whether_the_neutral_is_earthed(tmp_path: Path,
                                                        conn: ShuntConnectionType,
                                                        impedance: Tuple[float, float]) -> None:
    """The neutral impedance never changes conn, conn never changes the impedance, and both are saved."""
    grid = make_grid()
    compensator = grid.synchronous_compensators[0]

    compensator.conn = conn
    compensator.Rn, compensator.Xn = impedance
    assert compensator.conn == conn
    compensator.conn = conn
    assert (compensator.Rn, compensator.Xn) == impedance

    save(grid, tmp_path / 'conn.veragrid')
    loaded, errors = load(tmp_path / 'conn.veragrid')
    assert errors == []
    assert loaded.synchronous_compensators[0].conn == conn
    assert (loaded.synchronous_compensators[0].Rn, loaded.synchronous_compensators[0].Xn) == impedance


def test_file_without_the_data_opens_with_the_defaults(tmp_path: Path) -> None:
    """A file written before the data existed opens without errors and with "no data" everywhere."""
    grid = make_grid()
    fill_machine_data(grid)
    link_units(grid)
    save(grid, tmp_path / 'new.veragrid')

    def remove_new_properties(records: List[Dict[str, Any]]) -> None:
        assert len(records) == 3
        for record in records:
            for name in NEW_PROPERTIES:
                del record[name]

    edit_compensators(tmp_path / 'new.veragrid', tmp_path / 'old.veragrid', remove_new_properties)
    loaded, errors = load(tmp_path / 'old.veragrid')

    assert errors == []
    for elm in loaded.synchronous_compensators:
        assert (elm.R1, elm.X1, elm.Snom) == (0.01, 0.2, 40.0)
        assert elm.unit_transformer is None
        for name, (_, no_data, _) in MACHINE_DATA.items():
            assert getattr(elm, name) == no_data


@pytest.mark.parametrize('file_name', ['facts_synchronous_compensator.veragrid', 'facts_all_devices.veragrid'])
def test_grids_of_older_versions_open_with_the_defaults(file_name: str) -> None:
    """Grids of the repository saved before the data existed."""
    loaded, errors = load(GRIDS / 'FACTS' / file_name)

    assert errors == []
    assert len(loaded.synchronous_compensators) > 0
    for elm in loaded.synchronous_compensators:
        assert elm.unit_transformer is None
        for name, (_, no_data, _) in MACHINE_DATA.items():
            assert getattr(elm, name) == no_data


def test_link_to_a_missing_transformer_is_logged_and_left_empty(tmp_path: Path) -> None:
    """A broken link does not stop the file from opening, nor touches the other links."""
    grid = make_grid()
    link_units(grid)
    save(grid, tmp_path / 'good.veragrid')

    def break_first_link(records: List[Dict[str, Any]]) -> None:
        records[0]['unit_transformer'] = 'f' * 32

    edit_compensators(tmp_path / 'good.veragrid', tmp_path / 'broken.veragrid', break_first_link)
    loaded, errors = load(tmp_path / 'broken.veragrid')

    assert errors == ['unit_transformer']
    t1, t2 = loaded.transformers2w
    assert [c.unit_transformer for c in loaded.synchronous_compensators] == [None, t1, t2]


# ----------------------------------------------------------------------------------------------------------------------
# Deletion of the transformer
# ----------------------------------------------------------------------------------------------------------------------

def move_machines_away(grid: vg.MultiCircuit) -> None:
    """Connect to FAR the machines of the bus LV1, so that they outlive it."""
    for elm in list(grid.generators) + list(grid.synchronous_compensators):
        elm.bus = grid.buses[3]


def delete_with_its_bus(grid: vg.MultiCircuit) -> None:
    """Delete T1 with one of its buses."""
    move_machines_away(grid)
    grid.delete_bus(grid.buses[0], delete_associated=True)


def delete_with_its_buses(grid: vg.MultiCircuit) -> None:
    """Delete T1 with one of its buses, in the batch route."""
    move_machines_away(grid)
    grid.delete_buses([grid.buses[0]], delete_associated=True)


DELETION_ROUTES: Dict[str, Callable[[vg.MultiCircuit], None]] = {
    'delete_transformer2w': lambda grid: grid.delete_transformer2w(grid.transformers2w[0]),
    'delete_element': lambda grid: grid.delete_element(grid.transformers2w[0]),
    'delete_branch': lambda grid: grid.delete_branch(grid.transformers2w[0]),
    'delete_bus': delete_with_its_bus,
    'delete_buses': delete_with_its_buses,
}


@pytest.mark.parametrize('route', list(DELETION_ROUTES))
def test_deleting_the_transformer_empties_its_links(tmp_path: Path, route: str) -> None:
    """Every way of deleting a transformer empties the links of all the machines that share it, and only those."""
    grid = make_grid()
    link_units(grid)
    t1, t2 = grid.transformers2w
    grid.generators[0].unit_transformer = t1
    grid.batteries[0].unit_transformer = t1

    DELETION_ROUTES[route](grid)

    assert grid.transformers2w == [t2]
    assert [c.name for c in grid.synchronous_compensators] == ['C1', 'C2', 'C3']
    assert [c.unit_transformer for c in grid.synchronous_compensators] == [None, None, t2]
    assert grid.generators[0].unit_transformer is None
    assert grid.batteries[0].unit_transformer is None

    save(grid, tmp_path / 'deleted.veragrid')
    loaded, errors = load(tmp_path / 'deleted.veragrid')
    assert errors == []
    assert [c.unit_transformer for c in loaded.synchronous_compensators] == [None, None, loaded.transformers2w[0]]


def test_the_machine_types_are_the_expected_ones() -> None:
    """The next test covers at least these three."""
    assert set(get_machine_types()) >= {DeviceType.GeneratorDevice, DeviceType.BatteryDevice,
                                        DeviceType.SynchronousCompensatorDevice}


@pytest.mark.parametrize('device_type', get_machine_types())
@pytest.mark.parametrize('route', ['delete_transformer2w', 'delete_buses'])
def test_no_type_with_a_unit_transformer_is_forgotten(device_type: DeviceType, route: str) -> None:
    """Any device that declares a unit transformer, those added later included, can choose it and has it emptied."""
    grid = make_grid()
    machine = grid.get_elements_by_type(device_type)[0]
    machine.unit_transformer = grid.transformers2w[0]

    _, lists = grid.get_dictionary_of_lists(device_type)
    assert lists[DeviceType.Transformer2WDevice] == grid.transformers2w

    DELETION_ROUTES[route](grid)

    assert machine.unit_transformer is None


def test_deleting_other_devices_keeps_the_links() -> None:
    """Deleting a line, or one of the compensators that share the transformer, changes no link."""
    grid = make_grid()
    link_units(grid)
    t1, t2 = grid.transformers2w

    grid.delete_line(grid.lines[0])
    grid.delete_synchronous_compensator(grid.synchronous_compensators[0])

    assert [c.unit_transformer for c in grid.synchronous_compensators] == [t1, t2]
    assert grid.transformers2w == [t1, t2]


# ----------------------------------------------------------------------------------------------------------------------
# Copies
# ----------------------------------------------------------------------------------------------------------------------

def test_copy_of_a_compensator_keeps_the_data() -> None:
    """A copied compensator has the same data and the same unit transformer."""
    grid = make_grid()
    fill_machine_data(grid)
    link_units(grid)
    original = grid.synchronous_compensators[0]

    copied = original.copy()

    assert copied is not original
    assert copied.unit_transformer is original.unit_transformer
    for name, (_, _, value) in MACHINE_DATA.items():
        assert getattr(copied, name) == value


def test_copy_of_a_grid_links_to_the_copied_transformer() -> None:
    """The links of a copied grid point to its own transformers, and deleting one leaves the original alone."""
    grid = make_grid()
    fill_machine_data(grid)
    link_units(grid)

    copied = grid.copy()
    t1, t2 = copied.transformers2w

    assert t1 is not grid.transformers2w[0]
    for compensator, transformer in zip(copied.synchronous_compensators, (t1, t1, t2)):
        assert compensator.unit_transformer is transformer
        for name, (_, _, value) in MACHINE_DATA.items():
            assert getattr(compensator, name) == value

    copied.delete_transformer2w(t1)
    assert copied.synchronous_compensators[0].unit_transformer is None
    assert grid.synchronous_compensators[0].unit_transformer is grid.transformers2w[0]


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

    fill_machine_data(grid)
    link_units(grid)
    after = compute(grid)

    assert before.keys() == after.keys()
    for name, values in before.items():
        np.testing.assert_array_equal(after[name], values, err_msg=name)
