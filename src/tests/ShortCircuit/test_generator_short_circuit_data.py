# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
"""
Synchronous-machine data of IEC 60909-0:2016 declared in Generator: defaults, files, links and copies.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple, Type

import numpy as np
import pytest

import VeraGridEngine.api as vg
from VeraGridEngine.IO.dgs.parser.equipment.dgs_injection_conversions import convert_dgs_to_generator
from VeraGridEngine.IO.dgs.writer.equipment import convert_generator
from VeraGridEngine.IO.file_open import FileOpen
from VeraGridEngine.IO.file_save import FileSave
from VeraGridEngine.enumerations import DeviceType, LogSeverity, MethodShortCircuit, PrpCat, ShuntConnectionType

# datum: (unit, value that means "no data", a real value)
MACHINE_DATA: Dict[str, Tuple[str, float, float]] = {
    'Vnom': ('kV', 0.0, 10.5),
    'Pfnom': ('', 0.0, 0.85),
    'Xdpp': ('p.u.', 1e-20, 0.17),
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
    Two power station units on a 110 kV network: G1 and G2 behind T1, G3 behind T2, and a battery without unit.

    :return: Grid without any of the new data
    """
    grid = vg.MultiCircuit(Sbase=100.0)
    lv1 = grid.add_bus(vg.Bus(name='LV1', Vnom=10.0, is_slack=True))
    lv2 = grid.add_bus(vg.Bus(name='LV2', Vnom=10.0))
    hv = grid.add_bus(vg.Bus(name='HV', Vnom=110.0))
    far = grid.add_bus(vg.Bus(name='FAR', Vnom=110.0))

    impedances: Dict[str, float] = dict(r1=0.01, x1=0.2, r0=0.01, x0=0.1, r2=0.01, x2=0.2)
    grid.add_generator(lv1, vg.Generator(name='G1', P=20.0, Snom=60.0, **impedances))
    grid.add_generator(lv1, vg.Generator(name='G2', P=10.0, Snom=40.0, **impedances))
    grid.add_generator(lv2, vg.Generator(name='G3', P=15.0, Snom=50.0, **impedances))
    grid.add_battery(far, vg.Battery(name='B1', P=1.0, Snom=5.0, **impedances))

    grid.add_transformer2w(vg.Transformer2W(name='T1', bus_from=hv, bus_to=lv1, HV=110.0, LV=10.0,
                                            nominal_power=100.0, rate=100.0, r=0.005, x=0.12))
    grid.add_transformer2w(vg.Transformer2W(name='T2', bus_from=hv, bus_to=lv2, HV=110.0, LV=10.0,
                                            nominal_power=60.0, rate=60.0, r=0.005, x=0.2))
    grid.add_line(vg.Line(name='L1', bus_from=hv, bus_to=far, r=0.01, x=0.1, r0=0.03, x0=0.3, r2=0.01, x2=0.1))
    grid.add_load(far, vg.Load(name='D1', P=40.0, Q=10.0))
    return grid


def link_units(grid: vg.MultiCircuit) -> None:
    """Declare T1 as the unit transformer of G1 and G2, and T2 as the one of G3."""
    g1, g2, g3 = grid.generators
    t1, t2 = grid.transformers2w
    g1.unit_transformer = t1
    g2.unit_transformer = t1
    g3.unit_transformer = t2


def fill_machine_data(grid: vg.MultiCircuit) -> None:
    """Give a real value of every datum to every generator and battery."""
    for elm in list(grid.generators) + list(grid.batteries):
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


def edit_model(source: Path, target: Path, object_type: str,
               edit: Callable[[List[Dict[str, Any]]], None]) -> None:
    """
    Copy a VeraGrid file changing the records of one device type.

    :param source: File to read
    :param target: File to write
    :param object_type: Name of the records, such as generator
    :param edit: Function that changes the list of records
    """
    member: str = f'model_data/{object_type}.model'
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


# ----------------------------------------------------------------------------------------------------------------------
# Declaration
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('device_class', [vg.Generator, vg.Battery])
@pytest.mark.parametrize('name', list(MACHINE_DATA))
def test_declaration_of_each_datum(device_class: Type[vg.Generator], name: str) -> None:
    """Default, unit, category and coercion of each datum."""
    unit, no_data, value = MACHINE_DATA[name]
    device = device_class()
    prop = device.registered_properties[name]

    assert getattr(device, name) == no_data
    assert prop.units == unit
    assert prop.tpe is float
    assert prop.category == [PrpCat.SC]
    assert not prop.has_profile()
    assert prop.definition != ''

    setattr(device, name, str(value))
    assert getattr(device, name) == value

    with pytest.raises(ValueError):
        setattr(device, name, float('nan'))
    assert getattr(device, name) == value


def test_constructor_takes_each_datum() -> None:
    """The constructor of Generator takes the numeric data by name."""
    generator = vg.Generator(**{name: value for name, (_, _, value) in MACHINE_DATA.items()})
    for name, (_, _, value) in MACHINE_DATA.items():
        assert getattr(generator, name) == value


@pytest.mark.parametrize('device_class', [vg.Generator, vg.Battery])
def test_declaration_of_the_link(device_class: Type[vg.Generator]) -> None:
    """The unit transformer is empty by default, and the user can choose it among those of the grid."""
    grid = make_grid()
    device = device_class()
    prop = device.registered_properties['unit_transformer']

    assert device.unit_transformer is None
    assert prop.tpe == DeviceType.Transformer2WDevice
    assert prop.category == [PrpCat.SC]
    assert prop.editable

    _, lists = grid.get_dictionary_of_lists(device.device_type)
    assert lists[DeviceType.Transformer2WDevice] == grid.transformers2w


def test_no_name_is_declared_twice() -> None:
    """The new names hide none of the generator, its parents or the battery."""
    for device in (vg.Generator(), vg.Battery()):
        names: List[str] = [prop.name for prop in device.property_list]
        assert len(names) == len(set(names))


# ----------------------------------------------------------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('extension', FILE_FORMATS)
def test_round_trip_of_given_data(tmp_path: Path, extension: str) -> None:
    """Every datum and every link come back, and a shared transformer is one object of the loaded grid."""
    grid = make_grid()
    fill_machine_data(grid)
    link_units(grid)
    grid.batteries[0].unit_transformer = grid.transformers2w[1]
    save(grid, tmp_path / f'given{extension}')

    loaded, errors = load(tmp_path / f'given{extension}')

    assert errors == []
    for elm in list(loaded.generators) + list(loaded.batteries):
        for name, (_, _, value) in MACHINE_DATA.items():
            assert getattr(elm, name) == value, f'{elm.name}.{name}'

    t1, t2 = loaded.transformers2w
    assert [t.name for t in (t1, t2)] == ['T1', 'T2']
    assert [g.unit_transformer for g in loaded.generators] == [t1, t1, t2]
    assert loaded.batteries[0].unit_transformer is t2


@pytest.mark.parametrize('extension', FILE_FORMATS)
def test_round_trip_tells_no_data_from_zero(tmp_path: Path, extension: str) -> None:
    """The "no data" values come back exactly, and a zero resistance or a solid earth is still a zero."""
    grid = make_grid()
    solid = grid.generators[1]
    solid.Rg = 0.0
    solid.Rn = 0.0
    solid.Xn = 0.0
    save(grid, tmp_path / f'zero{extension}')

    loaded, errors = load(tmp_path / f'zero{extension}')

    assert errors == []
    absent, solid, _ = loaded.generators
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
    generator = grid.generators[0]
    assert generator.conn == ShuntConnectionType.GroundedStar

    generator.conn = conn
    generator.Rn, generator.Xn = impedance
    assert generator.conn == conn
    generator.conn = conn
    assert (generator.Rn, generator.Xn) == impedance

    save(grid, tmp_path / 'conn.veragrid')
    loaded, errors = load(tmp_path / 'conn.veragrid')
    assert errors == []
    assert loaded.generators[0].conn == conn
    assert (loaded.generators[0].Rn, loaded.generators[0].Xn) == impedance


def test_dgs_import_keeps_the_neutral_in_the_total() -> None:
    """The DGS importer adds 3·Zn to R0 and X0, so it leaves Rn and Xn at "no data", unless the earth is solid."""
    bus = vg.Bus(name='LV', Vnom=10.0)
    original = vg.Generator(name='G', P=10.0, Snom=50.0, Qmin=-20.0, Qmax=20.0,
                            r1=0.01, x1=0.2, r0=0.01, x0=0.1, r2=0.01, x2=0.2)
    original.bus = bus
    machine_type, machine = convert_generator(original, 't', 'g', 100.0, None)
    machine_type.nslty = 2  # YN
    machine_type.r0sy, machine_type.x0sy = 0.005, 0.05
    machine.cgnd = 0  # star point connected
    machine.iintgnd = 0
    machine.resy, machine.xesy = 0.0, 0.0
    _, solid = convert_dgs_to_generator(machine, {'g': [0]}, [bus], {'t': machine_type}, 100.0, vg.Logger(), {}, {})
    machine.resy, machine.xesy = 2.0, 0.5
    _, earthed = convert_dgs_to_generator(machine, {'g': [0]}, [bus], {'t': machine_type}, 100.0, vg.Logger(), {}, {})

    # 3·Zn on the base of 10 kV and 100 MVA, 1 Ohm
    assert earthed.conn == ShuntConnectionType.GroundedStar
    assert earthed.R0 - solid.R0 == pytest.approx(6.0)
    assert earthed.X0 - solid.X0 == pytest.approx(1.5)
    assert (solid.Rn, solid.Xn) == (0.0, 0.0)
    assert (earthed.Rn, earthed.Xn) == (1e-20, 1e-20)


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

    edit_model(tmp_path / 'new.veragrid', tmp_path / 'old.veragrid', 'generator', remove_new_properties)
    loaded, errors = load(tmp_path / 'old.veragrid')

    assert errors == []
    for elm in loaded.generators:
        assert elm.unit_transformer is None
        for name, (_, no_data, _) in MACHINE_DATA.items():
            assert getattr(elm, name) == no_data


@pytest.mark.parametrize('file_name', ['IEEE 14 zip costs.gridcal', 'IEEE 30 Bus with storage.xlsx'])
def test_grids_of_older_versions_open_with_the_defaults(file_name: str) -> None:
    """Grids of the repository saved by older versions."""
    loaded, errors = load(GRIDS / file_name)

    assert len(loaded.generators) > 0
    assert not set(errors) & set(NEW_PROPERTIES)
    for elm in list(loaded.generators) + list(loaded.batteries):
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

    edit_model(tmp_path / 'good.veragrid', tmp_path / 'broken.veragrid', 'generator', break_first_link)
    loaded, errors = load(tmp_path / 'broken.veragrid')

    assert errors == ['unit_transformer']
    t1, t2 = loaded.transformers2w
    assert [g.unit_transformer for g in loaded.generators] == [None, t1, t2]


# ----------------------------------------------------------------------------------------------------------------------
# Deletion of the transformer
# ----------------------------------------------------------------------------------------------------------------------

def delete_with_its_buses(grid: vg.MultiCircuit) -> None:
    """Delete T1 with one of its buses, in the batch route, moving its generators away first."""
    for generator in grid.generators:
        generator.bus = grid.buses[3]
    grid.delete_buses([grid.buses[0]], delete_associated=True)


def delete_with_its_bus(grid: vg.MultiCircuit) -> None:
    """Delete T1 with one of its buses, moving its generators away first."""
    for generator in grid.generators:
        generator.bus = grid.buses[3]
    grid.delete_bus(grid.buses[0], delete_associated=True)


@pytest.mark.parametrize('delete', [
    lambda grid: grid.delete_transformer2w(grid.transformers2w[0]),
    lambda grid: grid.delete_element(grid.transformers2w[0]),
    lambda grid: grid.delete_branch(grid.transformers2w[0]),
    delete_with_its_bus,
    delete_with_its_buses,
], ids=['delete_transformer2w', 'delete_element', 'delete_branch', 'delete_bus', 'delete_buses'])
def test_deleting_the_transformer_empties_its_links(tmp_path: Path,
                                                    delete: Callable[[vg.MultiCircuit], None]) -> None:
    """Every way of deleting a transformer empties the links to it, and only those."""
    grid = make_grid()
    link_units(grid)
    t1, t2 = grid.transformers2w
    grid.batteries[0].unit_transformer = t1

    delete(grid)

    assert grid.transformers2w == [t2]
    assert [g.name for g in grid.generators] == ['G1', 'G2', 'G3']
    assert [g.unit_transformer for g in grid.generators] == [None, None, t2]
    assert grid.batteries[0].unit_transformer is None

    save(grid, tmp_path / 'deleted.veragrid')
    loaded, errors = load(tmp_path / 'deleted.veragrid')
    assert errors == []
    assert [g.unit_transformer for g in loaded.generators] == [None, None, loaded.transformers2w[0]]


def test_deleting_other_devices_keeps_the_links() -> None:
    """Deleting a line, or one of the generators that share the transformer, changes no link."""
    grid = make_grid()
    link_units(grid)
    t1, t2 = grid.transformers2w

    grid.delete_line(grid.lines[0])
    grid.delete_generator(grid.generators[0])

    assert [g.unit_transformer for g in grid.generators] == [t1, t2]
    assert grid.transformers2w == [t1, t2]


# ----------------------------------------------------------------------------------------------------------------------
# Copies
# ----------------------------------------------------------------------------------------------------------------------

def test_copy_of_a_generator_keeps_the_data() -> None:
    """A copied generator has the same data and the same unit transformer."""
    grid = make_grid()
    fill_machine_data(grid)
    link_units(grid)
    original = grid.generators[0]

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
    for generator, transformer in zip(copied.generators, (t1, t1, t2)):
        assert generator.unit_transformer is transformer
        for name, (_, _, value) in MACHINE_DATA.items():
            assert getattr(generator, name) == value

    copied.delete_transformer2w(t1)
    assert copied.generators[0].unit_transformer is None
    assert grid.generators[0].unit_transformer is grid.transformers2w[0]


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
        assert np.any(data[f'{method}.SCpower'] != 0.0) or np.any(data[f'{method}.IfA'] != 0.0), str(method)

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
