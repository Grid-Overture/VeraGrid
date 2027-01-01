# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
"""
IEC 60909 data of machines, external grids and transformers read from CGMES 2.4.15 and 3.0 files: each datum with its
value, files without them, 0 told apart from missing, neutrals that are not earthed, values that cannot be used, and
results that do not change. The files are those of MiniGrid, a public configuration of ENTSO-E, edited by the tests.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pytest

import VeraGridEngine.api as vg
from VeraGridEngine.IO.file_open import FileOpen, FileOpenOptions, FileType
from VeraGridEngine.data_logger import DataLogger
from VeraGridEngine.enumerations import (CGMESVersions, CgmesTopologyMode, FaultType, MethodShortCircuit,
                                         PhasesShortCircuit, TapChangerSwitching)

NO_DATA: Tuple[float, float] = (1e-20, 1e-20)

VERSIONS: Tuple[CGMESVersions, ...] = (CGMESVersions.v2_4_15, CGMESVersions.v3_0_0)

GRIDS: Path = Path(__file__).parent.parent / 'data' / 'grids'
MINI_GRID_2: Path = (GRIDS / 'CGMES_2_4_15' / 'TestConfigurations_packageCASv2.0' / 'MiniGrid' / 'BusBranch'
                     / 'CGMES_v2.4.15_MiniGridTestConfiguration_BaseCase_v3.zip')
MINI_GRID_3: Path = (GRIDS / 'CGMES_ConformityAssessmentScheme_TestConfigurations_v3-0-3' / 'v3.0' / 'MiniGrid'
                     / 'MiniGrid-Merged')

# fields of the new data
NEW_FIELDS: str = (r'RotatingMachine\.(ratedU|ratedPowerFactor)|TapChanger\.ltcFlag|'
                   r'SynchronousMachine\.(r|satDirectSubtransX|voltageRegulationRange|earthing\w*)|'
                   r'ExternalNetworkInjection\.((max|min)(InitialSymShCCurrent|[RZ]\dTo[XZ]\dRatio)|voltageFactor)|'
                   r'TransformerEnd\.(grounded|rground|xground)')

Edit = Callable[[str], str]


def set_field(element: str, name: str, field: str, value: object, end: int | None = None) -> Edit:
    """
    Edit of one field of an element.

    :param element: CIM class
    :param name: Name of the element
    :param field: Class and name of the field
    :param value: New text, None to remove the field
    :param end: endNumber, when several elements share the name
    :return: Function that edits the text of a file
    """

    def edit_element(match: re.Match[str]) -> str:
        text: str = match.group(0)
        if (f'IdentifiedObject.name>{name}<' in text
                and (end is None or f'TransformerEnd.endNumber>{end}<' in text)):
            text = re.sub(rf'\s*<cim:{re.escape(field)}(>[^<]*</cim:{re.escape(field)}>| [^>]*/>)', '', text)
            if value is not None:
                text = text.replace(f'</cim:{element}>', f'<cim:{field}>{value}</cim:{field}></cim:{element}>')
            else:
                pass
        else:
            pass
        return text

    return lambda content: re.sub(rf'<cim:{element} .*?</cim:{element}>', edit_element, content, flags=re.DOTALL)


def remove_new_fields(content: str) -> str:
    """
    Take all the new data out of a file.

    :param content: Text of the file
    :return: Text without them
    """
    return re.sub(rf'\s*<cim:({NEW_FIELDS})>[^<]*</cim:\1>', '', content)


def load(version: CGMESVersions, folder: Path, *edits: Edit) -> Tuple[vg.MultiCircuit, DataLogger]:
    """
    Edit the files of MiniGrid and import them.

    :param version: CGMES version
    :param folder: Folder of the edited files
    :param edits: Edits of the text of each file
    :return: Grid, logger of the conversion
    """
    if version == CGMESVersions.v2_4_15:
        with zipfile.ZipFile(MINI_GRID_2) as source:
            contents = {name: source.read(name).decode('utf-8') for name in source.namelist()}
        options = FileOpenOptions(file_type=FileType.CGMES, cgmes_version=version)
    else:
        contents = {path.name: path.read_text(encoding='utf-8') for path in MINI_GRID_3.glob('*.xml')}
        options = FileOpenOptions(file_type=FileType.CGMES, cgmes_version=version,
                                  cgmes_topology_mode=CgmesTopologyMode.ConnectivityNode)

    published = contents
    for edit in edits:
        contents = {name: edit(content) for name, content in contents.items()}
    assert contents != published or len(edits) == 0

    file_names: List[str] = list()
    for name, content in contents.items():
        (folder / name).write_text(content, encoding='utf-8')
        file_names.append(str(folder / name))

    opener = FileOpen(sorted(file_names), options=options)
    return opener.open(), opener.cgmes_logger


def get_logged(logger: DataLogger) -> List[str]:
    """
    Properties named by the short-circuit warnings.

    :param logger: Logger
    :return: List of property names
    """
    return [e.property_name for e in logger.entries if 'left without data' in e.msg]


def get_data(grid: vg.MultiCircuit) -> Dict[str, object]:
    """
    New data of the grid: machines and external grids by name, neutrals by transformer and bus voltage.

    :param grid: MultiCircuit
    :return: Values by name
    """
    data: Dict[str, object] = dict()
    for elm in grid.generators:
        for prop in ('Vnom', 'Pfnom', 'Xdpp', 'Rg', 'Vreg_range'):
            data[f'{elm.name}.{prop}'] = getattr(elm, prop)
        data[f'{elm.name}.neutral'] = (elm.Rn, elm.Xn)
    for elm in grid.external_grids:
        for prop in ('Ikq', 'RX', 'Z0Z1', 'R0X0', 'c'):
            for case in ('max', 'min'):
                data[f'{elm.name}.{prop}_{case}'] = getattr(elm, f'{prop}_{case}')
    for elm in grid.transformers2w:
        data[f'{elm.name}.{elm.bus_from.Vnom:.0f}'] = (elm.Rn_f, elm.Xn_f)
        data[f'{elm.name}.{elm.bus_to.Vnom:.0f}'] = (elm.Rn_t, elm.Xn_t)
        data[f'{elm.name}.switching'] = elm.tap_changer.switching
    for elm in grid.transformers3w:
        for winding in (elm.winding1, elm.winding2, elm.winding3):
            data[f'{elm.name}.{winding.bus_from.Vnom:.0f}'] = (winding.Rn_f, winding.Xn_f)
            data[f'{elm.name}.{winding.bus_from.Vnom:.0f}.switching'] = winding.tap_changer.switching
    return data


@pytest.fixture(scope='module', params=VERSIONS, ids=str)
def original(request: pytest.FixtureRequest,
             tmp_path_factory: pytest.TempPathFactory) -> Tuple[CGMESVersions, Dict[str, object]]:
    """Version and data of MiniGrid as published."""
    grid, logger = load(request.param, tmp_path_factory.mktemp('original'))
    assert get_logged(logger) == []
    return request.param, get_data(grid)


def check_changes(original_data: Dict[str, object], data: Dict[str, object], changes: Dict[str, object]) -> None:
    """
    Check that only some data change.

    :param original_data: Data of the original file
    :param data: Data of the edited file
    :param changes: New value of each datum that changes
    """
    assert data.keys() == original_data.keys()
    assert {name: value for name, value in data.items() if value != original_data[name]} == changes


def test_every_datum_arrives(original: Tuple[CGMESVersions, Dict[str, object]]) -> None:
    """Each datum of the file gets its value, in the units and on the side of the device."""
    data = original[1]

    machine = {prop: data[f'G2.{prop}'] for prop in ('Vnom', 'Pfnom', 'Xdpp', 'Rg', 'Vreg_range', 'neutral')}
    assert machine == dict(Vnom=10.5, Pfnom=0.9, Xdpp=0.16, Rg=0.005, Vreg_range=7.5, neutral=NO_DATA)
    assert (data['G1.Xdpp'], data['G3.Xdpp'], data['G1.Rg'], data['G3.Rg']) == (0.14, 0.1, 0.002, 0.018)

    # Q2 has no minimum current, and 0 in all its minimum data
    assert [data[f'Q2.{name}_max'] for name in ('Ikq', 'RX', 'Z0Z1', 'R0X0', 'c')] == [16.0, 0.1, 3.34865, 0.2, 1.1]
    assert [data[f'Q2.{name}_min'] for name in ('Ikq', 'RX', 'Z0Z1', 'R0X0', 'c')] == [0.0, 1e-20, 1e-20, 1e-20, 0.0]

    # T1 has its LV bus at "from" in both versions, and T6 only in version 3.0
    assert (data['T1.110'], data['T1.21']) == ((0.0, 22.0), NO_DATA)
    assert (data['T6.110'], data['T6.10']) == (NO_DATA, (0.0, 100.0))
    assert (data['T3.380'], data['T3.110'], data['T3.30']) == ((0.0, 0.0), NO_DATA, NO_DATA)
    assert (data['T4.380'], data['T4.110'], data['T4.30']) == (NO_DATA, (0.0, 0.0), NO_DATA)

    on_load = {name for name, value in data.items() if value == TapChangerSwitching.OnLoad}
    assert on_load == {'T1.switching', 'T3.380.switching', 'T4.380.switching'}


def test_asynchronous_machines_are_not_filled(original: Tuple[CGMESVersions, Dict[str, object]]) -> None:
    """The data are those of synchronous machines."""
    data = original[1]
    assert (data['M3.Vnom'], data['M3.Pfnom'], data['M3.Xdpp'], data['M3.Rg']) == (0.0, 0.0, 1e-20, 1e-20)


@pytest.mark.parametrize('version', VERSIONS, ids=str)
def test_file_without_the_data(tmp_path: Path, version: CGMESVersions) -> None:
    """A file without the fields leaves "no data" everywhere and logs nothing about them."""
    grid, logger = load(version, tmp_path, remove_new_fields)
    assert get_logged(logger) == []
    no_data = {'Vnom': 0.0, 'Pfnom': 0.0, 'Xdpp': 1e-20, 'Rg': 1e-20, 'Vreg_range': 0.0, 'Ikq': 0.0, 'c': 0.0,
               'RX': 1e-20, 'Z0Z1': 1e-20, 'R0X0': 1e-20, 'switching': TapChangerSwitching.Unknown}
    for name, value in get_data(grid).items():
        assert value == no_data.get(name.split('.')[-1].split('_m')[0], NO_DATA), name


def test_maximum_and_minimum_are_not_mixed(original: Tuple[CGMESVersions, Dict[str, object]], tmp_path: Path) -> None:
    """Each ratio goes with the current of its case, and the voltage factor with both."""
    version, data = original
    feeder = ('ExternalNetworkInjection', 'Q2')
    grid, _ = load(version, tmp_path,
                   set_field(*feeder, 'ExternalNetworkInjection.minInitialSymShCCurrent', 12500),
                   set_field(*feeder, 'ExternalNetworkInjection.minR1ToX1Ratio', 0.3),
                   set_field(*feeder, 'ExternalNetworkInjection.minZ0ToZ1Ratio', 2.5),
                   set_field(*feeder, 'ExternalNetworkInjection.maxR0ToX0Ratio', 0))
    check_changes(data, get_data(grid), {'Q2.Ikq_min': 12.5, 'Q2.RX_min': 0.3, 'Q2.Z0Z1_min': 2.5, 'Q2.R0X0_min': 0.0,
                                         'Q2.c_min': 1.1, 'Q2.R0X0_max': 0.0})


@pytest.mark.parametrize('edits, neutral', [
    (dict(earthing='true', earthingStarPointR=3, earthingStarPointX=40), (3.0, 40.0)),
    (dict(earthing='true', earthingStarPointR=0, earthingStarPointX=0), (0.0, 0.0)),
    (dict(earthing='false', earthingStarPointR=3, earthingStarPointX=40), NO_DATA),
    (dict(earthing=None, earthingStarPointR=3, earthingStarPointX=40), NO_DATA),
    (dict(earthing='true', earthingStarPointR=None, earthingStarPointX=None), NO_DATA),
])
def test_machine_neutral(original: Tuple[CGMESVersions, Dict[str, object]], tmp_path: Path, edits: Dict[str, object],
                         neutral: Tuple[float, float]) -> None:
    """The neutral of a machine that is earthed; 0 is a solid earth and a missing impedance is not."""
    version, data = original
    grid, logger = load(version, tmp_path, *[set_field('SynchronousMachine', 'G2', f'SynchronousMachine.{name}', value)
                                             for name, value in edits.items()])
    check_changes(data, get_data(grid), {} if neutral == NO_DATA else {'G2.neutral': neutral})
    assert get_logged(logger) == []


@pytest.mark.parametrize('name, end, edits, changes, logged', [
    ('T1', 1, dict(rground=1.5), {'T1.110': (1.5, 22.0)}, []),
    ('T1', 1, dict(grounded='false'), {'T1.110': NO_DATA}, ['rground, xground']),
    ('T1', 1, dict(rground=None, xground=None), {'T1.110': NO_DATA}, []),
    ('T1', 1, dict(xground=None), {'T1.110': NO_DATA}, ['Rn_t, Xn_t']),
    ('T1', 2, dict(grounded='true'), {}, []),  # a delta
    ('T2', 1, dict(grounded='true', xground=7), {}, ['rground, xground']),  # a star without its neutral out
    ('T3', 1, dict(rground=2, xground=9), {'T3.380': (2.0, 9.0)}, []),
    ('T4', 2, dict(rground=3, xground=8), {'T4.110': (3.0, 8.0)}, []),
    ('T4', 2, dict(grounded='false'), {'T4.110': NO_DATA}, []),
    ('T1', 1, dict(Terminal=None), {'T1.110': NO_DATA}, ['Terminal']),  # its side is not known
])
def test_transformer_neutral(original: Tuple[CGMESVersions, Dict[str, object]], tmp_path: Path, name: str, end: int,
                             edits: Dict[str, object], changes: Dict[str, object], logged: List[str]) -> None:
    """The neutral of each end goes to its side; an end that is not earthed or has no neutral keeps "no data"."""
    version, data = original
    grid, logger = load(version, tmp_path, *[
        set_field('PowerTransformerEnd', name, f'TransformerEnd.{field}', value, end=end)
        for field, value in edits.items()])
    check_changes(data, get_data(grid), changes)
    assert get_logged(logger) == logged


@pytest.mark.parametrize('value, switching', [('false', TapChangerSwitching.OffLoad),
                                              (None, TapChangerSwitching.Unknown)])
def test_switching(original: Tuple[CGMESVersions, Dict[str, object]], tmp_path: Path, value: str | None,
                   switching: TapChangerSwitching) -> None:
    """False is off load and a missing flag is unknown, in transformers of two and three windings."""
    version, data = original
    flag = re.compile(r'\s*<cim:TapChanger.ltcFlag>\w*</cim:TapChanger.ltcFlag>')
    text = '' if value is None else f'<cim:TapChanger.ltcFlag>{value}</cim:TapChanger.ltcFlag>'
    grid, _ = load(version, tmp_path, lambda content: flag.sub(text, content))
    check_changes(data, get_data(grid), {'T1.switching': switching, 'T3.380.switching': switching,
                                         'T4.380.switching': switching})


@pytest.mark.parametrize('field, value, changed, no_data, logged', [
    ('RotatingMachine.ratedPowerFactor', 1.3, 'Pfnom', 0.0, ['Pfnom']),
    ('SynchronousMachine.satDirectSubtransX', -0.2, 'Xdpp', 1e-20, ['Xdpp']),
    ('SynchronousMachine.satDirectSubtransX', 'INF', 'Xdpp', 1e-20, ['Xdpp']),
    ('SynchronousMachine.satDirectSubtransX', 'NaN', 'Xdpp', 1e-20, ['Xdpp']),
    ('SynchronousMachine.satDirectSubtransX', 'abc', 'Xdpp', 1e-20, []),  # the parser logs it, see below
    ('SynchronousMachine.r', -1, 'Rg', 1e-20, ['Rg']),
])
def test_value_that_cannot_be_used(original: Tuple[CGMESVersions, Dict[str, object]], tmp_path: Path, field: str,
                                   value: object, changed: str, no_data: float, logged: List[str]) -> None:
    """It is logged and left as "no data", and the rest of the file is imported."""
    version, data = original
    grid, logger = load(version, tmp_path, set_field('SynchronousMachine', 'G2', field, value))
    check_changes(data, get_data(grid), {f'G2.{changed}': no_data})
    assert get_logged(logger) == logged
    assert logged or [e.property_name for e in logger.entries if e.msg == 'Value error'] == [field.split('.')[1]]


def test_feeder_value_that_cannot_be_used(original: Tuple[CGMESVersions, Dict[str, object]], tmp_path: Path) -> None:
    """A bad current leaves its case without current nor factor, and a bad ratio only that ratio."""
    version, data = original
    grid, logger = load(version, tmp_path,
                        set_field('ExternalNetworkInjection', 'Q2',
                                  'ExternalNetworkInjection.maxInitialSymShCCurrent', -16000),
                        set_field('ExternalNetworkInjection', 'Q1',
                                  'ExternalNetworkInjection.maxZ0ToZ1Ratio', 'INF'))
    check_changes(data, get_data(grid), {'Q2.Ikq_max': 0.0, 'Q2.c_max': 0.0, 'Q1.Z0Z1_max': 1e-20})
    assert sorted(get_logged(logger)) == ['Ikq_max', 'Z0Z1_max']


def test_subtransient_reactance_without_its_base(original: Tuple[CGMESVersions, Dict[str, object]],
                                                 tmp_path: Path) -> None:
    """Without ratedS the importer makes up Snom, which cannot be the base of the reactance."""
    version, data = original
    grid, logger = load(version, tmp_path, set_field('SynchronousMachine', 'G2', 'RotatingMachine.ratedS', None))
    check_changes(data, get_data(grid), {'G2.Xdpp': 1e-20})
    assert get_logged(logger) == ['satDirectSubtransX']


def compute(grid: vg.MultiCircuit) -> Dict[str, np.ndarray]:
    """
    Power flow, and a three-phase and an earth fault at every bus by sequences and a three-phase one by IEC 60909.

    :param grid: Grid to calculate
    :return: Results by name
    """
    pf_options = vg.PowerFlowOptions(control_q=False)
    pf = vg.power_flow(grid, pf_options)
    assert pf.converged
    data: Dict[str, np.ndarray] = {'voltage': pf.voltage, 'Sf': pf.Sf}
    for method, fault in ((MethodShortCircuit.sequences, FaultType.LLL),
                          (MethodShortCircuit.sequences, FaultType.LG),
                          (MethodShortCircuit.iec60909, FaultType.LLL)):
        grid.short_circuit_event.clear()
        for bus in grid.buses:
            phases = PhasesShortCircuit.a if fault == FaultType.LG else PhasesShortCircuit.abc
            grid.add_short_circuit_event(vg.ShortCircuitEvent(device=bus, name=bus.name, method=method,
                                                              fault_type=fault, phases=phases))
        driver = vg.ShortCircuitDriver(grid, vg.ShortCircuitOptions(), pf_options, pf, None)
        driver.run()
        for name in ('ICurrent', 'SCpower', 'voltage0', 'voltage1', 'fault_solved'):
            data[f'{method}.{fault}.{name}'] = np.array(getattr(driver.results, name))
    return data


@pytest.mark.parametrize('version', VERSIONS, ids=str)
def test_the_data_change_no_result(tmp_path: Path, version: CGMESVersions) -> None:
    """Power flow and short circuit are the same, bit by bit, with and without the data in the file."""
    after = compute(load(version, tmp_path)[0])
    before = compute(load(version, tmp_path, remove_new_fields)[0])
    assert before.keys() == after.keys()
    assert np.any(before[f'{MethodShortCircuit.sequences}.{FaultType.LLL}.SCpower'] != 0.0)
    for name, values in before.items():
        np.testing.assert_array_equal(after[name], values, err_msg=name)
