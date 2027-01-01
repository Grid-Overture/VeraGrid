# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
"""
IEC 60909 data read from IIDM, pandapower, OpenDSS, Power Grid Model and the sequence files of PSS/E: each datum with
its value, 0 told apart from missing, neutrals that are not earthed, values that cannot be used, and nothing else of
the grid changed by them.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest

import VeraGridEngine.api as vg
import VeraGridEngine.IO.others.pandapower_parser as pandapower_parser
from VeraGridEngine.IO.iidm.iidm_to_veragrid import iidm_to_veragrid
from VeraGridEngine.IO.opendss.native_to_veragrid import native_opendss_to_veragrid
from VeraGridEngine.IO.pgm.pgm_import import convert_pgm_snapshot
from VeraGridEngine.IO.raw.psse_circuit import PsseCircuit
from VeraGridEngine.IO.raw.raw_to_veragrid import psse_to_veragrid
from VeraGridEngine.IO.raw.seq_parser import parse_seq
from VeraGridEngine.IO.raw.versioned.v35.bus import RawBusV35
from VeraGridEngine.IO.raw.versioned.v35.generator import RawGeneratorV35
from VeraGridEngine.IO.raw.versioned.v35.transformer import RawTransformerV35
from VeraGridEngine.basic_structures import Logger
from VeraGridEngine.enumerations import TapChangerSwitching

NO_DATA: Tuple[float, float] = (1e-20, 1e-20)

MACHINE_DATA: Tuple[str, ...] = ('Vnom', 'Pfnom', 'Xdpp', 'Rg', 'Vreg_range', 'Rn', 'Xn', 'unit_transformer')
GRID_DATA: Tuple[str, ...] = tuple(f'{prop}_{case}' for prop in ('Ikq', 'RX', 'Z0Z1', 'R0X0', 'c')
                                   for case in ('max', 'min'))
NEUTRAL_DATA: Tuple[str, ...] = ('Rn_f', 'Xn_f', 'Rn_t', 'Xn_t')


def get_logged(logger: Logger) -> List[str]:
    """
    Properties named by the short-circuit warnings.

    :param logger: Logger
    :return: List of property names
    """
    return [e.device_property for e in logger.entries if 'left without data' in e.msg]


def get_neutrals(elm: vg.Transformer2W) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """
    Neutral impedances of a transformer or winding.

    :param elm: Transformer
    :return: (R, X) at "from", (R, X) at "to"
    """
    return (elm.Rn_f, elm.Xn_f), (elm.Rn_t, elm.Xn_t)


def get_other_properties(grid: vg.MultiCircuit) -> Dict[str, str]:
    """
    Every property of every device but the new data and the identifiers made at random.

    :param grid: MultiCircuit
    :return: Values by device and property
    """
    devices = list(grid.get_all_elements_iter())
    for elm in grid.transformers3w:
        devices += [elm.winding1, elm.winding2, elm.winding3]

    data: Dict[str, str] = dict()
    for i, elm in enumerate(devices):
        for prop in elm.registered_properties:
            if prop in MACHINE_DATA + GRID_DATA + NEUTRAL_DATA + ('idtag', 'rdfid', 'color', 'rms_model', 'emt_model'):
                continue
            value = getattr(elm, prop)
            if isinstance(value, (bool, int, float, str, np.ndarray)):
                data[f'{i} {elm.device_type.value} {elm.name} {prop}'] = repr(value)
            elif hasattr(value, 'idtag'):
                data[f'{i} {elm.device_type.value} {elm.name} {prop}'] = value.name
            else:
                pass
    return data


def check_same_grid(grid: vg.MultiCircuit, grid_without: vg.MultiCircuit) -> None:
    """
    Check that the data of the file change nothing else, and that the grid of the file without them has none.

    :param grid: Grid of the file with the data
    :param grid_without: Grid of the file without them
    """
    properties = get_other_properties(grid)
    assert len(properties) > 50
    assert properties == get_other_properties(grid_without)

    for elm in grid_without.generators:
        assert [getattr(elm, prop) for prop in MACHINE_DATA] == [0.0, 0.0, 1e-20, 1e-20, 0.0, 1e-20, 1e-20, None]
    for elm in grid_without.external_grids:
        assert all(getattr(elm, prop) in (0.0 if prop[:2] in ('Ik', 'c_') else 1e-20,) for prop in GRID_DATA)
    for elm in grid_without.transformers2w:
        assert get_neutrals(elm) == (NO_DATA, NO_DATA)
        assert elm.tap_changer.switching == TapChangerSwitching.Unknown


# ---------------------------------------------------------------- IIDM

IIDM_GENERATOR = '<generatorFortescue rz="0.1" xz="0.2" grounded="true" groundingR="2" groundingX="30"/>'
IIDM_TWO_WINDINGS = ('<twoWindingsTransformerFortescue freeFluxes="true" connectionType1="Y_GROUNDED" '
                     'connectionType2="DELTA" groundingR1="1.5" groundingX1="22" groundingR2="3" groundingX2="4"/>')
IIDM_THREE_WINDINGS = ('<threeWindingsTransformerFortescue>'
                       '<leg1 freeFluxes="true" connectionType="Y_GROUNDED" groundingR="1" groundingX="11"/>'
                       '<leg2 freeFluxes="true" connectionType="Y" groundingR="2" groundingX="12"/>'
                       '<leg3 freeFluxes="true" connectionType="Y_GROUNDED" groundingX="13"/>'
                       '</threeWindingsTransformerFortescue>')
IIDM_ON_LOAD = 'loadTapChangingCapabilities="true"'


def load_iidm(folder: Path, generator: str = '', two_windings: str = '', three_windings: str = '',
              on_load: str = '') -> Tuple[vg.MultiCircuit, Logger]:
    """
    Import an IIDM network with a generator and transformers of two and three windings.

    :param folder: Folder of the file
    :param generator: Extension of the generator
    :param two_windings: Extension of the transformer of two windings
    :param three_windings: Extension of the transformer of three windings
    :param on_load: Attribute of the ratio tap changer
    :return: Grid, logger
    """

    def level(name: str, voltage: int, content: str = '') -> str:
        return (f'<voltageLevel id="V{name}" nominalV="{voltage}" topologyKind="BUS_BREAKER"><busBreakerTopology>'
                f'<bus id="{name}"/></busBreakerTopology>{content}</voltageLevel>')

    def sides(voltages: Tuple[int, ...]) -> str:
        return ' '.join(f'ratedU{i}="{v}" voltageLevelId{i}="V{n}" bus{i}="{n}" connectableBus{i}="{n}"'
                        for i, (n, v) in enumerate(zip('ABC', voltages), start=1))

    extensions = ''.join(f'<extension id="{idn}">{text}</extension>'
                         for idn, text in (('G', generator), ('T2', two_windings), ('T3', three_windings)) if text)
    path: Path = folder / 'sc.xiidm'
    path.write_text(f'''<network xmlns="http://www.powsybl.org/schema/iidm/1_12" id="sc"><substation id="S">
      {level('A', 220, '<generator id="G" energySource="HYDRO" minP="0" maxP="90" voltageRegulatorOn="true" '
                       'targetP="50" targetV="220" ratedS="100" bus="A" connectableBus="A"/>')}
      {level('B', 110)}{level('C', 20)}
      <twoWindingsTransformer id="T2" r="0.5" x="12" g="0" b="0" {sides((220, 110))}>
        <ratioTapChanger lowTapPosition="0" tapPosition="1" regulating="false" {on_load}>
          <step r="0" x="0" g="0" b="0" rho="0.95"/><step r="0" x="0" g="0" b="0" rho="1"/>
          <step r="0" x="0" g="0" b="0" rho="1.05"/></ratioTapChanger></twoWindingsTransformer>
      <threeWindingsTransformer id="T3" ratedU0="220" r1="1" x1="20" g1="0" b1="0" r2="1" x2="21" r3="1" x3="22"
        {sides((220, 110, 20))}/></substation>{extensions}</network>''', encoding='utf-8')
    logger = Logger()
    return iidm_to_veragrid(str(path), logger), logger


def test_iidm_data(tmp_path: Path) -> None:
    """The neutrals of the Fortescue extensions, each on its side, and the capability of the tap changer."""
    grid, logger = load_iidm(tmp_path, IIDM_GENERATOR, IIDM_TWO_WINDINGS, IIDM_THREE_WINDINGS, IIDM_ON_LOAD)
    assert (grid.generators[0].Rn, grid.generators[0].Xn) == (2.0, 30.0)
    assert get_neutrals(grid.transformers2w[0]) == ((1.5, 22.0), NO_DATA)
    windings = grid.transformers3w[0]
    assert get_neutrals(windings.winding1) == ((1.0, 11.0), NO_DATA)
    assert get_neutrals(windings.winding2) == (NO_DATA, NO_DATA)
    assert get_neutrals(windings.winding3) == ((0.0, 13.0), NO_DATA)
    assert grid.transformers2w[0].tap_changer.switching == TapChangerSwitching.OnLoad
    assert get_logged(logger) == []

    check_same_grid(grid, load_iidm(tmp_path)[0])


@pytest.mark.parametrize('extension, neutral, logged', [
    ('grounded="true"', (0.0, 0.0), []),  # the format leaves out the values that are 0
    ('grounded="false" groundingR="2" groundingX="30"', NO_DATA, []),
    ('grounded="true" groundingR="-2" groundingX="30"', NO_DATA, ['Rn, Xn']),
    ('grounded="true" groundingR="abc" groundingX="30"', NO_DATA, ['Rn, Xn']),
    ('grounded="true" groundingR="2" groundingX="NaN"', NO_DATA, ['Rn, Xn']),
])
def test_iidm_generator_neutral(tmp_path: Path, extension: str, neutral: Tuple[float, float],
                                logged: List[str]) -> None:
    """Earthed, not earthed and values that cannot be used."""
    grid, logger = load_iidm(tmp_path, generator=f'<generatorFortescue {extension}/>')
    assert (grid.generators[0].Rn, grid.generators[0].Xn) == neutral
    assert get_logged(logger) == logged


def test_iidm_second_side_and_off_load(tmp_path: Path) -> None:
    """The second side of a transformer, and a changer without the capability."""
    extension = IIDM_TWO_WINDINGS.replace('"Y_GROUNDED"', '"Y"').replace('"DELTA"', '"Y_GROUNDED"')
    grid, _ = load_iidm(tmp_path, two_windings=extension, on_load='loadTapChangingCapabilities="false"')
    assert get_neutrals(grid.transformers2w[0]) == (NO_DATA, (3.0, 4.0))
    assert grid.transformers2w[0].tap_changer.switching == TapChangerSwitching.OffLoad


# ---------------------------------------------------------------- pandapower

class PandaNet(dict):
    """Tables of a pandapower net, which are read as attributes."""

    def __getattr__(self, name: str) -> object:
        """
        Get a table or a value.

        :param name: Name
        :return: Table or value
        """
        return self[name] if name in self else pd.DataFrame()


PANDA_GRID = dict(s_sc_max_mva=5000.0, s_sc_min_mva=2500.0, rx_max=0.1, rx_min=0.0, x0x_max=1.5, r0x0_max=0.4)
PANDA_GENERATOR = dict(vn_kv=21.0, cos_phi=0.85, rdss_ohm=0.002, pg_percent=5.0, rn_ohm=3.0, xn_ohm=40.0,
                       power_station_trafo=7)
PANDA_TRANSFORMER = dict(vector_group='YNd', rn_ohm=1.5, xn_ohm=22.0, oltc=True)
PANDA_THREE_WINDINGS = dict(vector_group='YN0yn0d5', rn_hv_ohm=1.0, xn_hv_ohm=11.0, rn_mv_ohm=2.0, xn_mv_ohm=12.0)


def load_pandapower(monkeypatch: pytest.MonkeyPatch, ext_grid: Dict[str, object] | None = None,
                    gen: Dict[str, object] | None = None, trafo: Dict[str, object] | None = None,
                    trafo3w: Dict[str, object] | None = None) -> Tuple[vg.MultiCircuit, Logger]:
    """
    Import a pandapower net. The package is optional and is not needed to read its tables.

    :param monkeypatch: Fixture
    :param ext_grid: More columns of the external grid
    :param gen: More columns of the generator
    :param trafo: More columns of the transformer of two windings, whose index is 7
    :param trafo3w: More columns of the transformer of three windings
    :return: Grid, logger
    """
    tap = dict(tap_changer_type='Ratio', tap_neutral=0, tap_min=-5, tap_max=5, tap_pos=1, tap_step_percent=1.5,
               tap_step_degree=0.0)
    net = PandaNet(
        f_hz=50.0, sn_mva=1.0,
        bus=pd.DataFrame([dict(name=f'B{i}', vn_kv=v, in_service=True) for i, v in enumerate((220.0, 20.0, 110.0))]),
        ext_grid=pd.DataFrame([dict(name='Q', bus=0, vm_pu=1.0, in_service=True, **(ext_grid or dict()))]),
        gen=pd.DataFrame([dict(name='G', bus=1, p_mw=50.0, vm_pu=1.0, in_service=True, **(gen or dict()))]),
        trafo=pd.DataFrame([dict(name='T', hv_bus=0, lv_bus=1, vn_hv_kv=220.0, vn_lv_kv=20.0, sn_mva=100.0,
                                 vk_percent=12.0, vkr_percent=0.3, **tap, **(trafo or dict()))], index=[7]),
        trafo3w=pd.DataFrame([dict(name='W', uuid='w', hv_bus=0, mv_bus=2, lv_bus=1, vn_hv_kv=220.0, vn_mv_kv=110.0,
                                   vn_lv_kv=20.0, sn_hv_mva=100.0, sn_mv_mva=100.0, sn_lv_mva=50.0,
                                   vk_hv_percent=10.0, vk_mv_percent=11.0, vk_lv_percent=12.0, vkr_hv_percent=0.3,
                                   vkr_mv_percent=0.3, vkr_lv_percent=0.3, **(trafo3w or dict()))]))
    monkeypatch.setattr(pandapower_parser, 'PANDAPOWER_AVAILABLE', True)
    monkeypatch.setattr(pandapower_parser, 'pandapowerNet', PandaNet, raising=False)
    logger = Logger()
    return pandapower_parser.Panda2VeraGrid(net, logger).get_multicircuit(), logger


def test_pandapower_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each column with its value, in the units and on the side of the device."""
    grid, logger = load_pandapower(monkeypatch, PANDA_GRID, PANDA_GENERATOR, PANDA_TRANSFORMER, PANDA_THREE_WINDINGS)
    feeder = grid.external_grids[0]
    assert feeder.Ikq_max == pytest.approx(5000.0 / (math.sqrt(3.0) * 220.0), rel=1e-15)
    assert feeder.Ikq_min == pytest.approx(2500.0 / (math.sqrt(3.0) * 220.0), rel=1e-15)
    assert (feeder.RX_max, feeder.RX_min, feeder.R0X0_max, feeder.R0X0_min) == (0.1, 0.0, 0.4, 1e-20)
    assert feeder.Z0Z1_max == pytest.approx(1.5 * abs(0.4 + 1j) / abs(0.1 + 1j), rel=1e-15)
    assert (feeder.Z0Z1_min, feeder.c_max, feeder.c_min) == (1e-20, 0.0, 0.0)

    machine = grid.generators[0]
    assert [getattr(machine, prop) for prop in MACHINE_DATA] == [21.0, 0.85, 1e-20, 0.002, 5.0, 3.0, 40.0,
                                                                 grid.transformers2w[0]]
    assert get_neutrals(grid.transformers2w[0]) == ((1.5, 22.0), NO_DATA)
    assert grid.transformers2w[0].tap_changer.switching == TapChangerSwitching.OnLoad
    transformer = grid.transformers3w[0]
    assert get_neutrals(transformer.winding1) == ((1.0, 11.0), NO_DATA)
    assert get_neutrals(transformer.winding2) == ((2.0, 12.0), NO_DATA)
    assert get_neutrals(transformer.winding3) == (NO_DATA, NO_DATA)
    assert get_logged(logger) == []

    empty = {name: np.nan for name in PANDA_GRID}
    check_same_grid(grid, load_pandapower(monkeypatch)[0])
    check_same_grid(grid, load_pandapower(monkeypatch, empty, {name: np.nan for name in PANDA_GENERATOR},
                                          dict(oltc=False, vector_group=None, rn_ohm=np.nan))[0])


@pytest.mark.parametrize('code', [3, 7.5, np.inf])
def test_pandapower_unit_transformer_not_found(monkeypatch: pytest.MonkeyPatch, code: float) -> None:
    """An index that is not in the table is logged, and the grid is imported."""
    grid, logger = load_pandapower(monkeypatch, gen=dict(power_station_trafo=code))
    assert grid.generators[0].unit_transformer is None
    assert [e.device_property for e in logger.entries if 'not found' in e.msg] == ['power_station_trafo']


@pytest.mark.parametrize('columns, expected, logged', [
    (dict(vector_group='Dyn5', rn_ohm=1.5, xn_ohm=22.0), (NO_DATA, (1.5, 22.0)), []),
    (dict(vector_group='Dyn', rn_ohm=0.0, xn_ohm=0.0), (NO_DATA, (0.0, 0.0)), []),
    (dict(vector_group='Dyn', xn_ohm=22.0), (NO_DATA, (0.0, 22.0)), []),  # pandapower takes the missing part as 0
    (dict(vector_group='YNyn', rn_ohm=1.5, xn_ohm=22.0), (NO_DATA, NO_DATA), ['rn_ohm, xn_ohm']),
    (dict(vector_group='YNyn', rn_hv_ohm=1.0, xn_hv_ohm=2.0, rn_lv_ohm=3.0, xn_lv_ohm=4.0),
     ((1.0, 2.0), (3.0, 4.0)), []),
    (dict(vector_group='Yzn', rn_ohm=1.5, xn_ohm=22.0), (NO_DATA, (1.5, 22.0)), []),
    (dict(vector_group='Yd', rn_hv_ohm=1.0, xn_hv_ohm=2.0), (NO_DATA, NO_DATA), ['rn_hv_ohm, xn_hv_ohm']),
    (dict(rn_ohm=1.5, xn_ohm=22.0), (NO_DATA, NO_DATA), []),  # no vector group: its winding is not known
    (dict(vector_group='Dyn', rn_ohm=-1.5, xn_ohm=22.0), (NO_DATA, NO_DATA), ['Rn_t, Xn_t']),
])
def test_pandapower_transformer_neutral(monkeypatch: pytest.MonkeyPatch, columns: Dict[str, object],
                                        expected: Tuple[Tuple[float, float], Tuple[float, float]],
                                        logged: List[str]) -> None:
    """The neutral goes to the winding that the vector group earths."""
    grid, logger = load_pandapower(monkeypatch, trafo=columns)
    assert get_neutrals(grid.transformers2w[0]) == expected
    assert get_logged(logger) == logged


def test_pandapower_values_that_cannot_be_used(monkeypatch: pytest.MonkeyPatch) -> None:
    """They are logged and left without data, and the grid is imported."""
    grid, logger = load_pandapower(monkeypatch, dict(s_sc_max_mva=-1.0, x0x_max=1.0),
                                   dict(vn_kv=np.inf, cos_phi=1.2, rdss_ohm=0.0))
    machine = grid.generators[0]
    assert (machine.Vnom, machine.Pfnom, machine.Rg) == (0.0, 0.0, 0.0)
    assert (grid.external_grids[0].Ikq_max, grid.external_grids[0].Z0Z1_max) == (0.0, 1e-20)
    assert sorted(get_logged(logger)) == ['Ikq_max', 'Pfnom', 'Vnom', 'x0x_max']


# ---------------------------------------------------------------- OpenDSS

def load_opendss(folder: Path, generator: str = '', hv: str = 'bus=source', lv: str = 'bus=low',
                 hv_conn: str = 'wye') -> Tuple[vg.MultiCircuit, Logger]:
    """
    Import an OpenDSS circuit with a transformer and a generator.

    :param folder: Folder of the file
    :param generator: More properties of the generator
    :param hv: Properties of the first winding
    :param lv: Properties of the second winding
    :param hv_conn: Connection of the first winding
    :return: Grid, logger
    """
    path: Path = folder / 'sc.dss'
    path.write_text('Clear\nNew Circuit.sc basekv=110 bus1=source\n'
                    f'New Transformer.T phases=3 windings=2 xhl=8 wdg=1 {hv} conn={hv_conn} kv=110 kva=50000 %r=0.2 '
                    f'wdg=2 {lv} conn=wye kv=20 kva=50000 %r=0.2\n'
                    f'New Generator.G bus1=low phases=3 kw=1000 kvar=100 kva=2000 {generator}\n'
                    'Set voltagebases=[110 20]\nCalcvoltagebases\n', encoding='utf-8')
    logger = Logger()
    return native_opendss_to_veragrid(str(path), logger), logger


def test_opendss_data(tmp_path: Path) -> None:
    """The voltage of the generator and the neutral of each winding whose neutral has its own node."""
    grid, logger = load_opendss(tmp_path, 'kv=20', 'bus=source.1.2.3.4 rneut=1.5 xneut=22',
                                'bus=low.1.2.3.4 rneut=3')
    assert [elm.Vnom for elm in grid.generators] == [0.0, 20.0]  # the first one is the ideal source
    assert get_neutrals(grid.transformers2w[0]) == ((1.5, 22.0), (3.0, 0.0))
    assert get_logged(logger) == []
    check_same_grid(grid, load_opendss(tmp_path)[0])


@pytest.mark.parametrize('hv, hv_conn, neutral, logged', [
    ('bus=source.1.2.3.4 rneut=0 xneut=0', 'wye', (0.0, 0.0), []),
    ('bus=source.1.2.3.4 rneut=-1 xneut=5', 'wye', NO_DATA, []),  # open neutral
    ('bus=source.1.2.3.4 xneut=5', 'wye', NO_DATA, []),  # the default of rneut is an open neutral
    ('bus=source rneut=1.5', 'wye', NO_DATA, ['rneut']),  # the neutral is at node 0, the earth
    ('bus=source.1.2.3.0 rneut=1.5', 'wye', NO_DATA, ['rneut']),
    ('bus=source.1.2.3 rneut=1.5', 'delta', NO_DATA, []),
    ('bus=source.1.2.3.4 rneut=abc', 'wye', NO_DATA, ['Rn_f, Xn_f']),
    ('bus=source.1.2.3.4 rneut=1.5 xneut=(1 0 /)', 'wye', NO_DATA, ['Rn_f, Xn_f']),
])
def test_opendss_winding_neutral(tmp_path: Path, hv: str, hv_conn: str, neutral: Tuple[float, float],
                                 logged: List[str]) -> None:
    """A neutral impedance only where it has an effect in OpenDSS."""
    grid, logger = load_opendss(tmp_path, hv=hv, hv_conn=hv_conn)
    assert get_neutrals(grid.transformers2w[0]) == (neutral, NO_DATA)
    assert get_logged(logger) == logged


# ---------------------------------------------------------------- Power Grid Model

def load_pgm(**fields: object) -> Tuple[vg.MultiCircuit, Logger]:
    """
    Import a Power Grid Model with a transformer.

    :param fields: More fields of the transformer
    :return: Grid, logger
    """
    inputs = {'node': [{'id': 0, 'u_rated': 110000}, {'id': 1, 'u_rated': 20000}],
              'transformer': [{'id': 2, 'from_node': 0, 'to_node': 1, 'from_status': 1, 'to_status': 1, 'sn': 5e7,
                               'uk': 0.12, 'pk': 1e5, 'clock': 0, **fields}]}
    logger = Logger()
    return convert_pgm_snapshot(inputs, 100.0, 50.0, logger), logger


@pytest.mark.parametrize('fields, expected, logged', [
    (dict(winding_from=1, winding_to=2, r_grounding_from=1.5, x_grounding_from=22.0, r_grounding_to=3.0,
          x_grounding_to=4.0), ((1.5, 22.0), NO_DATA), []),
    (dict(winding_from=0, winding_to=4, r_grounding_from=1.5, x_grounding_from=22.0, r_grounding_to=0.0,
          x_grounding_to=0.0), (NO_DATA, (0.0, 0.0)), []),
    (dict(winding_from=1, winding_to=1, r_grounding_from=math.nan, x_grounding_from=math.nan, r_grounding_to=None,
          x_grounding_to=None), (NO_DATA, NO_DATA), []),  # as the exporter writes them
    (dict(winding_from=1, winding_to=1, r_grounding_from='abc', x_grounding_from=1.0), (NO_DATA, NO_DATA),
     ['Rn_f, Xn_f']),
    (dict(winding_from=1, winding_to=1, r_grounding_from=1.5), (NO_DATA, NO_DATA), ['Rn_f, Xn_f']),
    (dict(winding_from=1, winding_to=1, r_grounding_to=-1.5, x_grounding_to=1.0), (NO_DATA, NO_DATA),
     ['Rn_t, Xn_t']),
])
def test_pgm_neutral(fields: Dict[str, object], expected: Tuple[Tuple[float, float], Tuple[float, float]],
                     logged: List[str]) -> None:
    """The neutral of the windings with their neutral out."""
    grid, logger = load_pgm(**fields)
    assert get_neutrals(grid.transformers2w[0]) == expected
    assert get_logged(logger) == logged
    check_same_grid(grid, load_pgm()[0])


# ---------------------------------------------------------------- PSS/E sequence files

def load_psse(*sequences: str) -> Tuple[vg.MultiCircuit, Logger]:
    """
    Import a RAW case, with a machine of 50 MVA at 230 kV and a transformer, and its sequence files.

    :param sequences: Text of each sequence file
    :return: Grid, logger
    """
    case = PsseCircuit()
    case.REV, case.SBASE, case.BASFRQ = 35, 100, 60
    for number in (1, 2):
        bus = RawBusV35()
        bus.I, bus.NAME, bus.BASKV, bus.AREA, bus.ZONE = number, f'B{number}', 230, 1, 1
        bus.IDE = 3 if number == 1 else 1
        case.buses.append(bus)
    machine = RawGeneratorV35()
    machine.I, machine.ID, machine.MBASE, machine.ZR, machine.ZX, machine.STAT = 1, '01', 50, .01, .2, 1
    machine.PG, machine.QG, machine.QT, machine.QB, machine.PT, machine.PB = 20, 5, 30, -20, 80, 0
    case.generators.append(machine)
    transformer = RawTransformerV35()
    transformer.I, transformer.J, transformer.K, transformer.CKT, transformer.windings = 1, 2, 0, 'T', 2
    transformer.R1_2, transformer.X1_2, transformer.SBASE1_2 = .01, .1, 50
    transformer.NOMV1 = transformer.NOMV2 = 230
    case.transformers.append(transformer)
    for text in sequences:
        assert case.add_auxiliary(parse_seq(text, version=35))
    logger = Logger()
    return psse_to_veragrid(case, logger=logger), logger


def machine_text(neutral: str = '', r_positive: str = '.03', zero: str = '.03,.22', change: int = 0) -> str:
    """
    Sequence file with a machine.

    :param neutral: Unit code, resistance and reactance of the neutral
    :param r_positive: Positive-sequence resistance
    :param zero: Zero-sequence impedance
    :param change: 0 replaces the previous data and 1 updates them
    :return: Text
    """
    return f'{change},35\n0\n1,01,{r_positive},.2,,,.02,.21,{zero}' + (f',{neutral}' if neutral else '') + '\nQ'


@pytest.mark.parametrize('files, rg, neutral, logged', [
    ([machine_text('1,0,0')], .03 * 230 ** 2 / 50, (0.0, 0.0), []),
    ([machine_text('1,0,0', r_positive='0')], 0.0, (0.0, 0.0), []),
    ([machine_text()], .03 * 230 ** 2 / 50, NO_DATA, []),
    ([machine_text('1,0,0', r_positive='')], 1e-20, (0.0, 0.0), []),
    ([machine_text('1,.04,.05')], .03 * 230 ** 2 / 50, NO_DATA, ['Rn, Xn']),
    ([machine_text('1,0,0', zero='0,0')], .03 * 230 ** 2 / 50, NO_DATA, []),  # no path to earth
    ([machine_text('1,0,0'), machine_text('1,.04,.05', r_positive='', change=1)], .03 * 230 ** 2 / 50, NO_DATA,
     ['Rn, Xn']),
    ([machine_text('1,0,0'), '1,35\n0\n1,01,.05\nQ'], .05 * 230 ** 2 / 50, (0.0, 0.0), []),
    ([machine_text('1,0,0'), '0,35\n0\nQ'], 1e-20, NO_DATA, []),  # the second file replaces the first
])
def test_psse_machine(files: List[str], rg: float, neutral: Tuple[float, float], logged: List[str]) -> None:
    """The resistance in Ohm, and the neutral only when it adds nothing to R0 and X0."""
    grid, logger = load_psse(*files)
    machine = grid.generators[0]
    assert machine.Rg == pytest.approx(rg, rel=1e-14, abs=0.0)
    assert (machine.Rn, machine.Xn) == neutral
    assert get_logged(logger) == logged
    assert (machine.Vnom, machine.Pfnom, machine.Xdpp) == (0.0, 0.0, 1e-20)


@pytest.mark.parametrize('code, grounding, expected', [
    (1, '0,0,.03,.2,0,0,0,0,0,0', ((0.0, 0.0), (0.0, 0.0))),
    (2, '0,0,.03,.2,0,0,0,0,0,0', ((0.0, 0.0), NO_DATA)),
    (14, '0,0,.03,.2,0,0,0,0,0,0', (NO_DATA, NO_DATA)),
    (1, ',,.03,.2', (NO_DATA, NO_DATA)),
    (1, '.1,.2,.03,.2,0,0,0,0,0,0', (NO_DATA, NO_DATA)),  # the importer does not apply the record
])
def test_psse_transformer(code: int, grounding: str,
                          expected: Tuple[Tuple[float, float], Tuple[float, float]]) -> None:
    """The explicit solid earth of the windings that the connection code earths."""
    grid, _ = load_psse('0,35\n' + '0\n' * 5 + f'1,2,0,T,2,1,{code},{grounding}\nQ')
    assert get_neutrals(grid.transformers2w[0]) == expected


def test_psse_changes_nothing_else() -> None:
    """With and without the explicit solid earth the grid is the same."""
    grid = load_psse(machine_text('1,0,0'))[0]
    grid_without = load_psse(machine_text())[0]
    grid_without.generators[0].Rg = 1e-20  # its source is r_positive, which the importer reads
    check_same_grid(grid, grid_without)
