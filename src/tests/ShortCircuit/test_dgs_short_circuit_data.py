# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
"""
IEC 60909 data of machines and transformers read from DGS files: each datum with its value, files without them, 0 told
apart from missing, neutrals that are not earthed, values that cannot be used, and results that do not change.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest

import VeraGridEngine.api as vg
from VeraGridEngine.basic_structures import Logger
from VeraGridEngine.IO.dgs.dgs_to_veragrid import dgs_to_circuit
from VeraGridEngine.enumerations import (FaultType, MethodShortCircuit, PhasesShortCircuit, TapChangerSwitching,
                                         WindingType)

Tables = Dict[str, List[Dict[str, object]]]

NO_DATA: Tuple[float, float] = (1e-20, 1e-20)

# data that no method reads today, by table: a file without them gives the same results
NEW_FIELDS: Dict[str, Tuple[str, ...]] = {
    'TypSym': ('cosn', 'xdsss'),
    'TypTr2': ('oltc',),
    'TypTr3': ('oltc_h', 'oltc_m', 'oltc_l'),
    'TypTr4': ('oltc_h0', 'oltc_l1', 'oltc_l2', 'oltc_l3'),
    'ElmTr2': ('re0tr_h', 'xe0tr_h', 're0tr_l', 'xe0tr_l'),
    'ElmTr3': ('re0h', 'xe0h', 're0m', 'xe0m', 're0l', 'xe0l'),
    'ElmTr4': ('re0hv0', 'xe0hv0', 're0lv1', 'xe0lv1', 're0lv2', 'xe0lv2', 're0lv3', 'xe0lv3'),
}

TEXT_FIELDS: Tuple[str, ...] = ('loc_name', 'av_mode', 'mode_inp', 'cPhInfo', 'tr2cn_h', 'tr2cn_l', 'tr3cn_h', 'tr3cn_m', 'tr3cn_l',
                                'trcon_h0', 'trcon_l1', 'trcon_l2', 'trcon_l3')
REFERENCE_FIELDS: Tuple[str, ...] = ('fold_id', 'typ_id', 'obj_id', 'bush0', 'busl1', 'busl2', 'busl3', 'bus1n',
                                     'bushvn')


def make_tables() -> Tables:
    """
    A machine at 10 kV feeds 110 kV through a YNyn transformer, whose HV side hangs also from a three-winding YNynd and
    a four-winding YNynynyn. Every new datum has a different value.

    :return: Rows of each DGS table
    """
    # name, kV
    terminals = [(1, 'HV', 110.0), (2, 'GEN', 10.0), (3, 'M3', 33.0), (4, 'L3', 6.0), (5, 'L41', 30.0),
                 (6, 'L42', 20.0), (7, 'L43', 15.0)]

    # cubicle, terminal, element, side of the element
    cubicles = [(20, 2, 10, 0), (21, 1, 11, 0), (22, 2, 11, 1), (23, 1, 12, 0), (24, 3, 12, 1), (25, 4, 12, 2),
                (26, 1, 13, 0), (27, 5, 13, 1), (28, 6, 13, 2), (29, 7, 13, 3), (40, 3, 14, 0)]

    return {
        'ElmTerm': [dict(FID=i, loc_name=name, uknom=kv, outserv=0) for i, name, kv in terminals],
        'StaCubic': [dict(FID=i, loc_name=f'Cub{i}', fold_id=term, obj_bus=side, obj_id=elm,
                          cPhInfo='abc')
                     for i, term, elm, side in cubicles],
        'TypSym': [dict(FID=30, loc_name='TG', sgn=50.0, ugn=10.5, cosn=0.85, xdsss=0.17, rstr=0.004, xstr=0.17,
                        nslty=2, r0sy=0.01, x0sy=0.08, r2sy=0.01, x2sy=0.17)],
        'ElmSym': [dict(FID=10, loc_name='G1', typ_id=30, pgini=10.0, qgini=2.0, cosgini=0.9, usetp=1.0, outserv=0,
                        av_mode='constv', ip_ctrl=1, iqtype=0, q_min=-1.0, q_max=1.0, Pmin_uc=0.0, Pmax_uc=50.0,
                        cgnd=0, iintgnd=0, resy=0.0, xesy=0.0)],
        'ElmLod': [dict(FID=14, loc_name='D1', mode_inp='PQ', plini=10.0, qlini=3.0, scale0=1.0, outserv=0)],
        'TypTr2': [dict(FID=31, loc_name='TT2', strn=60.0, utrn_h=110.0, utrn_l=10.0, uktr=12.0, pcutr=200.0,
                        uk0tr=10.0, ur0tr=0.5, tr2cn_h='YN', tr2cn_l='YN', nt2ag=0, nt2ph=3, itapch=1, dutap=1.25,
                        nntap0=0, ntpmn=-8, ntpmx=8, tap_side=0, phitr=0.0, oltc=1)],
        'ElmTr2': [dict(FID=11, loc_name='T2', typ_id=31, outserv=0, nntap=0, ntnum=1, ratfac=1.0, cgnd_h=0, cgnd_l=0,
                        re0tr_h=1.5, xe0tr_h=22.0, re0tr_l=0.25, xe0tr_l=0.75)],
        'TypTr3': [dict(FID=32, loc_name='TT3', strn3_h=40.0, strn3_m=40.0, strn3_l=40.0, utrn3_h=110.0,
                        utrn3_m=33.0, utrn3_l=6.0, uktr3_h=10.0, uktr3_m=6.0, uktr3_l=14.0, pcut3_h=100.0,
                        pcut3_m=80.0, pcut3_l=90.0, uk0hm=10.0, uk0ml=6.0, uk0hl=14.0, ur0hm=0.2, ur0ml=0.2,
                        ur0hl=0.2, tr3cn_h='YN', tr3cn_m='YN', tr3cn_l='D', n3tmn_h=-4, n3tmx_h=4, n3tp0_h=0,
                        du3tp_h=1.0, n3tmn_m=-2, n3tmx_m=2, n3tp0_m=0, du3tp_m=2.5, n3tmn_l=0, n3tmx_l=0, n3tp0_l=0,
                        du3tp_l=0.0, oltc_h=1, oltc_m=0, oltc_l=1)],
        'ElmTr3': [dict(FID=12, loc_name='T3', typ_id=32, outserv=0, n3tap_h=0, n3tap_m=0, n3tap_l=0, i_auto_hl=0,
                        re0h=2.5, xe0h=31.0, re0m=3.5, xe0m=32.0, re0l=4.5, xe0l=33.0)],
        'TypTr4': [dict(FID=33, loc_name='TT4', inputData=1, un_h0=110.0, un_l1=30.0, un_l2=20.0, un_l3=15.0,
                        sn_h0=40.0, sn_l1=40.0, sn_l2=40.0, sn_l3=40.0, uk_h0=5.0, uk_l1=6.0, uk_l2=7.0, uk_l3=8.0,
                        pcu_h0=50.0, pcu_l1=50.0, pcu_l2=50.0, pcu_l3=50.0, trcon_h0='YN', trcon_l1='YN',
                        trcon_l2='YN', trcon_l3='YN', ntapmin_h0=-2, ntapmax_h0=2, dutap_h0=1.0, ntapmin_l1=-2,
                        ntapmax_l1=2, dutap_l1=1.0, ntapmin_l2=-2, ntapmax_l2=2, dutap_l2=1.0, oltc_h0=1, oltc_l1=0,
                        oltc_l2=1, oltc_l3=1)],
        'ElmTr4': [dict(FID=13, loc_name='T4', typ_id=33, outserv=0, bush0=26, busl1=27, busl2=28, busl3=29,
                        re0hv0=5.5, xe0hv0=41.0, re0lv1=6.5, xe0lv1=42.0, re0lv2=7.5, xe0lv2=43.0, re0lv3=8.5,
                        xe0lv3=44.0, cgnd_hv0=0, cgnd_lv1=0, cgnd_lv2=0, cgnd_lv3=0)],
    }


def without(tables: Tables, fields: Dict[str, Tuple[str, ...]]) -> Tables:
    """
    Take columns out of the tables.

    :param tables: Rows of each table
    :param fields: Columns to remove from each table
    :return: New tables
    """
    return {table: [{k: v for k, v in row.items() if k not in fields.get(table, ())} for row in rows]
            for table, rows in tables.items()}


def column(name: str) -> str:
    """
    Header of a column.

    :param name: DGS field
    :return: Name with its DGS type
    """
    if name == 'FID':
        return 'FID(a:40)'
    elif name in TEXT_FIELDS:
        return name + '(a:40)'
    elif name in REFERENCE_FIELDS:
        return name + '(p)'
    else:
        return name + '(r)'


def load(tables: Tables, folder: Path) -> Tuple[vg.MultiCircuit, Logger]:
    """
    Write the tables to a DGS file and import it.

    :param tables: Rows of each table
    :param folder: Folder of the file
    :return: Grid, logger
    """
    lines: List[str] = ['$$General;FID(a:40);Descr(a:40);Val(a:255)', '  999;Version;7.0']
    for table, rows in tables.items():
        names: List[str] = list(rows[0].keys())
        lines.append('$$' + ';'.join([table] + [column(name) for name in names]))
        lines += ['  ' + ';'.join(str(row[name]) for name in names) for row in rows]
    file_name = folder / 'grid.dgs'
    file_name.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    logger = Logger()
    return dgs_to_circuit(str(file_name), logger_=logger), logger


def get_logged(logger: Logger) -> List[str]:
    """
    Properties named by the short-circuit warnings.

    :param logger: Logger
    :return: List of property names
    """
    return [e.device_property for e in logger.entries
            if 'Short-circuit datum' in e.msg or 'Neutral impedance' in e.msg]


def get_neutrals(grid: vg.MultiCircuit) -> List[Tuple[float, float]]:
    """
    Neutral of each transformer side: both of T2, the three windings of T3 and the four of T4.

    :param grid: MultiCircuit
    :return: List of (Rn, Xn)
    """
    t2 = grid.transformers2w[0]
    windings = [grid.transformers3w[0].winding1, grid.transformers3w[0].winding2, grid.transformers3w[0].winding3]
    windings += list(grid.transformers_nw[0].windings)
    return [(t2.Rn_f, t2.Xn_f), (t2.Rn_t, t2.Xn_t)] + [(w.Rn_f, w.Xn_f) for w in windings]


def get_switchings(grid: vg.MultiCircuit) -> List[TapChangerSwitching]:
    """
    Switching of each tap changer: T2, the three windings of T3 and the four of T4.

    :param grid: MultiCircuit
    :return: List of TapChangerSwitching
    """
    t3 = grid.transformers3w[0]
    elements = [grid.transformers2w[0], t3.winding1, t3.winding2, t3.winding3] + list(grid.transformers_nw[0].windings)
    return [elm.tap_changer.switching for elm in elements]


def test_every_datum_arrives(tmp_path: Path) -> None:
    """Each datum gets its own value, in its units and on its side."""
    grid, logger = load(make_tables(), tmp_path)
    machine = grid.generators[0]

    assert get_logged(logger) == []
    assert (machine.Vnom, machine.Pfnom, machine.Xdpp) == (10.5, 0.85, 0.17)
    assert machine.Rg == pytest.approx(0.004 * 10.5 ** 2 / 50.0)  # Ohm
    assert (machine.Rn, machine.Xn) == (0.0, 0.0)  # solid earth
    assert machine.Vreg_range == 0.0 and machine.unit_transformer is None

    # the delta of T3 has no neutral, whatever the file says
    assert get_neutrals(grid) == [(1.5, 22.0), (0.25, 0.75), (2.5, 31.0), (3.5, 32.0), NO_DATA,
                                  (5.5, 41.0), (6.5, 42.0), (7.5, 43.0), (8.5, 44.0)]

    # the last windings of T3 and T4 have no tap changer
    on, off, unknown = TapChangerSwitching.OnLoad, TapChangerSwitching.OffLoad, TapChangerSwitching.Unknown
    assert get_switchings(grid) == [on, on, off, unknown, on, off, on, unknown]
    assert grid.transformer_types[0].tc_switching == on


def test_file_without_the_data(tmp_path: Path) -> None:
    """A file without the columns leaves "no data" everywhere and logs nothing about them."""
    fields = dict(NEW_FIELDS, TypSym=('cosn', 'xdsss', 'rstr', 'ugn'), ElmSym=('resy', 'xesy'))
    grid, logger = load(without(make_tables(), fields), tmp_path)
    machine = grid.generators[0]

    assert get_logged(logger) == []
    assert (machine.Vnom, machine.Pfnom, machine.Xdpp, machine.Rg) == (0.0, 0.0, 1e-20, 1e-20)
    assert (machine.Rn, machine.Xn) == NO_DATA
    assert get_neutrals(grid) == [NO_DATA] * 9
    assert set(get_switchings(grid)) == {TapChangerSwitching.Unknown}


@pytest.mark.parametrize('text, expected', [(0.0, 0.0), ('', 1e-20), ('*', 1e-20)])
def test_zero_resistance_is_not_a_missing_one(tmp_path: Path, text: object, expected: float) -> None:
    """A stator resistance of 0 is a value; an empty cell is not."""
    tables = make_tables()
    tables['TypSym'][0]['rstr'] = text
    grid, _ = load(tables, tmp_path)
    assert grid.generators[0].Rg == expected


@pytest.mark.parametrize('table', ['ElmTr2', 'ElmTr3', 'ElmTr4'])
def test_solid_earth_is_not_a_missing_neutral(tmp_path: Path, table: str) -> None:
    """Zero in both values is a solid earth in transformers of two, three and four windings."""
    tables = make_tables()
    tables[table][0].update({name: 0.0 for name in NEW_FIELDS[table]})
    grid, _ = load(tables, tmp_path)
    neutrals = {'ElmTr2': get_neutrals(grid)[:2], 'ElmTr3': get_neutrals(grid)[2:4],
                'ElmTr4': get_neutrals(grid)[5:]}[table]
    assert set(neutrals) == {(0.0, 0.0)}


def test_hv_at_the_to_side(tmp_path: Path) -> None:
    """The neutrals of the HV and LV sides follow their bus, and so does the connection."""
    tables = make_tables()
    tables['TypTr2'][0]['tr2cn_l'] = 'D'
    grid, _ = load(tables, tmp_path)
    t2 = grid.transformers2w[0]
    assert t2.bus_from.Vnom == 110.0
    assert (t2.conn_f, t2.Rn_f, t2.Xn_f) == (WindingType.GroundedStar, 1.5, 22.0)
    assert (t2.conn_t, t2.Rn_t, t2.Xn_t) == (WindingType.Delta, 1e-20, 1e-20)

    tables['StaCubic'][1]['obj_bus'], tables['StaCubic'][2]['obj_bus'] = 1, 0
    grid, _ = load(tables, tmp_path)
    t2 = grid.transformers2w[0]
    assert t2.bus_from.Vnom == 10.0
    assert (t2.conn_t, t2.Rn_t, t2.Xn_t) == (WindingType.GroundedStar, 1.5, 22.0)
    assert (t2.conn_f, t2.Rn_f, t2.Xn_f) == (WindingType.Delta, 1e-20, 1e-20)


@pytest.mark.parametrize('table, changes, lost', [
    ('ElmTr2', dict(cgnd_h=1), [0]),
    ('ElmTr2', dict(ignd_l=2), [1]),
    ('ElmTr2', dict(iintgnd=2), [0, 1]),
    ('ElmTr2', dict(bushvn=1), [0]),
    ('ElmTr2', dict(i_auto=1), [0, 1]),
    ('TypTr2', dict(tr2cn_h='Y'), [0]),
    ('ElmTr3', dict(cgnd_h=1), [2]),
    ('ElmTr3', dict(ignd_m=1), [3]),
    ('ElmTr3', dict(i_auto_hl=1), [2, 3]),
    ('TypTr3', dict(tr3cn_m='Y'), [3]),
    ('ElmTr4', dict(cgnd_hv0=1), [5]),
    ('ElmTr4', dict(ignd_lv2=2), [7]),
    ('TypTr4', dict(trcon_l3='D'), [8]),
    ('TypTr4', dict(i_auto=1), [5, 6, 7, 8]),
])
def test_neutral_without_an_internal_earthing(tmp_path: Path, table: str, changes: Dict[str, object],
                                              lost: List[int]) -> None:
    """A neutral not connected, at a terminal or shared keeps "no data"; the other windings keep theirs."""
    expected, _ = load(make_tables(), tmp_path)
    tables = make_tables()
    tables[table][0].update(changes)
    grid, _ = load(tables, tmp_path)
    assert get_neutrals(grid) == [NO_DATA if i in lost else value for i, value in enumerate(get_neutrals(expected))]


@pytest.mark.parametrize('changes', [dict(cgnd=1), dict(iintgnd=2), dict(bus1n=1)])
def test_machine_without_an_internal_earthing(tmp_path: Path, changes: Dict[str, object]) -> None:
    """A machine star point not connected or at a terminal keeps "no data"."""
    tables = make_tables()
    tables['ElmSym'][0].update(changes)
    grid, _ = load(tables, tmp_path)
    assert (grid.generators[0].Rn, grid.generators[0].Xn) == NO_DATA


def test_machine_neutral_impedance_stays_in_the_total(tmp_path: Path) -> None:
    """R0 and X0 include 3·Zn as before, so Rn and Xn keep "no data" and the log says so."""
    solid, _ = load(make_tables(), tmp_path)
    tables = make_tables()
    tables['ElmSym'][0].update(resy=2.0, xesy=0.5)
    grid, logger = load(tables, tmp_path)
    machine = grid.generators[0]

    assert machine.R0 - solid.generators[0].R0 == pytest.approx(3.0 * 2.0 * 100.0 / 10.0 ** 2)
    assert machine.X0 - solid.generators[0].X0 == pytest.approx(3.0 * 0.5 * 100.0 / 10.0 ** 2)
    assert (machine.Rn, machine.Xn) == NO_DATA
    assert get_logged(logger) == ['Rn, Xn']


def test_machine_neutral_impedance_without_zero_sequence(tmp_path: Path) -> None:
    """Without r0sy and x0sy nothing is added to R0 and X0, so Rn and Xn take the neutral."""
    tables = without(make_tables(), {'TypSym': ('r0sy', 'x0sy')})
    solid, _ = load(tables, tmp_path)
    tables['ElmSym'][0].update(resy=2.0, xesy=0.5)
    grid, logger = load(tables, tmp_path)
    machine = grid.generators[0]
    assert (machine.Rn, machine.Xn) == (2.0, 0.5)
    assert (machine.R0, machine.X0) == (solid.generators[0].R0, solid.generators[0].X0)
    assert get_logged(logger) == []


@pytest.mark.parametrize('table, field, value, logged', [
    ('TypSym', 'cosn', 1.2, 'Pfnom'),
    ('TypSym', 'xdsss', -0.1, 'Xdpp'),
    ('TypSym', 'xdsss', 'inf', 'Xdpp'),
    ('TypSym', 'xdsss', 'nan', 'Xdpp'),
    ('TypSym', 'xdsss', 'abc', 'xdsss'),
    ('TypSym', 'rstr', 'abc', 'rstr'),
    ('ElmTr2', 're0tr_h', 'inf', 'Rn_f, Xn_f'),
    ('ElmTr2', 're0tr_h', -1.0, 'Rn_f, Xn_f'),
    ('ElmTr2', 'xe0tr_l', '', 'Rn_t, Xn_t'),
    ('ElmTr3', 'xe0m', '', 'Rn_f, Xn_f'),
    ('ElmTr4', 're0lv3', 'nan', 'Rn_f, Xn_f'),
    ('ElmTr3', 're0h', 'abc', 're0h'),
    ('TypTr2', 'oltc', 'abc', 'oltc'),
    ('TypTr4', 'oltc_l2', 'abc', 'oltc_l2'),
])
def test_value_that_cannot_be_used(tmp_path: Path, table: str, field: str, value: object, logged: str) -> None:
    """It is logged and left as "no data"; the rest of the file is imported as always."""
    tables = make_tables()
    tables[table][0][field] = value
    grid, logger = load(tables, tmp_path)
    expected, _ = load(make_tables(), tmp_path)

    assert logged in get_logged(logger)
    assert [len(grid.generators), len(grid.transformers2w), len(grid.transformers3w), len(grid.transformers_nw)] == [1] * 4

    def get_all(circuit: vg.MultiCircuit) -> List[object]:
        machine = circuit.generators[0]
        return ([machine.Vnom, machine.Pfnom, machine.Xdpp, machine.Rg, (machine.Rn, machine.Xn)]
                + get_neutrals(circuit) + get_switchings(circuit))

    no_data = [0.0, 0.0, 1e-20, 1e-20, NO_DATA] + [NO_DATA] * 9 + [TapChangerSwitching.Unknown] * 8
    different = [i for i, (a, b) in enumerate(zip(get_all(grid), get_all(expected))) if a != b]
    assert len(different) == 1
    assert get_all(grid)[different[0]] == no_data[different[0]]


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


def test_the_data_change_no_result(tmp_path: Path) -> None:
    """Power flow and short circuit are the same, bit by bit, with and without the data in the file."""
    tables = make_tables()
    # the importer sets no zero sequence impedance in T4, and the three-phase power flow needs it
    del tables['ElmTr4'], tables['TypTr4']
    tables['StaCubic'] = [row for row in tables['StaCubic'] if row['obj_id'] != 13]
    tables['ElmTerm'] = tables['ElmTerm'][:4]
    full, _ = load(tables, tmp_path)
    empty, _ = load(without(tables, NEW_FIELDS), tmp_path)
    before, after = compute(empty), compute(full)

    assert before.keys() == after.keys()
    for name, values in before.items():
        np.testing.assert_array_equal(after[name], values, err_msg=name)
