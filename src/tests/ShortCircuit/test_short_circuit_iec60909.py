# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
"""
Maximum three-phase initial short-circuit current of IEC 60909-0:2016 against hand calculations.

The hand calculations are in ohms: I"k = c·Un / (√3·Zk), Formula (33), with Zk at the faulted bus.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pytest

import VeraGridEngine.api as vg
from VeraGridEngine.Simulations.ShortCircuitStudies.NumericalMethods.short_circuit_iec60909 import get_voltage_factor
from VeraGridEngine.Compilers.circuit_to_data import compile_numerical_circuit_at
from VeraGridEngine.Devices.Branches.tap_changer import TapChanger
from VeraGridEngine.enumerations import (BranchImpedanceMode, ExternalGridMode, FaultType, Iec60909Case, LogSeverity,
                                         MethodShortCircuit, PhasesShortCircuit, TapChangerTypes)

SBASE: float = 100.0


def add_iec_fault(grid: vg.MultiCircuit, bus: vg.Bus, **kwargs) -> vg.ShortCircuitEvent:
    """Add an IEC 60909 event at a bus, three-phase unless stated otherwise."""
    event = vg.ShortCircuitEvent(device=bus, name='SC ' + bus.name, method=MethodShortCircuit.iec60909, **kwargs)
    grid.add_short_circuit_event(event)
    return event


def run(grid: vg.MultiCircuit,
        options: vg.ShortCircuitOptions | None = None,
        pf_options: vg.PowerFlowOptions | None = None) -> vg.ShortCircuitDriver:
    """Run the driver without any power flow."""
    driver = vg.ShortCircuitDriver(grid=grid,
                                   options=vg.ShortCircuitOptions() if options is None else options,
                                   pf_options=pf_options,
                                   pf_results=None,
                                   pf_results3ph=None)
    driver.run()
    return driver


def messages(driver: vg.ShortCircuitDriver, severity: LogSeverity) -> List[str]:
    """Messages of the logger with a given severity."""
    return [entry.msg for entry in driver.logger.entries if entry.severity == severity]


def assert_current(driver: vg.ShortCircuitDriver, bus: int, event: int, un: float, zk: complex) -> None:
    """Check I"k and S"k of one event against the short-circuit impedance in ohms."""
    ik: float = 1.10 * un / (np.sqrt(3.0) * abs(zk))
    assert driver.results.fault_solved[event] == 1, str(driver.logger)
    assert abs(driver.results.ICurrent[bus, event]) == pytest.approx(ik, rel=1e-6)
    assert abs(driver.results.SCpower[bus, event]) == pytest.approx(np.sqrt(3.0) * un * ik, rel=1e-6)
    assert np.count_nonzero(driver.results.ICurrent[:, event]) == 1


def assert_not_computed(driver: vg.ShortCircuitDriver, event: int, reason: str) -> None:
    """Check that an event has no result and that its reason is in the logger."""
    assert driver.results.fault_solved[event] == 0
    assert not np.any(driver.results.ICurrent[:, event])
    assert not np.any(driver.results.SCpower[:, event])
    assert any(reason in msg for msg in messages(driver, LogSeverity.Error)), str(driver.logger)


def radial_grid(**line_kwargs) -> vg.MultiCircuit:
    """A generator of 0.01 + j0.2 ohm and a line of 0.01 + j0.1 ohm at 10 kV (1 p.u. = 1 ohm)."""
    grid = vg.MultiCircuit(Sbase=SBASE)
    source = grid.add_bus(vg.Bus(name='Source', Vnom=10.0, is_slack=True))
    target = grid.add_bus(vg.Bus(name='Target', Vnom=10.0))
    grid.add_generator(source, vg.Generator(name='G', r1=0.01, x1=0.2))
    grid.add_line(vg.Line(bus_from=source, bus_to=target, name='L', r=0.01, x=0.1, **line_kwargs))
    return grid


def test_generator_and_line() -> None:
    """Zk = ZG + ZL, without a power flow nor power flow options."""
    grid = radial_grid()
    for bus in grid.buses:
        add_iec_fault(grid, bus)
    driver = run(grid)

    assert_current(driver, bus=0, event=0, un=10.0, zk=0.01 + 0.2j)
    assert_current(driver, bus=1, event=1, un=10.0, zk=0.02 + 0.3j)
    assert not driver.logger.has_errors()

    # the angle is that of the current of an equivalent source at 0 degrees
    assert np.angle(driver.results.ICurrent[1, 1]) == pytest.approx(-np.angle(0.02 + 0.3j), abs=1e-6)
    assert driver.pf_options is None


@pytest.mark.parametrize('hv,lv', [(110.0, 20.0), (115.0, 21.0)])
@pytest.mark.parametrize('vector_group', [0, 5])
def test_transformer(hv: float, lv: float, vector_group: int) -> None:
    """
    Generators on both sides of a transformer, whose rated voltages may differ from those of the buses.

    Impedances are transferred with the rated transformation ratio, 5.2: "The impedances of the equipment in
    superimposed or subordinated networks are to be divided or multiplied by the square of the rated
    transformation ratio tr."
    """
    grid = vg.MultiCircuit(Sbase=SBASE)
    bus_hv = grid.add_bus(vg.Bus(name='HV', Vnom=110.0, is_slack=True))
    bus_lv = grid.add_bus(vg.Bus(name='LV', Vnom=20.0))
    grid.add_generator(bus_hv, vg.Generator(name='G1', r1=0.01, x1=0.1))
    grid.add_generator(bus_lv, vg.Generator(name='G2', r1=0.02, x1=0.9))
    transformer = vg.Transformer2W(bus_from=bus_hv, bus_to=bus_lv, name='T', HV=hv, LV=lv,
                                   nominal_power=50.0, r=0.005, x=0.12)
    transformer.vector_group_number = vector_group
    grid.add_transformer2w(transformer)
    add_iec_fault(grid, bus_hv)
    add_iec_fault(grid, bus_lv)
    driver = run(grid)

    z_g1 = (0.01 + 0.1j) * 110.0 ** 2 / SBASE
    z_g2 = (0.02 + 0.9j) * 20.0 ** 2 / SBASE
    z_t_lv = (0.005 + 0.12j) * lv ** 2 / SBASE
    tr = hv / lv

    path_lv = z_g1 / tr ** 2 + z_t_lv
    path_hv = (z_g2 + z_t_lv) * tr ** 2
    assert_current(driver, bus=0, event=0, un=110.0, zk=z_g1 * path_hv / (z_g1 + path_hv))
    assert_current(driver, bus=1, event=1, un=20.0, zk=z_g2 * path_lv / (z_g2 + path_lv))


def test_mesh_with_two_sources() -> None:
    """Two generators and a triangle of lines, reduced by hand with a delta-star transformation."""
    grid = vg.MultiCircuit(Sbase=SBASE)
    a = grid.add_bus(vg.Bus(name='A', Vnom=10.0, is_slack=True))
    b = grid.add_bus(vg.Bus(name='B', Vnom=10.0))
    f = grid.add_bus(vg.Bus(name='F', Vnom=10.0))
    z_ga, z_gb = 0.01 + 0.2j, 0.03 + 0.4j
    z_ab, z_af, z_bf = 0.02 + 0.1j, 0.05 + 0.3j, 0.01 + 0.2j
    grid.add_generator(a, vg.Generator(name='GA', r1=z_ga.real, x1=z_ga.imag))
    grid.add_battery(b, vg.Battery(name='GB', r1=z_gb.real, x1=z_gb.imag))
    for bus_from, bus_to, z in ((a, b, z_ab), (a, f, z_af), (b, f, z_bf)):
        grid.add_line(vg.Line(bus_from=bus_from, bus_to=bus_to, r=z.real, x=z.imag))
    add_iec_fault(grid, f)
    driver = run(grid)

    total = z_ab + z_af + z_bf
    path_a = z_ga + z_ab * z_af / total
    path_b = z_gb + z_ab * z_bf / total
    assert_current(driver, bus=2, event=0, un=10.0, zk=z_af * z_bf / total + path_a * path_b / (path_a + path_b))


def test_loads_shunts_and_taps_do_not_count() -> None:
    """5.2 c), e), f) and g): taps in main position, no loads, line capacitances nor magnetising admittances."""
    grid = radial_grid(b=0.5)
    target = grid.buses[1]
    low = grid.add_bus(vg.Bus(name='Low', Vnom=10.0))
    grid.add_transformer2w(vg.Transformer2W(bus_from=target, bus_to=low, HV=10.0, LV=10.0, nominal_power=50.0,
                                            r=0.0, x=0.1, g=0.01, b=-0.05, tap_module=1.1, tap_phase=0.2))
    grid.add_load(target, vg.Load(P=20.0, Q=10.0, G=5.0, B=3.0, Ir=2.0, Ii=1.0))
    grid.add_shunt(low, vg.Shunt(G=2.0, B=30.0))
    add_iec_fault(grid, low)
    driver = run(grid)

    assert_current(driver, bus=2, event=0, un=10.0, zk=0.02 + 0.4j)


def test_synchronous_compensator_is_a_source() -> None:
    """A synchronous compensator is a source of r1 + j·x1, as in the sequences method."""
    grid = radial_grid()
    grid.generators.clear()
    compensator = vg.SynchronousCompensator()
    compensator.R1, compensator.X1 = 0.02, 0.5
    grid.add_synchronous_compensator(grid.buses[0], compensator)
    add_iec_fault(grid, grid.buses[1])
    assert_current(run(grid), bus=1, event=0, un=10.0, zk=0.03 + 0.6j)


@pytest.mark.parametrize('v_nom,c_max,c_min', [
    (0.0, None, None), (0.099, None, None), (0.1, 1.10, 0.90), (0.4, 1.10, 0.90), (1.0, 1.10, 0.90),
    (1.001, 1.10, 1.00), (230.0, 1.10, 1.00), (231.0, 1.10, 1.00), (420.0, 1.10, 1.00), (500.0, 1.10, 1.00),
])
def test_voltage_factor(v_nom: float, c_max: float | None, c_min: float | None) -> None:
    """Table 1 at its limits, and the interpretation used where it defines no factor."""
    assert get_voltage_factor(v_nom, Iec60909Case.max) == c_max
    assert get_voltage_factor(v_nom, Iec60909Case.min) == c_min


@pytest.mark.parametrize('v_nom,warned', [(400.0, False), (500.0, True)])
def test_above_420_kv_is_warned(v_nom: float, warned: bool) -> None:
    """The factor the standard does not define is used with a warning."""
    grid = vg.MultiCircuit(Sbase=SBASE)
    bus = grid.add_bus(vg.Bus(name='B', Vnom=v_nom, is_slack=True))
    grid.add_generator(bus, vg.Generator(name='G', r1=0.0, x1=0.1))
    add_iec_fault(grid, bus)
    driver = run(grid)

    assert_current(driver, bus=0, event=0, un=v_nom, zk=0.1j * v_nom ** 2 / SBASE)
    assert any('420 kV' in msg for msg in messages(driver, LogSeverity.Warning)) == warned


@pytest.mark.parametrize('ignored', [False, True])
def test_single_bus_island(ignored: bool) -> None:
    """A single bus with a generator has a current, unless the options ignore such islands."""
    grid = radial_grid()
    alone = grid.add_bus(vg.Bus(name='Alone', Vnom=10.0))
    grid.add_generator(alone, vg.Generator(name='G2', r1=0.0, x1=0.5))
    add_iec_fault(grid, alone)
    driver = run(grid, pf_options=vg.PowerFlowOptions(ignore_single_node_islands=ignored))

    if ignored:
        assert_not_computed(driver, 0, 'single-bus island')
    else:
        assert_current(driver, bus=2, event=0, un=10.0, zk=0.5j)


@pytest.mark.parametrize('faulted', [0, 1, 2])
def test_result_is_at_the_bus_of_the_event_behind_a_closed_switch(faulted: int) -> None:
    """A closed switch merges two buses: each one reports its own current."""
    grid = radial_grid()
    behind = grid.add_bus(vg.Bus(name='Behind', Vnom=10.0))
    grid.add_switch(vg.Switch(bus_from=grid.buses[1], bus_to=behind))
    add_iec_fault(grid, grid.buses[faulted])
    zk = 0.01 + 0.2j if faulted == 0 else 0.02 + 0.3j
    assert_current(run(grid), bus=faulted, event=0, un=10.0, zk=zk)


@pytest.mark.parametrize('mode', [ExternalGridMode.VD, ExternalGridMode.PV])
@pytest.mark.parametrize('grid_bus_first', [True, False])
@pytest.mark.parametrize('switch', [True, False])
def test_external_grid(mode: ExternalGridMode, grid_bus_first: bool, switch: bool) -> None:
    """An external grid is a source of r + jx, also when a closed switch merges its bus into another."""
    grid = vg.MultiCircuit(Sbase=SBASE)
    near = vg.Bus(name='Near', Vnom=10.0)
    feeder = vg.Bus(name='Feeder', Vnom=10.0, is_slack=True)
    for bus in ((feeder, near) if grid_bus_first else (near, feeder)):
        grid.add_bus(bus)
    far = grid.add_bus(vg.Bus(name='Far', Vnom=10.0))
    grid.add_external_grid(feeder, vg.ExternalGrid(name='Q', mode=mode, r=0.02, x=0.2, b=0.3))
    if switch:
        grid.add_switch(vg.Switch(bus_from=feeder, bus_to=near))
        z_link = 0j
    else:
        grid.add_line(vg.Line(bus_from=feeder, bus_to=near, r=0.0, x=0.05))
        z_link = 0.05j
    grid.add_line(vg.Line(bus_from=near, bus_to=far, r=0.01, x=0.1))
    add_iec_fault(grid, far)
    assert_current(run(grid), bus=2, event=0, un=10.0, zk=0.03 + 0.3j + z_link)


def test_vsc_island_is_computed_on_its_ac_side() -> None:
    """The DC side has no short-circuit source: it must not make the AC side unsolvable."""
    grid = radial_grid()
    dc1 = grid.add_bus(vg.Bus(name='DC1', Vnom=10.0, is_dc=True))
    dc2 = grid.add_bus(vg.Bus(name='DC2', Vnom=10.0, is_dc=True))
    grid.add_dc_line(vg.DcLine(bus_from=dc1, bus_to=dc2, r=0.01))
    grid.add_vsc(vg.VSC(bus_from=dc1, bus_to=grid.buses[1], name='VSC1'))
    add_iec_fault(grid, grid.buses[1])
    add_iec_fault(grid, dc1)
    driver = run(grid)

    assert_current(driver, bus=1, event=0, un=10.0, zk=0.02 + 0.3j)
    assert_not_computed(driver, 1, 'DC bus')
    assert [entry.device for entry in driver.logger.entries if 'source not included' in entry.msg] == ['VSC1']


def test_left_out_sources_are_named_once() -> None:
    """Sources the method does not model yet are named, once per run, only if connected to a computed fault."""
    grid = radial_grid()
    source, target = grid.buses
    other = grid.add_bus(vg.Bus(name='Other', Vnom=10.0))
    grid.add_generator(other, vg.Generator(name='G other', r1=0.0, x1=0.5))
    grid.add_static_generator(target, vg.StaticGenerator(name='PV1', P=5.0))
    grid.add_static_generator(target, vg.StaticGenerator(name='PV off', P=5.0, active=False))
    grid.add_static_generator(other, vg.StaticGenerator(name='PV other', P=5.0))
    grid.add_generator(target, vg.Generator(name='PV2', is_static_generator=True))
    grid.add_external_grid(target, vg.ExternalGrid(name='Boundary', mode=ExternalGridMode.PQ, P=1.0))
    grid.add_hvdc(vg.HvdcLine(bus_from=source, bus_to=other, name='HVDC1'))
    grid.add_statcom(target, vg.STATCOM(name='STATCOM1'))
    grid.add_current_injection(target, vg.CurrentInjection(name='I1', Ir=5.0))
    add_iec_fault(grid, source)
    add_iec_fault(grid, target)
    driver = run(grid)

    assert_current(driver, bus=1, event=1, un=10.0, zk=0.02 + 0.3j)
    named = [entry.device for entry in driver.logger.entries if 'source not included' in entry.msg]
    assert sorted(named) == ['Boundary', 'HVDC1', 'PV1', 'PV2', 'STATCOM1']
    assert sum('correction factors' in msg for msg in messages(driver, LogSeverity.Warning)) == 1


def warm_grid() -> vg.MultiCircuit:
    """
    A generator of j0.2 ohm feeding four resistive lines in series behind a closed switch, with their data at
    different temperatures. At 20 °C they have 0.1, 0.2·(1 - 0.004·55), 0.3·(1 + 0.003·30) and 0.4 ohm.
    """
    grid = vg.MultiCircuit(Sbase=SBASE)
    source = grid.add_bus(vg.Bus(name='Source', Vnom=10.0, is_slack=True))
    previous = grid.add_bus(vg.Bus(name='Bay', Vnom=10.0))
    grid.add_switch(vg.Switch(bus_from=source, bus_to=previous))
    grid.add_generator(source, vg.Generator(name='G', r1=0.0, x1=0.2))
    for k, (r, alpha, temp_base, temp_oper) in enumerate([(0.1, 0.004, 20.0, 90.0), (0.2, 0.004, 75.0, 20.0),
                                                          (0.3, 0.003, -10.0, 45.0), (0.4, 0.0, 75.0, 90.0)]):
        bus = grid.add_bus(vg.Bus(name=f'B{k}', Vnom=10.0))
        grid.add_line(vg.Line(bus_from=previous, bus_to=bus, name=f'L{k}', r=r, x=0.1, alpha=alpha,
                              temp_base=temp_base, temp_oper=temp_oper, tolerance=10.0))
        previous = bus
    return grid


WARM_GRID_R: float = 0.1 + 0.2 * (1 - 0.004 * 55) + 0.3 * (1 + 0.003 * 30) + 0.4


@pytest.mark.parametrize('apply_temperature', [True, False])
@pytest.mark.parametrize('tolerance_mode,tolerance', [(BranchImpedanceMode.Specified, 1.0),
                                                      (BranchImpedanceMode.Lower, 0.9),
                                                      (BranchImpedanceMode.Upper, 1.1)])
def test_line_resistances_are_at_20_degrees(apply_temperature: bool, tolerance_mode: BranchImpedanceMode,
                                            tolerance: float) -> None:
    """7.1.2 f): whatever the temperature option of the power flow; its tolerance option is still applied."""
    grid = warm_grid()
    add_iec_fault(grid, grid.buses[-1])
    driver = run(grid, pf_options=vg.PowerFlowOptions(apply_temperature_correction=apply_temperature,
                                                      branch_impedance_tolerance_mode=tolerance_mode))
    assert_current(driver, bus=5, event=0, un=10.0, zk=WARM_GRID_R * tolerance + 0.6j)
    assert not any('not converted' in msg for msg in messages(driver, LogSeverity.Warning))


@pytest.mark.parametrize('apply_temperature', [True, False])
def test_line_temperature_does_not_reach_the_other_methods(apply_temperature: bool) -> None:
    """In a mixed run each method keeps its own resistances, also with a circuit compiled beforehand."""
    grid = warm_grid()
    options = vg.PowerFlowOptions(apply_temperature_correction=apply_temperature)
    pf = vg.power_flow(grid, options)
    grid.add_short_circuit_event(vg.ShortCircuitEvent(device=grid.buses[-1], method=MethodShortCircuit.sequences))
    alone = vg.ShortCircuitDriver(grid, vg.ShortCircuitOptions(), options, pf, None)
    alone.run()

    # the IEC 60909 event goes first and last, around the other method
    grid.short_circuit_event.insert(0, vg.ShortCircuitEvent(device=grid.buses[-1],
                                                            method=MethodShortCircuit.iec60909))
    add_iec_fault(grid, grid.buses[-1])
    compiled = compile_numerical_circuit_at(grid, t_idx=None, scn_idx=0, apply_temperature=apply_temperature,
                                            fill_three_phase=True)
    r_compiled = compiled.passive_branch_data.R.copy()
    for numerical_circuit in (None, compiled):
        mixed = vg.ShortCircuitDriver(grid, vg.ShortCircuitOptions(), options, pf, None,
                                      numerical_circuit=numerical_circuit)
        mixed.run()
        assert_current(mixed, bus=5, event=0, un=10.0, zk=WARM_GRID_R + 0.6j)
        assert_current(mixed, bus=5, event=2, un=10.0, zk=WARM_GRID_R + 0.6j)
        for name in ('ICurrent', 'SCpower', 'voltage1', 'Sf1', 'If1', 'losses1'):
            np.testing.assert_array_equal(getattr(mixed.results, name)[:, 1], getattr(alone.results, name)[:, 0])
    np.testing.assert_array_equal(compiled.passive_branch_data.R, r_compiled)


def test_line_that_cannot_be_converted_is_named() -> None:
    """With alpha in % the factor at 20 °C is negative: the line keeps its resistance and is named."""
    grid = radial_grid(alpha=0.4, temp_base=75.0, temp_oper=75.0)
    grid.add_line(vg.Line(bus_from=grid.buses[0], bus_to=grid.buses[1], name='Off', r=0.01, x=0.1, active=False,
                          alpha=0.4, temp_base=75.0))
    add_iec_fault(grid, grid.buses[1])
    add_iec_fault(grid, grid.buses[0])
    driver = run(grid)
    assert_current(driver, bus=1, event=0, un=10.0, zk=0.02 + 0.3j)
    assert [entry.device for entry in driver.logger.entries if 'not converted' in entry.msg] == ['L']


# ----------------------------------------------------------------------------------------------------------------------
# Not computed: a reason in the logger, no exception, and the other events still calculated
# ----------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize('fault_type,phases', [(FaultType.LG, PhasesShortCircuit.a),
                                               (FaultType.LL, PhasesShortCircuit.bc),
                                               (FaultType.LLG, PhasesShortCircuit.bc)])
def test_unbalanced_faults_are_not_computed(fault_type: FaultType, phases: PhasesShortCircuit) -> None:
    """Only three-phase faults are available, and the next event is still calculated."""
    grid = radial_grid()
    add_iec_fault(grid, grid.buses[1], fault_type=fault_type, phases=phases)
    add_iec_fault(grid, grid.buses[1], fault_type=FaultType.LLL)
    driver = run(grid)
    assert_not_computed(driver, 0, 'unbalanced short circuits not supported yet')
    assert_current(driver, bus=1, event=1, un=10.0, zk=0.02 + 0.3j)


def test_minimum_case_is_not_computed() -> None:
    """The minimum case also needs the line temperature of 7.1.2, which is not available."""
    grid = radial_grid()
    add_iec_fault(grid, grid.buses[1])
    driver = run(grid, options=vg.ShortCircuitOptions(iec_case=Iec60909Case.min))
    assert_not_computed(driver, 0, 'minimum short-circuit currents not supported yet')


def test_fault_impedance_is_not_computed() -> None:
    """The impedance of the event is not ignored in silence."""
    grid = radial_grid()
    add_iec_fault(grid, grid.buses[1], r_fault=0.1)
    assert_not_computed(run(grid), 0, 'fault impedance not supported yet')


@pytest.mark.parametrize('v_nom', [0.0, 0.05])
def test_nominal_voltage_without_factor_is_not_computed(v_nom: float) -> None:
    """Table 1 starts at 100 V."""
    grid = radial_grid()
    low = grid.add_bus(vg.Bus(name='Low', Vnom=v_nom))
    grid.add_line(vg.Line(bus_from=grid.buses[1], bus_to=low, r=0.0, x=0.1))
    add_iec_fault(grid, low)
    assert_not_computed(run(grid), 0, 'no voltage factor')


def test_bus_out_of_service_is_not_computed() -> None:
    """A bus out of service belongs to no island."""
    grid = radial_grid()
    grid.buses[1].active = False
    add_iec_fault(grid, grid.buses[1])
    assert_not_computed(run(grid), 0, 'out of service')


def test_part_of_the_network_without_source_is_not_computed() -> None:
    """The source is behind an open line."""
    grid = radial_grid(active=False)
    end = grid.add_bus(vg.Bus(name='End', Vnom=10.0))
    grid.add_line(vg.Line(bus_from=grid.buses[1], bus_to=end, r=0.01, x=0.1))
    add_iec_fault(grid, end)
    add_iec_fault(grid, grid.buses[0])
    driver = run(grid)
    assert_not_computed(driver, 0, 'no short-circuit source')
    assert_current(driver, bus=0, event=1, un=10.0, zk=0.01 + 0.2j)


@pytest.mark.parametrize('source', ['generator', 'battery', 'external grid'])
def test_source_without_impedance_is_not_computed(source: str) -> None:
    """Leaving such a source out would give a low current, so the fault is not computed."""
    grid = radial_grid()
    if source == 'generator':
        grid.add_generator(grid.buses[1], vg.Generator(name='Ideal'))
    elif source == 'battery':
        grid.add_battery(grid.buses[1], vg.Battery(name='Ideal'))
    else:
        grid.add_external_grid(grid.buses[1], vg.ExternalGrid(name='Ideal', mode=ExternalGridMode.VD))
    add_iec_fault(grid, grid.buses[0])
    driver = run(grid)
    assert_not_computed(driver, 0, 'sources without short-circuit impedance')
    assert any(entry.value == 'Ideal' for entry in driver.logger.entries)


@pytest.mark.parametrize('x,computed', [(0.0, True), (1e-20, False), (1e-12, False), (1e-9, True)])
def test_branch_without_impedance(x: float, computed: bool) -> None:
    """
    VeraGrid merges the buses of a branch of exactly 0 p.u. Next to a smaller impedance than 1e-10 p.u., the
    other admittances are lost in double precision: that fault is not computed.
    """
    grid = radial_grid()
    end = grid.add_bus(vg.Bus(name='End', Vnom=10.0))
    grid.add_line(vg.Line(bus_from=grid.buses[1], bus_to=end, name='Zero', r=0.0, x=x))
    add_iec_fault(grid, end)
    driver = run(grid)
    if computed:
        assert_current(driver, bus=2, event=0, un=10.0, zk=0.02 + 0.3j)
    else:
        assert_not_computed(driver, 0, 'branches without impedance')


def merged_grid(link: vg.Transformer2W | vg.Switch, source: vg.Bus, near: vg.Bus, behind: vg.Bus, far: vg.Bus,
                reverse: bool) -> vg.MultiCircuit:
    """Generator (source) - line (near) - link that VeraGrid merges (behind) - line (far), in p.u."""
    grid = vg.MultiCircuit(Sbase=SBASE)
    for bus in ((far, behind, near, source) if reverse else (source, near, behind, far)):
        grid.add_bus(bus)
    grid.add_generator(source, vg.Generator(name='G', r1=0.01, x1=0.2))
    grid.add_line(vg.Line(bus_from=source, bus_to=near, r=0.01, x=0.1))
    grid.add_branch(link)
    grid.add_line(vg.Line(bus_from=behind, bus_to=far, r=0.01, x=0.1))
    for bus in (source, near, behind, far):
        add_iec_fault(grid, bus)
    return grid


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('v_low,hv,lv,computed', [(0.4, 10.0, 0.4, True), (0.4, 10.5, 0.42, True),
                                                  (0.05, 10.0, 0.05, True), (0.4, 10.5, 0.4, False)])
def test_transformer_without_impedance(v_low: float, hv: float, lv: float, computed: bool, reverse: bool) -> None:
    """
    VeraGrid merges the two buses of a transformer of 0 p.u., whatever their order. Each one keeps its own
    nominal voltage, with its factor. A ratio different from that of the nominal voltages would be lost.
    """
    source, near = vg.Bus(name='Source', Vnom=10.0, is_slack=True), vg.Bus(name='Near', Vnom=10.0)
    behind, far = vg.Bus(name='Behind', Vnom=v_low), vg.Bus(name='Far', Vnom=v_low)
    link = vg.Transformer2W(bus_from=near, bus_to=behind, name='T0', HV=hv, LV=lv, nominal_power=SBASE,
                            r=0.0, x=0.0)
    grid = merged_grid(link, source, near, behind, far, reverse)
    driver = run(grid)

    for event, (bus, z_pu) in enumerate([(source, 0.01 + 0.2j), (near, 0.02 + 0.3j),
                                         (behind, 0.02 + 0.3j), (far, 0.03 + 0.4j)]):
        if not computed:
            assert_not_computed(driver, event, 'ratio or phase shift is lost')
            assert any(entry.value == 'T0' for entry in driver.logger.entries)
        elif bus.Vnom < 0.1:
            assert_not_computed(driver, event, 'no voltage factor')
        else:
            assert_current(driver, bus=grid.buses.index(bus), event=event, un=bus.Vnom,
                           zk=z_pu * bus.Vnom ** 2 / SBASE)


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('active', [True, False])
def test_switch_between_different_nominal_voltages(active: bool, reverse: bool) -> None:
    """A closed switch has no ratio: between two nominal voltages, the merged bus would invent one."""
    source, near = vg.Bus(name='Source', Vnom=10.0, is_slack=True), vg.Bus(name='Near', Vnom=10.0)
    behind, far = vg.Bus(name='Behind', Vnom=11.0), vg.Bus(name='Far', Vnom=11.0)
    grid = merged_grid(vg.Switch(bus_from=near, bus_to=behind, name='S', active=active),
                       source, near, behind, far, reverse)
    driver = run(grid)

    if active:
        assert_not_computed(driver, 1, 'ratio or phase shift is lost')
        assert_not_computed(driver, 2, 'ratio or phase shift is lost')
    else:
        assert_current(driver, bus=grid.buses.index(near), event=1, un=10.0, zk=0.02 + 0.3j)
        assert_not_computed(driver, 2, 'no short-circuit source')


@pytest.mark.parametrize('reverse', [False, True])
def test_voltage_warning_is_that_of_the_faulted_bus(reverse: bool) -> None:
    """Only the fault on the 500 kV side of a transformer of 0 p.u. has a voltage factor the standard leaves open."""
    source, near = vg.Bus(name='Source', Vnom=500.0, is_slack=True), vg.Bus(name='Near', Vnom=500.0)
    behind, far = vg.Bus(name='Behind', Vnom=220.0), vg.Bus(name='Far', Vnom=220.0)
    link = vg.Transformer2W(bus_from=near, bus_to=behind, name='T0', HV=500.0, LV=220.0, nominal_power=SBASE,
                            r=0.0, x=0.0)
    driver = run(merged_grid(link, source, near, behind, far, reverse))
    warned = [entry.device for entry in driver.logger.entries if '420 kV' in entry.msg]
    assert sorted(warned) == ['SC Near', 'SC Source']


def transformer(bus_from: vg.Bus, bus_to: vg.Bus, name: str, x: float, clock: int = 0,
                hv: float = 110.0, lv: float = 20.0) -> vg.Transformer2W:
    """Transformer of j·x p.u. with a clock number."""
    elm = vg.Transformer2W(bus_from=bus_from, bus_to=bus_to, name=name, HV=hv, LV=lv, nominal_power=SBASE,
                           r=0.0, x=x)
    elm.vector_group_number = clock
    return elm


def assert_lost(driver: vg.ShortCircuitDriver, names: str) -> None:
    """Check that no fault is computed, and that the logger names the branches."""
    for event in range(len(driver.results.fault_solved)):
        assert_not_computed(driver, event, 'ratio or phase shift is lost')
    assert {entry.value for entry in driver.logger.entries if 'is lost' in entry.msg} == {names}


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('clock', [0, 5, 11])
@pytest.mark.parametrize('loop', [False, True])
def test_phase_shift_of_a_merged_transformer(loop: bool, clock: int, reverse: bool) -> None:
    """
    Two transformers of the same vector group from A, of 0 p.u. to B and of 0.1 p.u. to C, with or without a
    line B-C. The merge loses the phase shift of the first: it matters only if the line closes the loop.
    """
    grid = vg.MultiCircuit(Sbase=SBASE)
    a = vg.Bus(name='A', Vnom=110.0, is_slack=True)
    b, c = vg.Bus(name='B', Vnom=20.0), vg.Bus(name='C', Vnom=20.0)
    for bus in ((c, b, a) if reverse else (a, b, c)):
        grid.add_bus(bus)
    grid.add_generator(a, vg.Generator(name='G', r1=0.0, x1=0.1))
    grid.add_transformer2w(transformer(a, b, 'T0', x=0.0, clock=clock))
    grid.add_transformer2w(transformer(a, c, 'T1', x=0.1, clock=clock))
    if loop:
        grid.add_line(vg.Line(bus_from=b, bus_to=c, r=0.0, x=0.1))
    for bus in (a, b, c):
        add_iec_fault(grid, bus)
    driver = run(grid)

    if loop and clock != 0:
        assert_lost(driver, 'T0')
    else:
        for event, (bus, z_pu) in enumerate([(a, 0.1j), (b, 0.1j), (c, 0.15j if loop else 0.2j)]):
            assert_current(driver, bus=grid.buses.index(bus), event=event, un=bus.Vnom,
                           zk=z_pu * bus.Vnom ** 2 / SBASE)


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('beside,x,clock,lv,lost', [
    ('switch', 0.0, 0, 20.0, None), ('switch', 0.0, 5, 20.0, 'T'), ('switch', 0.0, 0, 21.0, 'T'),
    ('switch', 0.1, 0, 20.0, None), ('switch', 0.1, 5, 20.0, 'T'), ('switch', 0.1, 0, 21.0, 'T'),
    ('transformer', 0.0, 0, 20.0, None), ('transformer', 0.1, 0, 20.0, None),
    ('transformer', 0.1, 5, 20.0, 'T'), ('transformer', 0.1, 0, 21.0, 'T'),
])
def test_transformer_beside_a_merged_branch(beside: str, x: float, clock: int, lv: float, lost: str | None,
                                            reverse: bool) -> None:
    """
    A 20/20 kV transformer in parallel with a closed switch or with another one of 0 p.u. and clock number 0.
    VeraGrid drops it, with or without impedance: that is right only if it has no ratio and no phase shift.
    """
    source, near = vg.Bus(name='Source', Vnom=20.0, is_slack=True), vg.Bus(name='Near', Vnom=20.0)
    behind, far = vg.Bus(name='Behind', Vnom=20.0), vg.Bus(name='Far', Vnom=20.0)
    link = (vg.Switch(bus_from=near, bus_to=behind, name='S') if beside == 'switch'
            else transformer(near, behind, 'T0', x=0.0, hv=20.0))
    grid = merged_grid(link, source, near, behind, far, reverse)
    grid.add_transformer2w(transformer(near, behind, 'T', x=x, clock=clock, hv=20.0, lv=lv))
    driver = run(grid)

    if lost is not None:
        assert_lost(driver, lost)
    else:
        for event, (bus, z_pu) in enumerate([(source, 0.01 + 0.2j), (near, 0.02 + 0.3j),
                                             (behind, 0.02 + 0.3j), (far, 0.03 + 0.4j)]):
            assert_current(driver, bus=grid.buses.index(bus), event=event, un=20.0, zk=z_pu * 20.0 ** 2 / SBASE)


def test_lost_ratio_affects_only_the_faults_connected_to_it() -> None:
    """An inactive branch loses nothing, and another part of the network is still computed."""
    grid = radial_grid()
    b1 = grid.add_bus(vg.Bus(name='B1', Vnom=10.0))
    b2 = grid.add_bus(vg.Bus(name='B2', Vnom=11.0))
    grid.add_generator(b1, vg.Generator(name='G2', r1=0.0, x1=0.5))
    grid.add_switch(vg.Switch(bus_from=b1, bus_to=b2, name='S'))
    grid.add_switch(vg.Switch(bus_from=grid.buses[1], bus_to=b2, name='Open', active=False))
    add_iec_fault(grid, grid.buses[1])
    add_iec_fault(grid, b1)
    driver = run(grid)
    assert_current(driver, bus=1, event=0, un=10.0, zk=0.02 + 0.3j)
    assert_not_computed(driver, 1, 'ratio or phase shift is lost')


def test_neglected_impedance_of_a_reducible_branch_is_named() -> None:
    """VeraGrid merges a branch declared reducible although it has an impedance."""
    grid = radial_grid()
    end = grid.add_bus(vg.Bus(name='End', Vnom=10.0))
    grid.add_switch(vg.Switch(bus_from=grid.buses[1], bus_to=end, name='S', r=0.0, x=0.05))
    add_iec_fault(grid, end)
    driver = run(grid)
    assert_current(driver, bus=2, event=0, un=10.0, zk=0.02 + 0.3j)
    assert [entry.device for entry in driver.logger.entries if 'impedance neglected' in entry.msg] == ['S']


def test_methods_can_be_mixed_in_one_run() -> None:
    """The IEC 60909 event does not change the result of a sequences event of the same run."""
    grid = radial_grid()
    options = vg.PowerFlowOptions()
    pf = vg.power_flow(grid, options)
    sequences = vg.ShortCircuitEvent(device=grid.buses[1], method=MethodShortCircuit.sequences)
    grid.add_short_circuit_event(sequences)
    alone = vg.ShortCircuitDriver(grid, vg.ShortCircuitOptions(), options, pf, None)
    alone.run()

    add_iec_fault(grid, grid.buses[1])
    mixed = vg.ShortCircuitDriver(grid, vg.ShortCircuitOptions(), options, pf, None)
    mixed.run()

    assert_current(mixed, bus=1, event=1, un=10.0, zk=0.02 + 0.3j)
    for name in ('ICurrent', 'SCpower', 'voltage1', 'Sf1', 'If1'):
        np.testing.assert_array_equal(getattr(mixed.results, name)[:, 0], getattr(alone.results, name)[:, 0])


# ----------------------------------------------------------------------------------------------------------------------
# Transformers at the main position of their tap changer, 5.2 c), whatever the present one
# ----------------------------------------------------------------------------------------------------------------------

# Factors of the resistance and of the reactance at five positions, the main one in the middle
NO_TABLE = (np.ones(5), np.ones(5))
TABLE = (np.array([1.5, 1.2, 1.0, 0.8, 0.5]), np.array([1.3, 1.1, 1.0, 0.9, 0.7]))
# as the DGS importer writes it for the windings of a three-winding transformer: 1 / module^2
SQUARE_TABLE = (1.0 / np.linspace(0.9, 1.1, 5) ** 2, 1.0 / np.linspace(0.9, 1.1, 5) ** 2)
# the impedance of the main position is not the stored one
OFFSET_TABLE = (np.array([1.5, 1.4, 1.25, 1.1, 0.9]), np.array([1.4, 1.3, 1.2, 1.1, 1.0]))


def set_tap(elm: vg.Transformer2W, position: int, table: Tuple[np.ndarray, np.ndarray] = NO_TABLE,
            tc_type: TapChangerTypes = TapChangerTypes.VoltageRegulation, neutral: int = 2) -> None:
    """Give a transformer or a winding five positions of 5 % and move it to one, with its module and phase."""
    elm.tap_changer = TapChanger(total_positions=5, neutral_position=2, normal_position=2, dV=0.05, tc_type=tc_type)
    elm.tap_changer.neutral_position = neutral
    assert elm.tap_changer.set_impedance_correction_values(*table)
    elm.tap_changer.tap_position = position
    elm.tap_module = elm.tap_changer.get_tap_module()
    elm.tap_phase = elm.tap_changer.get_tap_phase()


def tapped_grid(hv: float = 110.0, lv: float = 20.0, hv_at_from: bool = True, **kwargs) -> vg.MultiCircuit:
    """Generators of 0.01 + j0.1 (110 kV) and 0.02 + j0.9 p.u. (20 kV), a transformer T of 0.005 + j0.12, two faults."""
    grid = vg.MultiCircuit(Sbase=SBASE)
    high = grid.add_bus(vg.Bus(name='HV', Vnom=110.0, is_slack=True))
    low = grid.add_bus(vg.Bus(name='LV', Vnom=20.0))
    grid.add_generator(high, vg.Generator(name='G1', r1=0.01, x1=0.1))
    grid.add_generator(low, vg.Generator(name='G2', r1=0.02, x1=0.9))
    grid.add_transformer2w(vg.Transformer2W(bus_from=high if hv_at_from else low, bus_to=low if hv_at_from else high,
                                            name='T', HV=hv, LV=lv, nominal_power=50.0, r=0.005, x=0.12, **kwargs))
    add_iec_fault(grid, high)
    add_iec_fault(grid, low)
    return grid


def assert_tapped(driver: vg.ShortCircuitDriver, z_t: complex, hv: float = 110.0, lv: float = 20.0) -> None:
    """Check both faults of tapped_grid with a transformer of z_t p.u., in ohms of each side."""
    z_g1 = (0.01 + 0.1j) * 110.0 ** 2 / SBASE
    z_g2 = (0.02 + 0.9j) * 20.0 ** 2 / SBASE
    z_t_lv = z_t * lv ** 2 / SBASE
    path_lv = z_g1 * (lv / hv) ** 2 + z_t_lv
    path_hv = (z_g2 + z_t_lv) * (hv / lv) ** 2
    assert_current(driver, bus=0, event=0, un=110.0, zk=z_g1 * path_hv / (z_g1 + path_hv))
    assert_current(driver, bus=1, event=1, un=20.0, zk=z_g2 * path_lv / (z_g2 + path_lv))


@pytest.mark.parametrize('tc_type', [TapChangerTypes.NoRegulation, TapChangerTypes.VoltageRegulation,
                                     TapChangerTypes.Symmetrical, TapChangerTypes.Asymmetrical])
@pytest.mark.parametrize('table', [NO_TABLE, TABLE, SQUARE_TABLE, OFFSET_TABLE],
                         ids=['no_table', 'table', 'square', 'offset'])
@pytest.mark.parametrize('hv,lv,hv_at_from', [(110.0, 20.0, True), (115.0, 21.0, True), (115.0, 21.0, False)])
def test_two_windings_at_every_tap(tc_type: TapChangerTypes, table: Tuple[np.ndarray, np.ndarray], hv: float,
                                   lv: float, hv_at_from: bool) -> None:
    """
    The impedance is that of the main position and the ratio is the rated one, with the taps on either side.

    5.3.1: "Operational data and the load of consumers, tap-changer position of transformers, excitation of
    generators, and so on, are dispensable".
    """
    z_main = complex(0.005 * table[0][2], 0.12 * table[1][2])
    for position in range(5):
        grid = tapped_grid(hv=hv, lv=lv, hv_at_from=hv_at_from)
        set_tap(grid.transformers2w[0], position, table, tc_type)
        assert_tapped(run(grid), z_t=z_main, hv=hv, lv=lv)


@pytest.mark.parametrize('table', [NO_TABLE, TABLE, SQUARE_TABLE, OFFSET_TABLE],
                         ids=['no_table', 'table', 'square', 'offset'])
@pytest.mark.parametrize('tapped', [0, 1, 2])
def test_three_windings_at_every_tap(table: Tuple[np.ndarray, np.ndarray], tapped: int) -> None:
    """A tap changer in each winding in turn, with sources at two terminals and faults at the three."""
    star = [0.01 + 0.22j, 0.002 + 0.02j, 0.008 + 0.14j]
    z_main = list(star)
    z_main[tapped] = complex(star[tapped].real * table[0][2], star[tapped].imag * table[1][2])
    z_a, z_c = 0.001 + 0.01j, 0.02 + 0.5j
    path_a, path_c = z_a + z_main[0], z_c + z_main[2]
    through = z_main[0] + z_main[2]
    expected = [z_a * (through + z_c) / (z_a + through + z_c),
                z_main[1] + path_a * path_c / (path_a + path_c),
                z_c * (through + z_a) / (z_a + through + z_c)]

    for position in range(5):
        grid = vg.MultiCircuit(Sbase=SBASE)
        buses = [grid.add_bus(vg.Bus(name=name, Vnom=v)) for name, v in (('A', 110.0), ('B', 33.0), ('C', 10.0))]
        grid.add_generator(buses[0], vg.Generator(name='GA', r1=z_a.real, x1=z_a.imag))
        grid.add_generator(buses[2], vg.Generator(name='GC', r1=z_c.real, x1=z_c.imag))
        elm = vg.Transformer3W(name='T3', bus1=buses[0], bus2=buses[1], bus3=buses[2], V1=110.0, V2=33.0, V3=10.0)
        elm.fill_from_star(*(z.real for z in star), *(z.imag for z in star))
        windings = (elm.winding1, elm.winding2, elm.winding3)
        for winding in windings:
            winding.X0 = 0.1  # the driver compiles the three-phase model
        set_tap(windings[tapped], position, table)
        grid.add_transformer3w(elm)
        for bus in buses:
            add_iec_fault(grid, bus)
        driver = run(grid)
        for event, bus in enumerate(buses):
            assert_current(driver, bus=grid.buses.index(bus), event=event, un=bus.Vnom,
                           zk=expected[event] * bus.Vnom ** 2 / SBASE)


@pytest.mark.parametrize('tc_type', [TapChangerTypes.VoltageRegulation, TapChangerTypes.Asymmetrical])
def test_parallel_transformers_on_different_taps(tc_type: TapChangerTypes) -> None:
    """Their present ratios, different in module or in angle, close no loop: both have the rated one."""
    grid = tapped_grid()
    first = grid.transformers2w[0]
    second = vg.Transformer2W(bus_from=first.bus_from, bus_to=first.bus_to, name='T2', HV=110.0, LV=20.0,
                              nominal_power=50.0, r=0.01, x=0.3)
    grid.add_transformer2w(second)
    set_tap(first, 0, TABLE, tc_type)
    set_tap(second, 4, TABLE, tc_type)
    z1, z2 = 0.005 + 0.12j, 0.01 + 0.3j
    assert_tapped(run(grid), z_t=z1 * z2 / (z1 + z2))


@pytest.mark.parametrize('table,computed', [(NO_TABLE, True), ((np.full(5, 1.2), np.full(5, 1.1)), True),
                                            (TABLE, False), ((np.ones(5), TABLE[1]), False)],
                         ids=['no_table', 'constant', 'table', 'only_x'])
@pytest.mark.parametrize('unknown', ['below', 'above', 'module', 'angle'])
def test_unknown_main_position(unknown: str, table: Tuple[np.ndarray, np.ndarray], computed: bool) -> None:
    """
    Main position out of the table, or with a ratio that is not the rated one. It matters only if the impedance
    depends on the tap; the ratio is always the rated one. Another part of the network is still computed.
    """
    grid = tapped_grid()
    alone = grid.add_bus(vg.Bus(name='Alone', Vnom=10.0))
    grid.add_generator(alone, vg.Generator(name='G3', r1=0.0, x1=0.5))
    add_iec_fault(grid, alone)
    elm = grid.transformers2w[0]
    set_tap(elm, 3, table, neutral={'below': -1, 'above': 5}.get(unknown, 2))
    if unknown in ('module', 'angle'):
        assert elm.tap_changer.set_tap_module_phase_values(
            tap_modules=np.linspace(1.0, 1.2, 5) if unknown == 'module' else np.ones(5),
            tap_phases=np.linspace(0.0, 0.2, 5) if unknown == 'angle' else np.zeros(5))
    driver = run(grid)

    if computed:
        assert_tapped(driver, z_t=complex(0.005 * table[0][0], 0.12 * table[1][0]))
    else:
        for event in (0, 1):
            assert_not_computed(driver, event, 'without a known main position')
        assert [entry.value for entry in driver.logger.entries if 'main position' in entry.msg] == ['T', 'T']
    assert_current(driver, bus=2, event=2, un=10.0, zk=0.5j)


def test_rounded_ratio_at_the_main_position() -> None:
    """A table rounded to four decimals still has its main position."""
    grid = tapped_grid()
    set_tap(grid.transformers2w[0], 4, TABLE)
    assert grid.transformers2w[0].tap_changer.set_tap_module_phase_values(
        tap_modules=np.array([0.9, 0.95, 1.0001, 1.05, 1.1]), tap_phases=np.zeros(5))
    assert_tapped(run(grid), z_t=0.005 + 0.12j)


def test_transformer_out_of_service_needs_no_main_position() -> None:
    """Only the transformers in service can refuse a fault."""
    grid = tapped_grid()
    elm = vg.Transformer2W(bus_from=grid.buses[0], bus_to=grid.buses[1], name='Off', HV=110.0, LV=20.0,
                           nominal_power=50.0, r=0.01, x=0.3, active=False)
    grid.add_transformer2w(elm)
    set_tap(elm, 3, TABLE, neutral=-1)
    driver = run(grid)
    assert_tapped(driver, z_t=0.005 + 0.12j)
    assert not driver.logger.has_errors()


@pytest.mark.parametrize('zero_at,position,reason', [(4, 4, 'none at the present tap'), (4, 3, None),
                                                     (2, 1, 'branches without impedance')])
def test_factor_of_zero(zero_at: int, position: int, reason: str | None) -> None:
    """
    VeraGrid merges the buses of a transformer with a factor of 0 at the present tap. Its impedance in main
    position is not 0: the fault is not computed, and no other message blames the transformer's data.
    """
    table = np.ones(5)
    table[zero_at] = 0.0
    grid = tapped_grid()
    set_tap(grid.transformers2w[0], position, (table, table))
    driver = run(grid)
    if reason is None:
        assert_tapped(driver, z_t=0.005 + 0.12j)
    else:
        for event in (0, 1):
            assert_not_computed(driver, event, reason)
        assert not any('declared reducible' in entry.msg or 'is lost' in entry.msg for entry in driver.logger.entries)


@pytest.mark.parametrize('apply_temperature', [True, False])
@pytest.mark.parametrize('tolerance_mode,tolerance', [(BranchImpedanceMode.Specified, 1.0),
                                                      (BranchImpedanceMode.Lower, 0.9),
                                                      (BranchImpedanceMode.Upper, 1.1)])
def test_transformer_resistance_is_the_rated_one(apply_temperature: bool, tolerance_mode: BranchImpedanceMode,
                                                 tolerance: float) -> None:
    """No operating temperature: 7.1.2 f) gives one only for lines. The tolerance option is still applied."""
    grid = tapped_grid(temp_base=20.0, temp_oper=90.0, alpha=0.004, tolerance=10.0)
    set_tap(grid.transformers2w[0], 0, TABLE)
    driver = run(grid, pf_options=vg.PowerFlowOptions(apply_temperature_correction=apply_temperature,
                                                      branch_impedance_tolerance_mode=tolerance_mode))
    assert_tapped(driver, z_t=0.005 * tolerance + 0.12j)


def test_main_position_does_not_reach_the_other_methods() -> None:
    """In a mixed run the sequences method keeps the present tap, and the compiled circuit is not modified."""
    options = vg.PowerFlowOptions()
    grid = tapped_grid()
    set_tap(grid.transformers2w[0], 4, TABLE)
    pf = vg.power_flow(grid, options)
    iec_events = list(grid.short_circuit_event)
    grid.short_circuit_event.clear()
    grid.add_short_circuit_event(vg.ShortCircuitEvent(device=grid.buses[1], method=MethodShortCircuit.sequences))
    alone = vg.ShortCircuitDriver(grid, vg.ShortCircuitOptions(), options, pf, None)
    alone.run()

    # the IEC 60909 events go first
    grid.short_circuit_event[:0] = iec_events
    compiled = compile_numerical_circuit_at(grid, t_idx=None, scn_idx=0, fill_three_phase=True)
    before = compiled.passive_branch_data.R.copy(), compiled.passive_branch_data.X.copy()
    for numerical_circuit in (None, compiled):
        mixed = vg.ShortCircuitDriver(grid, vg.ShortCircuitOptions(), options, pf, None,
                                      numerical_circuit=numerical_circuit)
        mixed.run()
        assert_tapped(mixed, z_t=0.005 + 0.12j)
        for name in ('ICurrent', 'SCpower', 'voltage1', 'Sf1', 'If1', 'losses1'):
            np.testing.assert_array_equal(getattr(mixed.results, name)[:, 2], getattr(alone.results, name)[:, 0])
    np.testing.assert_array_equal(compiled.passive_branch_data.R, before[0])
    np.testing.assert_array_equal(compiled.passive_branch_data.X, before[1])
