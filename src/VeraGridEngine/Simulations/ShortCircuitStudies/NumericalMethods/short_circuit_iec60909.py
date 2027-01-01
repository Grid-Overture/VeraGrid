# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
"""
Short-circuit currents according to IEC 60909-0:2016.

This module holds the maximum three-phase initial symmetrical short-circuit current I"k at the
faulted bus, without the impedance correction factors K_G, K_T and K_S. The clauses quoted are
those of IEC 60909-0:2016 unless another edition is named.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from VeraGridEngine.basic_structures import BoolVec, CxVec, IntVec, Logger, StrVec, Vec
from VeraGridEngine.DataStructures.generator_data import GeneratorData
from VeraGridEngine.DataStructures.hvdc_data import HvdcData
from VeraGridEngine.DataStructures.numerical_circuit import NumericalCircuit
from VeraGridEngine.DataStructures.passive_branch_data import PassiveBranchData
from VeraGridEngine.Devices.Branches.line import Line
from VeraGridEngine.Devices.Branches.tap_changer import TapChanger
from VeraGridEngine.Devices.Branches.transformer import Transformer2W
from VeraGridEngine.Devices.Injections.external_grid import ExternalGrid
from VeraGridEngine.Simulations.ShortCircuitStudies.NumericalMethods.short_circuit_sequences import (
    compute_admittances_seq)
from VeraGridEngine.Utils.Sparse.sparse_solve import safe_spsolve
from VeraGridEngine.enumerations import (BranchImpedanceMode, DeviceType, ExternalGridMode, FaultType,
                                         Iec60909Case)

# Below this value (p.u.) a source has no short-circuit impedance declared: VeraGrid's default is 1e-20.
MIN_SOURCE_IMPEDANCE: float = 1e-12

# Below this value (p.u.) a branch admittance hides the others of its buses in double precision.
MIN_BRANCH_IMPEDANCE: float = 1e-10

# Largest difference from the rated ratio (p.u., and rad) of the main position: that of a rounded tap table,
# below the step of a tap changer.
MAIN_POSITION_TOLERANCE: float = 1e-3

# Conductor temperature (°C) of the maximum short-circuit currents, 7.1.2 f)
MAX_CASE_TEMPERATURE: float = 20.0

# Nominal voltage (kV) above which the 2016 edition defines no voltage factor.
MAX_DEFINED_VNOM: float = 420.0


def get_voltage_factor(v_nom: float, case: Iec60909Case) -> float | None:
    """
    Voltage factor c of Table 1.

    7.1.2: "Voltage factor cmax according to Table 1 shall be applied for the calculation of maximum
    short-circuit currents in the absence of a national standard."

    Table 1, cmax and cmin: "100 V to 1 000 V", 1,05 and 0,95 "For low-voltage systems with a tolerance
    of ±6 %", 1,10 and 0,90 "For low-voltage systems with a tolerance of ±10 %"; ">1 kV to 230 kV" and
    "> 230 kV", 1,10 and 1,00.

    Interpretation: low-voltage systems take the factors of the ±10 % tolerance, 1.10 and 0.90.

    Interpretation: Table 1 adds that "For nominal system voltages related to Um > 420 kV, the voltage
    factors c are not defined in this standard." VeraGrid has no Um, so Un > 420 kV is taken as that case.
    It uses 1.10 and 1.00, from the 2001 edition (IEC 60909-0:2001), whose Table 1 gives cmax 1,10 and
    cmin 1,00 in the row "High voltage >35 kV", with no upper limit. The caller warns about it.

    :param v_nom: Nominal system voltage Un (kV)
    :param case: Maximum or minimum short-circuit currents
    :return: Voltage factor, or None below 100 V, where Table 1 does not reach
    """
    is_max: bool = case == Iec60909Case.max

    if not v_nom >= 0.1:
        return None
    elif v_nom <= 1.0:
        return 1.10 if is_max else 0.90
    elif v_nom <= MAX_DEFINED_VNOM:
        return 1.10 if is_max else 1.00
    else:
        # not defined by the 2016 edition: the factors of the 2001 edition, see the second interpretation
        return 1.10 if is_max else 1.00


def get_main_position_factors(tap_changer: TapChanger) -> Tuple[float, float] | None:
    """
    Impedance factors of a transformer at the main position of its tap changer.

    5.2: "c) The impedance of the transformers is referred to the tap-changer in main position."

    Interpretation: the main position is ``neutral_position``. The symbol tr is the "Rated transformation ratio
    (tap-changer in main position)", so a table whose module there is not 1, or whose angle is not 0, contradicts
    it, and the main position is not known. Neither is it if it is out of the table. It does not matter when every
    position has the same factors.

    :param tap_changer: Tap changer of the transformer or winding
    :return: Factors of the resistance and of the reactance, or None if they depend on an unknown main position
    """
    factors_r: Vec = tap_changer.impedance_correction_real_array
    factors_x: Vec = tap_changer.impedance_correction_imag_array
    modules: Vec = tap_changer.tap_modules_array
    angles: Vec = tap_changer.tap_angles_array
    position: int = tap_changer.neutral_position

    if (0 <= position < min(len(factors_r), len(factors_x), len(modules), len(angles))
            and abs(modules[position] - 1.0) <= MAIN_POSITION_TOLERANCE
            and abs(angles[position]) <= MAIN_POSITION_TOLERANCE):
        return float(factors_r[position]), float(factors_x[position])
    elif len(factors_r) == 0 or len(factors_x) == 0:
        return 1.0, 1.0
    elif np.all(factors_r == factors_r[0]) and np.all(factors_x == factors_x[0]):
        return float(factors_r[0]), float(factors_x[0])
    else:
        return None


def get_iec60909_impedances(nc: NumericalCircuit,
                            lines: List[Line],
                            transformers: List[Transformer2W],
                            temperature: float,
                            tolerance_mode: BranchImpedanceMode,
                            logger: Logger) -> Tuple[Vec, Vec, Dict[int, str]]:
    """
    Series impedances of the branches: lines at a given conductor temperature, transformers in main position.

    7.1.2, maximum short-circuit currents: "f) Resistance RL of lines (overhead lines and cables) shall be
    introduced at a temperature of 20 °C."

    The resistance of a line comes from its own data with the formula of VeraGrid's compile step,
    R·(1 + alpha·(temperature - temp_base)), so it does not depend on whether the circuit was compiled at the
    operating temperature. A line whose data give no positive factor keeps its compiled resistance, with a
    warning.

    5.2: "c) The impedance of the transformers is referred to the tap-changer in main position." The compiled one
    has the factors of the present position, and the buses are already merged if they are 0. So the impedance comes
    from the transformer's own data, with the factors of the main position.

    Interpretation: the resistance of a transformer is the rated one, without VeraGrid's correction to the
    operating temperature. 6.3.1: the impedances "can be calculated from the rated transformer data", and 7.1.2
    gives a temperature only for lines.

    :param nc: NumericalCircuit of the whole circuit, before merging buses, which is not modified
    :param lines: Lines of the circuit
    :param transformers: Two-winding transformers and windings of the other transformers of the circuit
    :param temperature: Conductor temperature of the lines (°C)
    :param tolerance_mode: Impedance tolerance applied when compiling
    :param logger: Logger
    :return: Resistance and reactance of every branch of the circuit (p.u.), and the transformers in service whose
             impedance in main position cannot be used: branch index -> reason
    """
    branches: PassiveBranchData = nc.passive_branch_data
    resistance: Vec = branches.R.copy()
    reactance: Vec = branches.X.copy()
    tap_errors: Dict[int, str] = dict()
    branch_index: Dict[str, int] = {idtag: k for k, idtag in enumerate(branches.idtag)}
    bus_active: BoolVec = nc.bus_data.active.astype(bool)
    active: BoolVec = branches.active.astype(bool) & bus_active[branches.F] & bus_active[branches.T]

    def tolerance_factor(tolerance: float) -> float:
        """Factor of a resistance with a tolerance in %."""
        if tolerance_mode == BranchImpedanceMode.Lower:
            return 1.0 - tolerance / 100.0
        elif tolerance_mode == BranchImpedanceMode.Upper:
            return 1.0 + tolerance / 100.0
        else:
            return 1.0

    for line in lines:
        k: int | None = branch_index.get(line.idtag, None)
        factor: float = 1.0 + line.alpha * (temperature - line.temp_base)

        if k is None or not branches.active[k]:
            pass
        elif np.isfinite(factor) and factor > 0.0:
            resistance[k] = line.R * factor * tolerance_factor(line.tolerance)
        else:
            logger.add_warning(msg="IEC 60909: line resistance not converted to the conductor temperature",
                               device_class=line.device_type.value, device=line.name,
                               value=f"alpha={line.alpha}, temp_base={line.temp_base}",
                               expected_value=f"1 + alpha·({temperature} - temp_base) > 0")

    for transformer in transformers:
        k = branch_index.get(transformer.idtag, None)
        factors: Tuple[float, float] | None = get_main_position_factors(transformer.tap_changer)

        if k is None or not active[k]:
            pass
        else:
            factor_r, factor_x = factors if factors is not None else (1.0, 1.0)
            resistance[k] = transformer.R * tolerance_factor(transformer.tolerance) * factor_r
            reactance[k] = transformer.X * factor_x

            if transformer.reducible:
                pass  # its impedance is neglected, whatever the tap
            elif factors is None:
                tap_errors[k] = ("IEC 60909: transformers whose impedance depends on the tap, "
                                 "without a known main position")
            elif branches.reducible[k] and (resistance[k] != 0.0 or reactance[k] != 0.0):
                tap_errors[k] = ("IEC 60909: transformers with impedance in main position, but merged because "
                                 "they have none at the present tap")
            else:
                pass

    return resistance, reactance, tap_errors


def compute_iec60909_admittance(nc: NumericalCircuit, resistance: Vec, reactance: Vec) -> sp.csc_matrix:
    """
    Positive-sequence nodal admittance matrix of the branches of an island.

    5.2: "c) The impedance of the transformers is referred to the tap-changer in main position."
    "e) Shunt admittances of non-rotating loads shall be neglected in the positive-, the negative- and the
    zero-sequence system. f) Line capacitances shall be neglected in the positive- and negative-sequence
    system." "g) Magnetising admittances of transformers shall be neglected in the positive- and
    negative-sequence system."

    5.2: "Voltages and currents are to be converted only by the rated transformation ratio tr."

    Interpretation: the main position is a tap module of 1 and a tap angle of 0. The rated transformation
    ratio stays in the virtual taps, and the clock number in the vector group.

    :param nc: NumericalCircuit of the island
    :param resistance: Series resistance of the branches of the island (p.u.), transformers in main position
    :param reactance: Series reactance of the branches of the island (p.u.), transformers in main position
    :return: Admittance matrix (p.u.) without any shunt element
    """
    branches = nc.passive_branch_data
    zeros: Vec = np.zeros(nc.nbr, dtype=float)

    return compute_admittances_seq(
        R=resistance,
        X=reactance,
        G=zeros,
        B=zeros,
        tap_module=np.ones(nc.nbr, dtype=float),
        vtap_f=branches.virtual_tap_f,
        vtap_t=branches.virtual_tap_t,
        tap_angle=zeros,
        Cf=branches.Cf.tocsc(),
        Ct=branches.Ct.tocsc(),
        Yshunt_bus=np.zeros(nc.nbus, dtype=complex),
        conn_f=branches.conn_f,
        conn_t=branches.conn_t,
        vector_group_number=branches.vector_group_number,
        seq=1,
    ).Ybus


def find_lost_ratios(nc: NumericalCircuit,
                     resistance: Vec,
                     reactance: Vec,
                     tap_errors: Dict[int, str],
                     logger: Logger) -> BoolVec:
    """
    Branches whose ratio or phase shift is lost when VeraGrid merges buses, making the currents wrong.

    VeraGrid gives one voltage in per unit to the buses of a reducible branch: a closed switch, a branch of
    exactly 0 p.u. or one declared so. In the positive sequence, with the taps in main position and no shunt
    admittances, such a branch only imposes V_f / vtap_f = V_t / vtap_t · exp(jθ), where θ is the phase shift of
    its vector group. The merge is right if both sides of that equation have the same factors. Otherwise:

    - A ratio of the virtual taps other than 1 is always lost: it scales the impedances seen through it.
    - A phase shift is lost only in a loop. Without one, it rotates every voltage of one side alike, which
      changes no impedance.
    - A branch that is not reducible, but has both ends in the same merged bus, is dropped: it has no current
      only without ratio and phase shift.

    The impedance of a branch declared reducible is neglected as VeraGrid does, with a warning.

    :param nc: NumericalCircuit of the whole circuit, before merging buses. In one already merged, the loops
               are not known, so every phase shift of a merged branch counts as lost.
    :param resistance: Series resistance of the branches (p.u.)
    :param reactance: Series reactance of the branches (p.u.)
    :param tap_errors: Transformers already refused for their tap changer: branch index -> reason
    :param logger: Logger
    :return: Mask of the branches of the circuit
    """
    branches: PassiveBranchData = nc.passive_branch_data
    bus_active: BoolVec = nc.bus_data.active.astype(bool)
    active: BoolVec = branches.active.astype(bool) & bus_active[branches.F] & bus_active[branches.T]
    merged: BoolVec = active & branches.reducible.astype(bool)

    def joined(mask: BoolVec) -> BoolVec:
        """Branches whose two buses are joined by the branches of the mask."""
        links = sp.coo_matrix((np.ones(np.count_nonzero(mask)), (branches.F[mask], branches.T[mask])),
                              shape=(nc.nbus, nc.nbus))
        _, labels = connected_components(links, directed=False)
        return labels[branches.F] == labels[branches.T]

    has_ratio: BoolVec = ~np.isclose(branches.virtual_tap_f, branches.virtual_tap_t, rtol=1e-9, atol=0.0)
    has_shift: BoolVec = branches.vector_group_number % 12 != 0
    dropped: BoolVec = active & ~merged & joined(merged)
    lost: BoolVec = (merged & has_ratio) | (dropped & (has_ratio | has_shift))

    for k in np.flatnonzero(merged & has_shift & ~lost):
        others: BoolVec = active.copy()
        others[k] = False
        lost[k] = joined(others)[k]

    for k in np.flatnonzero(merged & (np.abs(resistance + 1j * reactance) >= MIN_BRANCH_IMPEDANCE)):
        if k not in tap_errors:
            logger.add_warning(msg="IEC 60909: impedance neglected, the branch is declared reducible",
                               device=branches.names[k], value=complex(resistance[k], reactance[k]))
        else:
            pass

    return lost


class Iec60909Sources:
    """
    Short-circuit sources of the part of a network connected to the faulted bus.
    """

    __slots__ = ("y_bus", "without_impedance", "left_out")

    def __init__(self, nbus: int):
        """
        :param nbus: Number of buses of the island
        """
        # admittance of the sources per bus (p.u.)
        self.y_bus: CxVec = np.zeros(nbus, dtype=complex)

        # names of the sources whose short-circuit impedance is not declared
        self.without_impedance: List[str] = list()

        # sources the method does not model yet: idtag -> (device class, name)
        self.left_out: Dict[str, Tuple[str, str]] = dict()

    def add(self, name: str, bus: int, z: complex) -> None:
        """
        Add a source by its internal impedance.
        :param name: Name of the source
        :param bus: Bus index in the island
        :param z: Positive-sequence short-circuit impedance (p.u.)
        """
        if np.isfinite(z) and abs(z) >= MIN_SOURCE_IMPEDANCE:
            self.y_bus[bus] += 1.0 / z
        else:
            self.without_impedance.append(name)

    def add_machines(self, data: GeneratorData, device_type: DeviceType, connected: BoolVec) -> None:
        """
        Add generators or batteries as r1 + j·x1, except those declared as static generators.
        :param data: GeneratorData or BatteryData of the island
        :param device_type: Type of the devices
        :param connected: Buses connected to the faulted bus
        """
        for k in np.flatnonzero(connected[data.bus_idx]):
            if data.is_static_generator[k]:
                self.left_out[data.idtag[k]] = (device_type.value, data.names[k])
            else:
                self.add(name=data.names[k], bus=data.bus_idx[k], z=complex(data.r1[k], data.x1[k]))


def get_sources(nc: NumericalCircuit,
                connected: BoolVec,
                external_grids: Dict[str, ExternalGrid],
                hvdc_data: HvdcData) -> Iec60909Sources:
    """
    Collect the short-circuit sources connected to the faulted bus.

    5.3.1: "All network feeders, synchronous and asynchronous machines are replaced by their internal
    impedances (see Clause 6)."

    External grids are read from their devices: the compiled bus shunts mix their impedance with their
    shunt admittance, and lose it when a closed switch merges their bus into another.

    :param nc: NumericalCircuit of the island
    :param connected: Buses connected to the faulted bus through AC branches
    :param external_grids: External grids of the circuit by idtag
    :param hvdc_data: HVDC lines of the whole circuit, since they do not belong to one island
    :return: Iec60909Sources
    """
    sources = Iec60909Sources(nbus=nc.nbus)
    sources.add_machines(data=nc.generator_data, device_type=DeviceType.GeneratorDevice, connected=connected)
    sources.add_machines(data=nc.battery_data, device_type=DeviceType.BatteryDevice, connected=connected)

    shunts = nc.shunt_data
    for k in np.flatnonzero(connected[shunts.bus_idx]):
        if shunts.is_synchronous_compensator[k]:
            sources.add(name=shunts.names[k], bus=shunts.bus_idx[k], z=complex(shunts.r1[k], shunts.x1[k]))
        elif shunts.is_statcom[k]:
            sources.left_out[shunts.idtag[k]] = (DeviceType.StatcomDevice.value, shunts.names[k])
        else:
            pass

    # static generators and external grids are compiled among the loads
    loads = nc.load_data
    for k in np.flatnonzero(connected[loads.bus_idx]):
        external_grid: ExternalGrid | None = external_grids.get(loads.idtag[k], None)

        if loads.is_static_generator[k]:
            sources.left_out[loads.idtag[k]] = (DeviceType.StaticGeneratorDevice.value, loads.names[k])
        elif external_grid is None:
            pass
        elif external_grid.mode == ExternalGridMode.PQ:
            sources.left_out[loads.idtag[k]] = (DeviceType.ExternalGridDevice.value, loads.names[k])
        else:
            sources.add(name=loads.names[k], bus=loads.bus_idx[k], z=complex(external_grid.r, external_grid.x))

    converters = nc.converter_data
    for k in np.flatnonzero(connected[converters.F] | connected[converters.T]):
        sources.left_out[converters.idtag[k]] = (DeviceType.VscDevice.value, converters.names[k])

    connected_buses: IntVec = nc.bus_data.original_idx[connected]
    for k in np.flatnonzero(hvdc_data.active.astype(bool)
                            & (np.isin(hvdc_data.F, connected_buses) | np.isin(hvdc_data.T, connected_buses))):
        sources.left_out[hvdc_data.idtag[k]] = (DeviceType.HVDCLineDevice.value, hvdc_data.names[k])

    return sources


def log_iec60909_scope(left_out: Dict[str, Tuple[str, str]], logger: Logger) -> None:
    """
    Warn once per run about what the calculated currents do not include yet.

    7.1.2: "c) Impedance correction factors shall be introduced in the positive-, the negative- and the
    zero-sequence system with exception of the impedances between neutral point and earth."

    :param left_out: Sources left out of the calculated currents: idtag -> (device class, name)
    :param logger: Logger
    """
    logger.add_warning(msg="IEC 60909: the impedance correction factors K_G, K_T and K_S are not applied yet")

    for device_class, name in left_out.values():
        logger.add_warning(msg="IEC 60909: source not included in the short-circuit current yet",
                           device_class=device_class, device=name)


def short_circuit_iec60909(nc: NumericalCircuit,
                           resistance: Vec,
                           reactance: Vec,
                           bus_index: int,
                           circuit_nc: NumericalCircuit,
                           circuit_bus_index: int,
                           tap_errors: Dict[int, str],
                           lost_ratios: BoolVec,
                           fault_type: FaultType,
                           fault_impedance: complex,
                           case: Iec60909Case,
                           external_grids: Dict[str, ExternalGrid],
                           left_out: Dict[str, Tuple[str, str]],
                           name: str,
                           logger: Logger) -> Tuple[complex, complex] | None:
    """
    Maximum three-phase initial symmetrical short-circuit current I"k at a bus of an island.

    7.2.1: 'the initial symmetrical short-circuit current I"k shall be calculated using Formula (33) with the
    equivalent voltage source cUn/√3 at the short-circuit location and the short-circuit impedance
    Zk = |Rk + jXk|.' 'I"k = c·Un / (√3·Zk)' (33). "The short-circuit impedance can be found by network
    reduction or from the diagonal element of the nodal impedance matrix of the positive-sequence system for
    the node i, where the short circuit occurs (Zk = Zii). The nodal impedance matrix is the inverse of the
    nodal admittance matrix".

    5.3.1: "The equivalent voltage source is the only active voltage of the system." No power flow is needed.

    3.6: the initial symmetrical short-circuit power is a "fictitious value determined as a product of the
    initial symmetrical short-circuit current I"k (see 3.5), the nominal system voltage Un (see 3.13) and the
    factor √3".

    A closed switch or a branch of 0 p.u. merges its buses into one, but each keeps its own nominal voltage: Un
    is that of the bus of the event, not that of the bus it was merged into.

    :param nc: NumericalCircuit of the island
    :param resistance: Series resistance of the branches of the island (p.u.), transformers in main position
    :param reactance: Series reactance of the branches of the island (p.u.), transformers in main position
    :param bus_index: Faulted bus index in the island: the bus that represents the merged ones
    :param circuit_nc: NumericalCircuit of the whole circuit, already split into islands
    :param circuit_bus_index: Index of the bus of the event in the whole circuit
    :param tap_errors: Transformers of the whole circuit without a usable impedance in main position: branch
                       index -> reason
    :param lost_ratios: Branches of the whole circuit whose ratio or phase shift was lost merging buses
    :param fault_type: FaultType
    :param fault_impedance: Fault impedance of the event (p.u.)
    :param case: Maximum or minimum short-circuit currents
    :param external_grids: External grids of the circuit by idtag
    :param left_out: Sources not modelled yet, by idtag. Those of this fault are added if it is computed.
    :param name: Name of the short-circuit event, for the logger
    :param logger: Logger that receives the reason when the current is not computed
    :return: I"k (kA) with its angle from the equivalent source, and S"k (MVA); None if not computed
    """
    v_nom: float = float(circuit_nc.bus_data.Vnom[circuit_bus_index])
    bus_name: str = circuit_nc.bus_data.names[circuit_bus_index]
    c: float | None = get_voltage_factor(v_nom=v_nom, case=case)

    if case != Iec60909Case.max:
        logger.add_error(msg="IEC 60909: minimum short-circuit currents not supported yet",
                         device=name, value=str(case), expected_value=str(Iec60909Case.max))
        return None
    elif fault_type not in (FaultType.LLL, FaultType.LLLG):
        logger.add_error(msg="IEC 60909: unbalanced short circuits not supported yet",
                         device=name, value=fault_type.name, expected_value="LLL or LLLG")
        return None
    elif fault_impedance != 0j:
        logger.add_error(msg="IEC 60909: fault impedance not supported yet",
                         device=name, value=fault_impedance, expected_value=0j)
        return None
    elif nc.bus_data.is_dc[bus_index] or circuit_nc.bus_data.is_dc[circuit_bus_index]:
        logger.add_error(msg="IEC 60909: the faulted bus is a DC bus",
                         device=name, value=bus_name, expected_value="AC bus")
        return None
    elif c is None:
        logger.add_error(msg="IEC 60909: no voltage factor for the nominal voltage of the faulted bus",
                         device=name, value=v_nom, expected_value="At least 0.1 kV")
        return None
    else:
        pass

    # Converters join AC and DC buses in one island, but only AC branches carry the short-circuit current.
    y_branches: sp.csc_matrix = compute_iec60909_admittance(nc=nc, resistance=resistance, reactance=reactance)
    _, labels = connected_components(abs(y_branches), directed=False)
    connected: BoolVec = labels == labels[bus_index]

    # Before the other checks: without a usable impedance, those of the transformer mean nothing
    circuit_branches = circuit_nc.passive_branch_data
    connected_buses: IntVec = nc.bus_data.original_idx[connected]
    tap_branches: IntVec = np.array(list(tap_errors), dtype=int)
    tap_branches = tap_branches[np.isin(circuit_branches.F[tap_branches], connected_buses)]
    if len(tap_branches) > 0:
        for reason in sorted({tap_errors[k] for k in tap_branches}):
            logger.add_error(msg=reason, device=name,
                             value=", ".join(circuit_branches.names[k] for k in tap_branches
                                             if tap_errors[k] == reason),
                             expected_value="Impedance factors above 0, and a main position with tap module 1")
        return None
    else:
        pass

    branches = nc.passive_branch_data
    short_branches: StrVec = branches.names[connected[branches.F]
                                            & (np.abs(resistance + 1j * reactance) < MIN_BRANCH_IMPEDANCE)]
    if len(short_branches) > 0:
        logger.add_error(msg="IEC 60909: branches without impedance connected to the faulted bus",
                         device=name, value=", ".join(short_branches), expected_value="Impedance, or a switch")
        return None
    else:
        pass

    lost_branches: StrVec = circuit_branches.names[lost_ratios & np.isin(circuit_branches.F, connected_buses)]
    if len(lost_branches) > 0:
        logger.add_error(msg="IEC 60909: branches whose ratio or phase shift is lost merging their buses",
                         device=name, value=", ".join(lost_branches),
                         expected_value="Impedance in the branches of 0 p.u. and the closed switches that merge them")
        return None
    else:
        pass

    sources: Iec60909Sources = get_sources(nc=nc, connected=connected,
                                           external_grids=external_grids, hvdc_data=circuit_nc.hvdc_data)
    if len(sources.without_impedance) > 0:
        logger.add_error(msg="IEC 60909: sources without short-circuit impedance connected to the faulted bus",
                         device=name, value=", ".join(sources.without_impedance), expected_value="r1 + j·x1")
        return None
    elif not np.any(sources.y_bus):
        logger.add_error(msg="IEC 60909: no short-circuit source connected to the faulted bus",
                         device=name, value=bus_name,
                         expected_value="At least one source with r1 + j·x1")
        return None
    else:
        pass

    # Zk is the diagonal element of the inverse of the admittance matrix at the faulted bus
    buses: IntVec = np.flatnonzero(connected)
    y_matrix: sp.csc_matrix = (y_branches + sp.diags(sources.y_bus)).tocsc()[buses, :][:, buses]
    rhs: CxVec = np.zeros(len(buses), dtype=complex)
    k: int = int(np.searchsorted(buses, bus_index))
    rhs[k] = 1.0
    z_column: CxVec | None = safe_spsolve(system_matrix=y_matrix,
                                          rhs=rhs,
                                          logger=logger,
                                          context="IEC 60909 short-circuit impedance, " + name,
                                          fault_impedance=fault_impedance)
    if z_column is None:
        return None
    elif abs(z_column[k]) < MIN_SOURCE_IMPEDANCE:
        logger.add_error(msg="IEC 60909: the short-circuit impedance is zero",
                         device=name, value=z_column[k], expected_value="Non-zero impedance")
        return None
    else:
        pass

    if v_nom > MAX_DEFINED_VNOM:
        logger.add_warning(msg="IEC 60909-0:2016 defines no voltage factor above 420 kV",
                           device=name, value=v_nom, comment=f"c = {c:.2f} was used")
    else:
        pass
    left_out.update(sources.left_out)

    i_base: float = nc.Sbase / (np.sqrt(3.0) * v_nom)  # kA
    i_k: complex = complex(c / z_column[k] * i_base)
    s_k: complex = complex(np.sqrt(3.0) * v_nom * np.conj(i_k))

    return i_k, s_k
