# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
"""
Assignment of the IEC 60909 data of the devices by the importers.

The devices mark "no data" with their default value. An importer calls these functions with what the file says, ``None``
when it says nothing: a value that cannot be used is logged and the device keeps its "no data".
"""
from __future__ import annotations

import math

from VeraGridEngine.Devices.Branches.transformer import Transformer2W
from VeraGridEngine.Devices.Injections.external_grid import ExternalGrid
from VeraGridEngine.Devices.Parents.synchronous_machine_parent import SynchronousMachineParent
from VeraGridEngine.basic_structures import Logger
from VeraGridEngine.data_logger import DataLogger
from VeraGridEngine.enumerations import TapChangerSwitching


def set_short_circuit_value(device: SynchronousMachineParent | ExternalGrid, prop_name: str, value: float | None,
                            logger: Logger | DataLogger, zero_is_data: bool = False,
                            maximum: float = math.inf) -> None:
    """
    Set one datum of a machine or an external grid that cannot be negative.

    :param device: Machine or external grid to fill
    :param prop_name: Name of its property
    :param value: Value in the units of the property, None when the file has none
    :param logger: Logger
    :param zero_is_data: Is 0 a real value? Otherwise, it means that the file has none
    :param maximum: Largest value with a meaning
    """
    if value is None or (value == 0.0 and not zero_is_data):
        pass
    elif math.isfinite(value) and 0.0 <= value <= maximum:
        setattr(device, prop_name, value)
    else:
        logger.add_warning("Short-circuit datum out of range, left without data", device=device.name,
                           device_class=device.device_type.value, device_property=prop_name, value=value)


def set_neutral_impedance(device: SynchronousMachineParent | Transformer2W, r_name: str, x_name: str,
                          r: float | None, x: float | None, logger: Logger | DataLogger) -> None:
    """
    Set the impedance between a neutral and earth: both values or none of them, and 0 is a real value.

    :param device: Machine or transformer to fill
    :param r_name: Name of its resistance property
    :param x_name: Name of its reactance property
    :param r: Resistance (Ohm), once, not three times, None when the file has none
    :param x: Reactance (Ohm), once, not three times, None when the file has none
    :param logger: Logger
    """
    if r is None and x is None:
        pass
    elif r is not None and x is not None and math.isfinite(r) and math.isfinite(x) and r >= 0.0:
        setattr(device, r_name, r)
        setattr(device, x_name, x)
    else:
        logger.add_warning("Neutral impedance incomplete or out of range, left without data", device=device.name,
                           device_class=device.device_type.value, device_property=f"{r_name}, {x_name}",
                           value=f"{r}, {x}")


def set_machine_neutral_in_total(machine: SynchronousMachineParent, r: float | None, x: float | None,
                                 logger: Logger) -> None:
    """
    Set the neutral impedance of a machine whose R0 and X0 already include three times that impedance.

    With Rn and Xn given, R0 and X0 must not include the neutral, and the compile step does not add it back: taking a
    neutral impedance out of them would change the results. So only a solid earth, which adds nothing, is set.

    :param machine: Machine to fill
    :param r: Resistance (Ohm), once, not three times, None when the file has none
    :param x: Reactance (Ohm), once, not three times, None when the file has none
    :param logger: Logger
    """
    if r is not None and x is not None and (r != 0.0 or x != 0.0):
        logger.add_warning("Neutral impedance kept inside R0 and X0, Rn and Xn left without data", device=machine.name,
                           device_class=machine.device_type.value, device_property="Rn, Xn", value=f"{r}, {x}")
    else:
        set_neutral_impedance(device=machine, r_name="Rn", x_name="Xn", r=r, x=x, logger=logger)


def get_tap_changer_switching(on_load: bool | None) -> TapChangerSwitching:
    """
    Get when the taps of a changer can be moved.

    :param on_load: Does the changer work on load? None when the file does not say
    :return: TapChangerSwitching
    """
    if on_load is None:
        return TapChangerSwitching.Unknown
    elif on_load:
        return TapChangerSwitching.OnLoad
    else:
        return TapChangerSwitching.OffLoad
