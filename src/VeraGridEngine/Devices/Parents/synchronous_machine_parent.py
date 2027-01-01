# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
from __future__ import annotations

from typing import Union, Tuple, TYPE_CHECKING

from VeraGridEngine.Devices.Substation.bus import Bus
from VeraGridEngine.enumerations import BuildStatus, DeviceType, PrpCat
from VeraGridEngine.Devices.Parents.editable_device import GCProp
from VeraGridEngine.Devices.Parents.injection_parent import InjectionParent

if TYPE_CHECKING:
    from VeraGridEngine.Devices.Branches.transformer import Transformer2W


class SynchronousMachineParent(InjectionParent):
    """
    Parent class for the injections that IEC 60909-0 treats as synchronous machines: it declares the machine data that
    the standard needs. VeraGrid's other methods do not read them.

    IEC 60909-0:2016, 6.6.2: "When calculating the initial symmetrical short-circuit current I"k, the peak short-circuit
    current ip, the symmetrical short-circuit breaking current Ib, and the steady-state short-circuit current Ik,
    synchronous compensators are treated in the same way as synchronous generators."

    Interpretation: 6.7 speaks of the unit transformer of a generator. Through 6.6.2, a compensator with its own
    transformer has a unit transformer too.

    The sequence impedances and ``Snom`` are declared by each device.
    """

    __slots__ = (
        '_Vnom',
        '_Pfnom',
        '_Xdpp',
        '_Rg',
        '_Vreg_range',
        '_Rn',
        '_Xn',
        'unit_transformer',
    )

    LOCAL_PROPERTY_DECLARATIONS: Tuple[GCProp, ...] = (
        GCProp(
            prop_name='Vnom',
            units='kV',
            tpe=float,
            definition='Rated voltage of the machine, line-to-line (UrG of IEC 60909-0). '
                       '0 means no data; it is not the bus nominal voltage.',
            cat=[PrpCat.SC],
        ),
        GCProp(
            prop_name='Pfnom',
            units='',
            tpe=float,
            definition='Rated power factor of the machine (cos(phi_rG) of IEC 60909-0), not the operating one. '
                       '0 means no data in a generator or a battery; in a synchronous compensator it is the rated '
                       'value, since it only delivers reactive power.',
            cat=[PrpCat.SC],
        ),
        GCProp(
            prop_name='Xdpp',
            units='p.u.',
            tpe=float,
            definition='Saturated subtransient reactance, direct axis, in p.u. of the machine: '
                       'base Vnom^2/Snom, not the system base. 1e-20 or 0 means no data.',
            cat=[PrpCat.SC],
        ),
        GCProp(
            prop_name='Rg',
            units='Ohm',
            tpe=float,
            definition='Resistance of the synchronous machine (RG of IEC 60909-0). '
                       '0 is a real value; 1e-20 means no data.',
            cat=[PrpCat.SC],
        ),
        GCProp(
            prop_name='Vreg_range',
            units='%',
            tpe=float,
            definition='Range of voltage regulation of the machine (pG of IEC 60909-0), in % of Vnom. '
                       '0 means none.',
            cat=[PrpCat.SC],
        ),
        GCProp(
            prop_name='Rn',
            units='Ohm',
            tpe=float,
            definition='Resistance between the machine neutral and earth, once, not three times. It applies to '
                       'conn = GroundedStar; FloatingStar and Delta are not earthed. 0 is a real value '
                       '(Rn = Xn = 0: solid earth). When given, R0 and X0 are the machine\'s own; '
                       'Rn = Xn = 1e-20 means no data, and R0 and X0 are the total. '
                       'Data for IEC 60909: the other methods do not read it.',
            cat=[PrpCat.SC],
        ),
        GCProp(
            prop_name='Xn',
            units='Ohm',
            tpe=float,
            definition='Reactance between the machine neutral and earth, once, not three times. It applies to '
                       'conn = GroundedStar; FloatingStar and Delta are not earthed. 0 is a real value '
                       '(Rn = Xn = 0: solid earth). When given, R0 and X0 are the machine\'s own; '
                       'Rn = Xn = 1e-20 means no data, and R0 and X0 are the total. '
                       'Data for IEC 60909: the other methods do not read it.',
            cat=[PrpCat.SC],
        ),
        GCProp(
            prop_name='unit_transformer',
            units='',
            tpe=DeviceType.Transformer2WDevice,
            definition='Unit transformer of the power station unit this machine belongs to. Chosen by the user, '
                       'never deduced; empty means none. Several machines may share it.',
            editable=True,
            # the transformers are loaded after the machines, so the reference is resolved once they are
            reflexive=True,
            cat=[PrpCat.SC],
        ),
    )

    def __init__(self,
                 name: str,
                 idtag: Union[str, None],
                 code: str,
                 bus: Union[Bus, None],
                 active: bool,
                 Cost: float,
                 mttf: float,
                 mttr: float,
                 capex: float,
                 opex: float,
                 build_status: BuildStatus,
                 device_type: DeviceType,
                 Vnom: float,
                 Pfnom: float,
                 Xdpp: float,
                 Rg: float,
                 Vreg_range: float,
                 Rn: float,
                 Xn: float):
        """
        SynchronousMachineParent
        :param name: Name of the device
        :param idtag: unique id of the device (if None or "" a new one is generated)
        :param code: secondary code for compatibility
        :param bus: snapshot bus object
        :param active: active state
        :param Cost: cost associated with various actions (dispatch or shedding)
        :param mttf: mean time to failure (h)
        :param mttr: mean time to recovery (h)
        :param capex: capital expenditures (investment cost)
        :param opex: operational expenditures (maintenance cost)
        :param build_status: BuildStatus
        :param device_type: DeviceType
        :param Vnom: Rated voltage of the machine [kV], 0 for no data
        :param Pfnom: Rated power factor of the machine, 0 for no data (the rated value in a synchronous compensator)
        :param Xdpp: Saturated subtransient reactance [pu of the machine], 1e-20 for no data
        :param Rg: Resistance of the machine [Ohm], 1e-20 for no data
        :param Vreg_range: Range of voltage regulation [%]
        :param Rn: Resistance between the neutral and earth [Ohm], 1e-20 in both Rn and Xn for no data
        :param Xn: Reactance between the neutral and earth [Ohm], 1e-20 in both Rn and Xn for no data
        """
        InjectionParent.__init__(self,
                                 name=name,
                                 idtag=idtag,
                                 code=code,
                                 bus=bus,
                                 active=active,
                                 Cost=Cost,
                                 mttf=mttf,
                                 mttr=mttr,
                                 capex=capex,
                                 opex=opex,
                                 build_status=build_status,
                                 device_type=device_type)

        self.Vnom = float(Vnom)
        self.Pfnom = float(Pfnom)
        self.Xdpp = float(Xdpp)
        self.Rg = float(Rg)
        self.Vreg_range = float(Vreg_range)
        self.Rn = float(Rn)
        self.Xn = float(Xn)

        # unit transformer of the power station unit
        self.unit_transformer: Transformer2W | None = None

    @property
    def Vnom(self) -> float:
        """
        Rated voltage of the machine (kV), line-to-line. 0 means no data.

        IEC 60909-0:2016, 6.6.1: "UrG is the rated voltage of the generator".

        :return: float
        """
        return self._Vnom

    @Vnom.setter
    def Vnom(self, val: float) -> None:
        """
        Set ``Vnom``.

        :param val: Value to assign.
        :return: None
        """
        self._Vnom = float(val)

    @property
    def Pfnom(self) -> float:
        """
        Rated power factor of the machine. 0 means no data in a generator or a battery, and it is the rated value in a
        synchronous compensator.

        IEC 60909-0:2016, 6.6.1: "cosϕrG is the power factor of the generator under rated conditions".

        Interpretation: a synchronous compensator only delivers reactive power, so its rated power factor is 0 and it
        never lacks this datum. IEC TR 60909-2:2008, Table 1, gives cosϕrG = 0 for its two synchronous condensers.

        :return: float
        """
        return self._Pfnom

    @Pfnom.setter
    def Pfnom(self, val: float) -> None:
        """
        Set ``Pfnom``.

        :param val: Value to assign.
        :return: None
        """
        self._Pfnom = float(val)

    @property
    def Xdpp(self) -> float:
        """
        Saturated subtransient reactance of the direct axis, in p.u. of the machine. 1e-20 or 0 means no data.

        IEC 60909-0:2016, 3.20, subtransient reactance: "effective reactance of a synchronous machine at the
        moment of short circuit", with the note "For the calculation of short-circuit currents the saturated
        value of X"d is taken." 6.6.1: "x"d is the relative saturated subtransient reactance of the generator
        related to the rated impedance: x"d = X"d / ZrG where ZrG = UrG² / SrG".

        Interpretation: SrG is the existing ``Snom``, so the base impedance is Vnom²/Snom.

        :return: float
        """
        return self._Xdpp

    @Xdpp.setter
    def Xdpp(self, val: float) -> None:
        """
        Set ``Xdpp``.

        :param val: Value to assign.
        :return: None
        """
        self._Xdpp = float(val)

    @property
    def Rg(self) -> float:
        """
        Resistance of the synchronous machine (Ohm). 0 is a real value, 1e-20 means no data.

        IEC 60909-0:2016, 6.6.1: "RG is the resistance of the generator".

        :return: float
        """
        return self._Rg

    @Rg.setter
    def Rg(self, val: float) -> None:
        """
        Set ``Rg``.

        :param val: Value to assign.
        :return: None
        """
        self._Rg = float(val)

    @property
    def Vreg_range(self) -> float:
        """
        Range of voltage regulation of the machine, in % of ``Vnom``. 0 means none.

        IEC 60909-0:2016, 4.2: "pG Range of generator voltage regulation". 6.6.1: "If the terminal voltage of the
        generator is permanently different from UrG, it may be necessary to introduce UG = UrG (1 + pG) instead of
        UrG to Formula (18), when calculating maximum three-phase short-circuit currents."

        Interpretation: pG is stored in %, so a pG of 0,05 is a Vreg_range of 5.

        :return: float
        """
        return self._Vreg_range

    @Vreg_range.setter
    def Vreg_range(self, val: float) -> None:
        """
        Set ``Vreg_range``.

        :param val: Value to assign.
        :return: None
        """
        self._Vreg_range = float(val)

    @property
    def Rn(self) -> float:
        """
        Resistance between the neutral of the machine and earth (Ohm), once, not three times.
        Rn = Xn = 0 is a solid earth, Rn = Xn = 1e-20 means no data.

        ``conn`` says whether the neutral is earthed: GroundedStar is earthed through Rn + j·Xn, FloatingStar and
        Delta are not earthed. When Rn and Xn are given, ``R0`` and ``X0`` do not include them.

        IEC 60909-0:2016, 6.6.1: "If an impedance is present between the neutral point of the generator and earth,
        the correction factor KG shall not be applied to this impedance." 3.18.4, zero-sequence short-circuit
        impedance at the short-circuit location: "It includes three times the neutral-to-earth impedance ZN."

        :return: float
        """
        return self._Rn

    @Rn.setter
    def Rn(self, val: float) -> None:
        """
        Set ``Rn``.

        :param val: Value to assign.
        :return: None
        """
        self._Rn = float(val)

    @property
    def Xn(self) -> float:
        """
        Reactance between the neutral of the machine and earth (Ohm), once, not three times. See ``Rn``.

        :return: float
        """
        return self._Xn

    @Xn.setter
    def Xn(self, val: float) -> None:
        """
        Set ``Xn``.

        :param val: Value to assign.
        :return: None
        """
        self._Xn = float(val)
