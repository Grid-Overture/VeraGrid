# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
from __future__ import annotations

from typing import Union, Tuple
import numpy as np
import pandas as pd
from VeraGridEngine.enumerations import DeviceType, BuildStatus, ExternalGridMode, PrpCat, ParamPowerFlowReferenceType
from VeraGridEngine.Devices.Parents.load_parent import LoadParent
from VeraGridEngine.Devices.Profiles import ProfileFloat
from VeraGridEngine.Devices.Parents.editable_device import get_at, GCProp


class ExternalGrid(LoadParent):
    """
    External grid / boundary equivalent injection device.

    Depending on ``mode`` and the series impedance ``(r, x)``:

    - ``ExternalGridMode.VD`` with ``r = 0, x = 0``: ideal slack bus (fixes ``Vm``, ``Va``).
    - ``ExternalGridMode.PV`` with ``r = 0, x = 0``: ideal PV bus (fixes ``Vm``).
    - ``ExternalGridMode.PQ`` with ``r = 0, x = 0`` (and ``g = 0, b = 0``): constant ``(P, Q)`` injection.
    - ``ExternalGridMode.PQ`` with non-zero ``r, x`` (or ``g, b``): IIDM ``DanglingLine`` equivalent
      (pi-section ``r, x, g, b`` terminated by constant ``P, Q``), compiled as a 1-port ZIP model
      in ``LoadData``.
    - ``ExternalGridMode.PV`` or ``ExternalGridMode.VD`` with non-zero ``r, x``: Norton equivalent
      of a voltage source ``E_eq = Vm * exp(j * Va)`` behind ``Z_eq = r + j*x`` without adding a
      calculation bus (``Y_eq = 1 / Z_pu`` in ``BusData.Y_shunt`` / ``Ybus`` diagonal and
      ``I_norton = E_eq * Y_eq`` in ``BusData.I_norton``).
    """

    __slots__ = (
        'mode',
        'substituted_device_id',
        '_Vm',
        '_Va',
        '_Vm_prof',
        '_Va_prof',
        '_r',
        '_x',
        '_g',
        '_b',
        '_pairing_key',
        '_Ikq_max',
        '_Ikq_min',
        '_RX_max',
        '_RX_min',
        '_Z0Z1_max',
        '_Z0Z1_min',
        '_R0X0_max',
        '_R0X0_min',
        '_c_max',
        '_c_min',
    )

    LOCAL_PROPERTY_DECLARATIONS: Tuple[GCProp, ...] = (
        GCProp(
            prop_name='mode',
            units='',
            tpe=ExternalGridMode,
            definition='Operation mode of the external grid (voltage or load)',
            cat=[PrpCat.PF],
            dyn_ref=ParamPowerFlowReferenceType.external_grid_mode_code,
        ),
        GCProp(
            prop_name='substituted_device_id',
            units='',
            tpe=str,
            definition='idtag of the device that was substituted by this external grid equivalent',
        ),
        GCProp(
            prop_name='Vm',
            units='p.u.',
            tpe=float,
            definition='Active power',
            profile_name='Vm_prof',
            cat=[PrpCat.PF],
            dyn_ref=ParamPowerFlowReferenceType.external_grid_vm_pu,
        ),
        GCProp(
            prop_name='Va',
            units='radians',
            tpe=float,
            definition='Reactive power',
            profile_name='Va_prof',
            cat=[PrpCat.PF],
            dyn_ref=ParamPowerFlowReferenceType.external_grid_va_rad,
        ),
        GCProp(
            prop_name='r',
            units='p.u.',
            tpe=float,
            definition='Equivalent series resistance in p.u.',
            cat=[PrpCat.PF],
        ),
        GCProp(
            prop_name='x',
            units='p.u.',
            tpe=float,
            definition='Equivalent series reactance in p.u.',
            cat=[PrpCat.PF],
        ),
        GCProp(
            prop_name='g',
            units='p.u.',
            tpe=float,
            definition='Equivalent shunt conductance in p.u.',
            cat=[PrpCat.PF],
        ),
        GCProp(
            prop_name='b',
            units='p.u.',
            tpe=float,
            definition='Equivalent shunt susceptance in p.u.',
            cat=[PrpCat.PF],
        ),
        GCProp(
            prop_name='pairing_key',
            units='',
            tpe=str,
            definition='Boundary pairing key (e.g. IIDM pairingKey)',
        ),
        GCProp(
            prop_name='Ikq_max',
            units='kA',
            tpe=float,
            definition='Maximum initial symmetrical short-circuit current of the network at the connection bus '
                       '(I"kQmax of IEC 60909-0), delivered by this network alone. 0 means no data. '
                       'Data for IEC 60909: when given, it stands for the network in the maximum case instead of '
                       'r + jx. The other methods do not read it.',
            cat=[PrpCat.SC],
        ),
        GCProp(
            prop_name='Ikq_min',
            units='kA',
            tpe=float,
            definition='Minimum initial symmetrical short-circuit current of the network at the connection bus '
                       '(I"kQmin of IEC 60909-0), delivered by this network alone. 0 means no data. '
                       'Data for IEC 60909: when given, it stands for the network in the minimum case instead of '
                       'r + jx. The other methods do not read it.',
            cat=[PrpCat.SC],
        ),
        GCProp(
            prop_name='RX_max',
            units='',
            tpe=float,
            definition='Ratio RQ/XQ of the network (IEC 60909-0) that goes with Ikq_max; it is not the largest ratio. '
                       '0 is a real value (a pure reactance); 1e-20 means no data.',
            cat=[PrpCat.SC],
        ),
        GCProp(
            prop_name='RX_min',
            units='',
            tpe=float,
            definition='Ratio RQ/XQ of the network (IEC 60909-0) that goes with Ikq_min; it is not the smallest ratio. '
                       '0 is a real value (a pure reactance); 1e-20 means no data.',
            cat=[PrpCat.SC],
        ),
        GCProp(
            prop_name='Z0Z1_max',
            units='',
            tpe=float,
            definition='Ratio Z(0)/Z(1) of the network, of magnitudes, that goes with Ikq_max; not X(0)/X(1). '
                       'Z(0) is the total seen from the bus, with three times the neutral impedance. It applies to '
                       'conn = GroundedStar; with FloatingStar or Delta the network has no zero-sequence path. '
                       '1e-20 or 0 means no data.',
            cat=[PrpCat.SC],
        ),
        GCProp(
            prop_name='Z0Z1_min',
            units='',
            tpe=float,
            definition='Ratio Z(0)/Z(1) of the network, of magnitudes, that goes with Ikq_min; not X(0)/X(1). '
                       'Z(0) is the total seen from the bus, with three times the neutral impedance. It applies to '
                       'conn = GroundedStar; with FloatingStar or Delta the network has no zero-sequence path. '
                       '1e-20 or 0 means no data.',
            cat=[PrpCat.SC],
        ),
        GCProp(
            prop_name='R0X0_max',
            units='',
            tpe=float,
            definition='Ratio R(0)/X(0) of the zero-sequence impedance of Z0Z1_max, read under the same conn. '
                       '0 is a real value (a pure reactance); 1e-20 means no data.',
            cat=[PrpCat.SC],
        ),
        GCProp(
            prop_name='R0X0_min',
            units='',
            tpe=float,
            definition='Ratio R(0)/X(0) of the zero-sequence impedance of Z0Z1_min, read under the same conn. '
                       '0 is a real value (a pure reactance); 1e-20 means no data.',
            cat=[PrpCat.SC],
        ),
        GCProp(
            prop_name='c_max',
            units='',
            tpe=float,
            definition='Voltage factor c of IEC 60909-0 with which Ikq_max was obtained: '
                       'ZQ = c UnQ / (sqrt(3) Ikq_max). 0 means not given: the factor is that of Table 1.',
            cat=[PrpCat.SC],
        ),
        GCProp(
            prop_name='c_min',
            units='',
            tpe=float,
            definition='Voltage factor c of IEC 60909-0 with which Ikq_min was obtained: '
                       'ZQ = c UnQ / (sqrt(3) Ikq_min). 0 means not given: the factor is that of Table 1.',
            cat=[PrpCat.SC],
        ),
    )

    def __init__(self, name='External grid', idtag=None, code='', active=True, substituted_device_id: str = '',
                 Vm=1.0, Va=0.0, P=0.0, Q=0.0,
                 P1=0.0, P2=0.0, P3=0.0, Q1=0.0, Q2=0.0, Q3=0.0,
                 r: float = 0.0, x: float = 0.0, g: float = 0.0, b: float = 0.0,
                 pairing_key: str = '',
                 mttf=0.0, mttr=0.0, mode: ExternalGridMode = ExternalGridMode.PQ,
                 capex=0, opex=0, build_status: BuildStatus = BuildStatus.Commissioned,
                 Ikq_max: float = 0.0, Ikq_min: float = 0.0,
                 RX_max: float = 1e-20, RX_min: float = 1e-20,
                 Z0Z1_max: float = 1e-20, Z0Z1_min: float = 1e-20,
                 R0X0_max: float = 1e-20, R0X0_min: float = 1e-20,
                 c_max: float = 0.0, c_min: float = 0.0):
        """
        External grid device
        In essence, this is a slack-enforcer device
        :param name:
        :param idtag:
        :param code:
        :param active:
        :param substituted_device_id:
        :param Vm:
        :param Va:
        :param P:
        :param Q:
        :param mttf:
        :param mttr:
        :param mode:
        :param capex:
        :param opex:
        :param build_status:
        :param Ikq_max: Maximum initial symmetrical short-circuit current of the network [kA], 0 for no data
        :param Ikq_min: Minimum initial symmetrical short-circuit current of the network [kA], 0 for no data
        :param RX_max: R/X of the network, maximum case, 1e-20 for no data
        :param RX_min: R/X of the network, minimum case, 1e-20 for no data
        :param Z0Z1_max: Z(0)/Z(1) of the network, magnitudes, maximum case, 1e-20 for no data
        :param Z0Z1_min: Z(0)/Z(1) of the network, magnitudes, minimum case, 1e-20 for no data
        :param R0X0_max: R(0)/X(0) of the network, maximum case, 1e-20 for no data
        :param R0X0_min: R(0)/X(0) of the network, minimum case, 1e-20 for no data
        :param c_max: Voltage factor with which Ikq_max was obtained, 0 for not given
        :param c_min: Voltage factor with which Ikq_min was obtained, 0 for not given
        """

        LoadParent.__init__(self,
                            name=name,
                            idtag=idtag,
                            code=code,
                            bus=None,
                            active=active,
                            P=P,
                            P1=P1,
                            P2=P2,
                            P3=P3,
                            Q=Q,
                            Q1=Q1,
                            Q2=Q2,
                            Q3=Q3,
                            Cost=0,
                            mttf=mttf,
                            mttr=mttr,
                            capex=capex,
                            opex=opex,
                            build_status=build_status,
                            device_type=DeviceType.ExternalGridDevice)

        self.mode: ExternalGridMode = mode

        self.substituted_device_id: str = str(substituted_device_id)

        # Impedance in equivalent MVA
        self.Vm = float(Vm)
        self.Va = float(Va)
        self._Vm_prof = ProfileFloat(default_value=self.Vm)
        self._Va_prof = ProfileFloat(default_value=self.Va)
        self._r: float = float(r)
        self._x: float = float(x)
        self._g: float = float(g)
        self._b: float = float(b)
        self._pairing_key: str = str(pairing_key)

        # network feeder data of IEC 60909-0, independent of r, x, g and b
        self.Ikq_max = float(Ikq_max)
        self.Ikq_min = float(Ikq_min)
        self.RX_max = float(RX_max)
        self.RX_min = float(RX_min)
        self.Z0Z1_max = float(Z0Z1_max)
        self.Z0Z1_min = float(Z0Z1_min)
        self.R0X0_max = float(R0X0_max)
        self.R0X0_min = float(R0X0_min)
        self.c_max = float(c_max)
        self.c_min = float(c_min)

    @property
    def Vm_prof(self) -> ProfileFloat:
        """
        Cost profile
        :return: Profile
        """
        return self._Vm_prof

    @Vm_prof.setter
    def Vm_prof(self, val: Union[ProfileFloat, np.ndarray]):
        if isinstance(val, ProfileFloat):
            self._Vm_prof = val
        elif isinstance(val, np.ndarray):
            self._Vm_prof.set(arr=val)
        else:
            raise Exception(str(type(val)) + 'not supported to be set into a Vm_prof')

    def get_Vm_at(self, t: int | None, scn_idx: int) -> float:
        """
        :param t:
        :param scn_idx: Scenario index
        :return:
        """
        return get_at(self.Vm, self.Vm_prof, t, scn_idx)

    @property
    def Va_prof(self) -> ProfileFloat:
        """
        Cost profile
        :return: Profile
        """
        return self._Va_prof

    @Va_prof.setter
    def Va_prof(self, val: Union[ProfileFloat, np.ndarray]):
        if isinstance(val, ProfileFloat):
            self._Va_prof = val
        elif isinstance(val, np.ndarray):
            self._Va_prof.set(arr=val)
        else:
            raise Exception(str(type(val)) + 'not supported to be set into a Va_prof')

    def get_Va_at(self, t: int | None, scn_idx: int) -> float:
        """
        :param t:
        :param scn_idx: Scenario index
        :return:
        """
        return get_at(self.Va, self.Va_prof, t, scn_idx)


    # Scalar property accessors coerce assignments to the declared schema types.

    @property
    def Vm(self) -> float:
        """
        Get ``Vm``.

        :return: float
        """
        return self._Vm

    @Vm.setter
    def Vm(self, val: float) -> None:
        """
        Set ``Vm``.

        :param val: Value to assign.
        :return: None
        """
        self._Vm = float(val)

    @property
    def Va(self) -> float:
        """
        Get ``Va``.

        :return: float
        """
        return self._Va

    @Va.setter
    def Va(self, val: float) -> None:
        """
        Set ``Va``.

        :param val: Value to assign.
        :return: None
        """
        self._Va = float(val)

    @property
    def r(self) -> float:
        """
        Get ``r`` in p.u.

        :return: float
        """
        return self._r

    @r.setter
    def r(self, val: float) -> None:
        """
        Set ``r`` in p.u.

        :param val: Value to assign.
        :return: None
        """
        self._r = float(val)

    @property
    def x(self) -> float:
        """
        Get ``x`` in p.u.

        :return: float
        """
        return self._x

    @x.setter
    def x(self, val: float) -> None:
        """
        Set ``x`` in p.u.

        :param val: Value to assign.
        :return: None
        """
        self._x = float(val)

    @property
    def g(self) -> float:
        """
        Get ``g`` in p.u.

        :return: float
        """
        return self._g

    @g.setter
    def g(self, val: float) -> None:
        """
        Set ``g`` in p.u.

        :param val: Value to assign.
        :return: None
        """
        self._g = float(val)

    @property
    def b(self) -> float:
        """
        Get ``b`` in p.u.

        :return: float
        """
        return self._b

    @b.setter
    def b(self, val: float) -> None:
        """
        Set ``b`` in p.u.

        :param val: Value to assign.
        :return: None
        """
        self._b = float(val)

    @property
    def pairing_key(self) -> str:
        """
        Get ``pairing_key``.

        :return: str
        """
        return self._pairing_key

    @pairing_key.setter
    def pairing_key(self, val: str) -> None:
        """
        Set ``pairing_key``.

        :param val: Value to assign.
        :return: None
        """
        self._pairing_key = str(val)

    @property
    def Ikq_max(self) -> float:
        """
        Maximum initial symmetrical short-circuit current I"kQmax of the network at the connection bus (kA), as
        delivered by this network alone. 0 means no data. Always in kA: ``use_kw`` does not apply to it.

        IEC 60909-0:2016, 3.5, initial symmetrical short-circuit current: "rms value of the AC symmetrical component
        of a prospective short-circuit current (see 3.3), applicable at the instant of short circuit if the impedance
        remains at zero-time value". 6.2: "If a three-phase short circuit in accordance with Figure 5a is fed from a
        network in which only the initial symmetrical short-circuit current I"kQ at the feeder connection point Q is
        known, then the equivalent impedance ZQ of the network (positive-sequence short-circuit impedance) at the
        feeder connection point Q should be determined by:" ZQ = c·UnQ / (√3·I"kQ) (4), where "UnQ is the nominal
        system voltage at the feeder connection point Q". "The initial symmetrical short-circuit currents I"kQmax and
        I"kQmin on the high-voltage side of the transformer shall be given by the supply company or by an adequate
        calculation according to this standard."

        ``r`` and ``x`` keep their meaning and are not derived from this datum, nor this datum from them. IEC 60909
        takes the network from the current of the case when it is given, and from r + jx otherwise. The calculation
        does not read these data yet: for now it always uses r + jx.

        The negative sequence needs no datum, 6.1: "In network feeders, transformers, overhead lines, cables and
        reactors, positive-sequence and negative-sequence short-circuit impedances are equal: Z(2) = Z(1)."

        :return: float
        """
        return self._Ikq_max

    @Ikq_max.setter
    def Ikq_max(self, val: float) -> None:
        """
        Set ``Ikq_max``.

        :param val: Value to assign.
        :return: None
        """
        self._Ikq_max = float(val)

    @property
    def Ikq_min(self) -> float:
        """
        Minimum initial symmetrical short-circuit current I"kQmin of the network at the connection bus (kA).
        0 means no data. See ``Ikq_max``.

        :return: float
        """
        return self._Ikq_min

    @Ikq_min.setter
    def Ikq_min(self, val: float) -> None:
        """
        Set ``Ikq_min``.

        :param val: Value to assign.
        :return: None
        """
        self._Ikq_min = float(val)

    @property
    def RX_max(self) -> float:
        """
        Ratio RQ/XQ of the network in the maximum case. 0 is a real value, 1e-20 means no data.

        IEC 60909-0:2016, 6.2: "If RQ/XQ is known, then XQ has to be calculated as follows:"
        XQ = ZQ / √(1 + (RQ/XQ)²) (5). "In the case of high-voltage feeders with nominal voltages above 35 kV fed by
        overhead lines, the equivalent impedance ZQ may in many cases be considered as a reactance, i.e.
        ZQ = 0 + jXQ. In other cases, if no accurate value is known for the resistance RQ of network feeders, one may
        substitute RQ = 0,1 XQ where XQ = 0,995 ZQ."

        That substitution belongs to the calculation: it is never stored here.

        Interpretation: the maximum and minimum cases of the ratios are those of the currents. RX_max goes with
        ``Ikq_max`` and RX_min with ``Ikq_min``, whichever of the two ratios is larger.

        :return: float
        """
        return self._RX_max

    @RX_max.setter
    def RX_max(self, val: float) -> None:
        """
        Set ``RX_max``.

        :param val: Value to assign.
        :return: None
        """
        self._RX_max = float(val)

    @property
    def RX_min(self) -> float:
        """
        Ratio RQ/XQ of the network in the minimum case. 0 is a real value, 1e-20 means no data. See ``RX_max``.

        :return: float
        """
        return self._RX_min

    @RX_min.setter
    def RX_min(self, val: float) -> None:
        """
        Set ``RX_min``.

        :param val: Value to assign.
        :return: None
        """
        self._RX_min = float(val)

    @property
    def Z0Z1_max(self) -> float:
        """
        Ratio of the zero- to the positive-sequence impedance of the network in the maximum case, the one of
        ``Ikq_max``. 1e-20 or 0 means no data.

        IEC 60909-0:2016, 6.2: "In special cases the zero-sequence equivalent short-circuit impedance of network
        feeders may need to be considered, depending on the winding configuration and the star point earthing of the
        transformer." 3.19.3, zero-sequence short-circuit impedance of electrical equipment: "ratio of the
        line-to-earth voltage to the short-circuit current of one line conductor of electrical equipment when fed by
        an AC voltage source, if the three paralleled line conductors are used for the outgoing current and a fourth
        line and/or earth as a joint return".

        Interpretation: 6.2 names no datum for that impedance. It is given here by the ratio Z(0)/Z(1) of the
        magnitudes, and by R(0)/X(0). From a ratio X(0)/X(1), it is
        X(0)/X(1)·√(1 + (R(0)/X(0))²) / √(1 + (RQ/XQ)²).

        Interpretation: Z(0) is the total seen from the connection bus. 3.18.4 says so of the short-circuit location:
        "It includes three times the neutral-to-earth impedance ZN."

        ``conn`` says whether the network has a zero-sequence path: with GroundedStar, the default, it is the one of
        these ratios; with FloatingStar or Delta there is none, and Z0Z1 and R0X0 are not read.

        :return: float
        """
        return self._Z0Z1_max

    @Z0Z1_max.setter
    def Z0Z1_max(self, val: float) -> None:
        """
        Set ``Z0Z1_max``.

        :param val: Value to assign.
        :return: None
        """
        self._Z0Z1_max = float(val)

    @property
    def Z0Z1_min(self) -> float:
        """
        Ratio of the zero- to the positive-sequence impedance of the network in the minimum case, the one of
        ``Ikq_min``. 1e-20 or 0 means no data. See ``Z0Z1_max``.

        :return: float
        """
        return self._Z0Z1_min

    @Z0Z1_min.setter
    def Z0Z1_min(self, val: float) -> None:
        """
        Set ``Z0Z1_min``.

        :param val: Value to assign.
        :return: None
        """
        self._Z0Z1_min = float(val)

    @property
    def R0X0_max(self) -> float:
        """
        Ratio R(0)/X(0) of the zero-sequence impedance of the network in the maximum case, see ``Z0Z1_max``.
        0 is a real value, 1e-20 means no data.

        :return: float
        """
        return self._R0X0_max

    @R0X0_max.setter
    def R0X0_max(self, val: float) -> None:
        """
        Set ``R0X0_max``.

        :param val: Value to assign.
        :return: None
        """
        self._R0X0_max = float(val)

    @property
    def R0X0_min(self) -> float:
        """
        Ratio R(0)/X(0) of the zero-sequence impedance of the network in the minimum case, see ``Z0Z1_max``.
        0 is a real value, 1e-20 means no data.

        :return: float
        """
        return self._R0X0_min

    @R0X0_min.setter
    def R0X0_min(self, val: float) -> None:
        """
        Set ``R0X0_min``.

        :param val: Value to assign.
        :return: None
        """
        self._R0X0_min = float(val)

    @property
    def c_max(self) -> float:
        """
        Voltage factor c with which ``Ikq_max`` was obtained. 0 means not given: the factor is then that of Table 1.

        IEC 60909-0:2016, 3.15, voltage factor: "ratio between the equivalent voltage source and the nominal system
        voltage Un divided by √3". 6.2, Formula (4), ZQ = c·UnQ / (√3·I"kQ): "c is the voltage factor (see Table 1)
        for the nominal system voltage Un".

        Interpretation: the c of Formula (4) is the one the given current was obtained with, so each current has its
        own; Table 1 gives different factors for the maximum and the minimum currents.

        :return: float
        """
        return self._c_max

    @c_max.setter
    def c_max(self, val: float) -> None:
        """
        Set ``c_max``.

        :param val: Value to assign.
        :return: None
        """
        self._c_max = float(val)

    @property
    def c_min(self) -> float:
        """
        Voltage factor c with which ``Ikq_min`` was obtained. 0 means not given. See ``c_max``.

        :return: float
        """
        return self._c_min

    @c_min.setter
    def c_min(self, val: float) -> None:
        """
        Set ``c_min``.

        :param val: Value to assign.
        :return: None
        """
        self._c_min = float(val)
