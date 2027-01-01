# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.  
# SPDX-License-Identifier: MPL-2.0
from __future__ import annotations

import math
import re
from contextlib import closing
from typing import Dict, Tuple
import sqlite3
import json
import numpy as np
import pandas as pd

import VeraGridEngine.Devices as dev
# from VeraGridEngine.Devices.Branches.tap_changer import TapChanger
from VeraGridEngine.enumerations import (ExternalGridMode, TapChangerTypes, GeneratorControlMode)
from VeraGridEngine.Devices.types import ALL_DEV_TYPES
from VeraGridEngine.basic_structures import Logger
from VeraGridEngine.IO.base.short_circuit_data import (get_tap_changer_switching, set_neutral_impedance,
                                                       set_short_circuit_value)

from VeraGridEngine.Utils.optional_dependencies import optional_dependency_failure

# Old pandapower or incompatible NumPy binaries must disable this reader, not GUI startup.
# Keep the required exports inside the guard; importing the package alone is insufficient.
try:
    alias_map = {
        "Inf": np.inf,
        "bool": np.bool_,
        "int": int,
        "float": float,
        "complex": complex,
        "object": object,
        "str": str,
    }
    for alias_name, alias_value in alias_map.items():
        if alias_name not in np.__dict__:
            setattr(np, alias_name, alias_value)

    from pandapower import from_pickle, from_sqlite, from_json, from_excel, create_empty_network
    from pandapower.auxiliary import pandapowerNet
    from pandapower.io_utils import PPJSONDecoder, from_dict_of_dfs

    PANDAPOWER_AVAILABLE = True
    PANDAPOWER_UNAVAILABLE_REASON: str = ""

except (ImportError, AttributeError, OSError, RuntimeError, ValueError, TypeError) as error:
    pandapower = None
    PANDAPOWER_AVAILABLE = False
    PANDAPOWER_UNAVAILABLE_REASON = optional_dependency_failure("pandapower", error)


def is_pandapower_pickle(file_path):
    """
    Check if a file is pandapower Pickle
    :param file_path:
    :return:
    """
    if PANDAPOWER_AVAILABLE:
        try:
            net = from_pickle(file_path)
            return isinstance(net, dict) and all(key in net for key in ["bus", "line", "load", "ext_grid"])
        except Exception:
            return False
    else:
        return False


def is_pandapower_json(file_path: str) -> bool:
    """
    Check if a file is pandapower JSON.

    :param file_path: Path to the candidate JSON file.
    :returns: ``True`` when the JSON has pandapower markers or can be loaded by pandapower.
    """
    try:
        with open(file_path, "r", encoding="utf-8") as file_pointer:
            data = json.load(file_pointer)
    except (OSError, json.JSONDecodeError):
        data = None

    if isinstance(data, dict):
        module_name = data.get("_module", None)
        class_name = data.get("_class", None)

        # pandapower JSON exports carry explicit top-level markers.
        if module_name == "pandapower.auxiliary" and class_name == "pandapowerNet":
            return True
        else:
            pass
    else:
        pass

    if PANDAPOWER_AVAILABLE:
        try:
            net = from_json(file_path)
            return isinstance(net, pandapowerNet)
        except Exception:
            return False
    else:
        return False


def is_pandapower_sqlite(file_path):
    """
    Check if a file is pandapower SQLite
    :param file_path:
    :return:
    """
    if PANDAPOWER_AVAILABLE:
        try:
            with closing(sqlite3.connect(file_path)) as conn, conn:
                cursor = conn.cursor()
                cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
                tables = {row[0] for row in cursor.fetchall()}
            return {"bus", "line", "load", "ext_grid"}.issubset(tables)
        except Exception:
            return False
    else:
        return False


def pandapower_from_tables_without_geo_decoder(tables: dict[str, pd.DataFrame]) -> pandapowerNet:
    """Restore pandapower tables when its GeoJSON decoder is incompatible.

    :param tables: Tables read from a pandapower workbook or database.
    :return: Pandapower network with original geographic data retained.
    """
    geo_columns: dict[str, pd.Series] = dict()
    for table_name in ("bus", "line"):
        table: pd.DataFrame | None = tables.get(table_name, None)
        if table is not None and "geo" in table.columns:
            geo_columns[table_name] = table["geo"].copy()
            tables[table_name] = table.drop(columns=["geo"])
        else:
            pass
    network: pandapowerNet = from_dict_of_dfs(tables)
    for table_name, geo_column in geo_columns.items():
        network[table_name]["geo"] = geo_column
    return network


def tolerant_from_pandapower_sqlite(file_path: str):
    """
    Load a pandapower SQLite file while tolerating tables that the installed
    pandapower version does not know yet.
    """
    try:
        return from_sqlite(file_path)
    except (KeyError, TypeError):
        with closing(sqlite3.connect(file_path)) as conn, conn:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            dodfs = dict()
            for table_name, in cursor.fetchall():
                table = pd.read_sql_query(f"SELECT * FROM '{table_name}'", conn, index_col="index")
                table.index.name = None
                dodfs[table_name] = table

        try:
            return pandapower_from_tables_without_geo_decoder(dodfs)
        except KeyError:
            pass
        net = create_empty_network()

        for item, table in dodfs.items():
            if item == "dtypes":
                continue
            elif item == "parameters":
                for column in table.columns:
                    net[column] = table.at[0, column]
                    if column == "name" and pd.isnull(net[column]):
                        net[column] = ""
                continue
            elif item in ["line_geodata", "bus_geodata"] and item in net:
                table = table.rename_axis(net[item].index.name)
            elif item.endswith("_std_types"):
                if item.startswith("fuse"):
                    for column in table.columns:
                        table[column] = table[column].apply(
                            lambda value: json.loads(value) if isinstance(value, str) and value.startswith("[") else value
                        )
                net["std_types"][item[:-10]] = table.T.to_dict()
                continue
            elif item.endswith("_profiles"):
                if "profiles" not in net.keys():
                    net["profiles"] = dict()
                table = table.rename_axis(None)
                net["profiles"][item[:-9]] = table
                continue
            elif item == "user_pf_options":
                net["user_pf_options"] = {column: value for column, value in zip(table.columns, table.values[0])}
                continue
            else:
                for json_column in ("object", "recycle"):
                    if json_column in table.columns:
                        table[json_column] = table[json_column].apply(
                            lambda value: json.loads(value, cls=PPJSONDecoder)
                        )
                if not isinstance(table.index, pd.MultiIndex) and item in net:
                    table = table.rename_axis(net[item].index.name)

            net[item] = table
            try:
                net[item].set_index(net[item].index.astype(np.int64), inplace=True)
            except (TypeError, ValueError):
                pass

        return net


def is_pandapower_file(file_path: str):
    """
    Check if this is a pandapower file
    :param file_path:
    :return:
    """
    if file_path.endswith(".p"):
        return is_pandapower_pickle(file_path)
    elif file_path.endswith(".json"):
        return is_pandapower_json(file_path)
    elif file_path.endswith(".sqlite"):
        return is_pandapower_sqlite(file_path)
    else:
        return False


def get_given_number(row: pd.Series, *names: str) -> float | None:
    """
    Read a number of a table only if the table gives it.

    :param row: Row of a pandapower table
    :param names: Names of the column, in order of preference
    :return: Number, or None without the column or without a value in it
    """
    for name in names:
        value = pd.to_numeric(row.get(name, None), errors="coerce")
        if value is not None and pd.notna(value):
            return float(value)
        else:
            pass
    return None


def set_given_neutral(device: dev.Generator | dev.Transformer2W, r_name: str, x_name: str,
                      r: float | None, x: float | None, logger: Logger) -> None:
    """
    Set the neutral impedance given by a table.

    Interpretation: where only one part is given the other is 0, as in pandapower, which fills the missing one with 0
    (pd2ppc_zero.py).

    :param device: Machine, transformer or winding to fill
    :param r_name: Name of its resistance property
    :param x_name: Name of its reactance property
    :param r: Resistance (Ohm), None when the table has none
    :param x: Reactance (Ohm), None when the table has none
    :param logger: Logger
    """
    if r is None and x is None:
        pass
    else:
        set_neutral_impedance(device=device, r_name=r_name, x_name=x_name, r=0.0 if r is None else r,
                              x=0.0 if x is None else x, logger=logger)


def set_transformer_neutrals(row: pd.Series, sides: Dict[str, Tuple[dev.Transformer2W, str]], logger: Logger) -> None:
    """
    Set the neutral impedance of the windings of a transformer, in Ohm of their own side.

    A column of a side (rn_hv_ohm, xn_hv_ohm...) goes to that side. rn_ohm and xn_ohm go to the earthed winding of
    the vector group.

    Interpretation: when the vector group earths several windings, rn_ohm and xn_ohm do not say which is theirs, and
    the neutrals are left without data. A side that the vector group does not earth is also left without data.

    :param row: Row of the table trafo or trafo3w
    :param sides: Device and side, "f" or "t", of each winding, from high to low voltage
    :param logger: Logger
    """
    group = row.get("vector_group", None)
    windings = re.findall("yn|zn|y|z|d", re.sub("[0-9]", "", group).lower()) if isinstance(group, str) else list()
    is_known: bool = len(windings) == len(sides)
    earthed = [name for name, winding in zip(sides, windings) if is_known and winding in ("yn", "zn")]

    for name, (device, end) in sides.items():
        r = get_given_number(row, f"rn_{name}_ohm")
        x = get_given_number(row, f"xn_{name}_ohm")
        if r is None and x is None and earthed == [name]:
            r = get_given_number(row, "rn_ohm")
            x = get_given_number(row, "xn_ohm")
        else:
            pass

        if not is_known or name in earthed:
            set_given_neutral(device=device, r_name="Rn_" + end, x_name="Xn_" + end, r=r, x=x, logger=logger)
        elif r or x:
            logger.add_warning("Neutral impedance of a winding that is not earthed, left without data",
                               device=str(row["name"]), device_property=f"rn_{name}_ohm, xn_{name}_ohm",
                               value=f"{r}, {x}")
        else:
            pass

    if len(earthed) > 1 and (get_given_number(row, "rn_ohm") or get_given_number(row, "xn_ohm")):
        logger.add_warning("Neutral impedance without its winding, left without data", device=str(row["name"]),
                           device_property="rn_ohm, xn_ohm", value=str(group))
    else:
        pass


class Panda2VeraGrid:
    __slots__ = (
        "logger",
        "panda_dict",
        "panda_net",
        "fBase",
        "load_scale",
    )

    def __init__(self, file_or_net: str | "pandapowerNet", logger: Logger | None = None):
        """
        Initialize
        :param file_or_net: PandaPower file name or pandapowerNet
        """
        self.logger = logger if logger is not None else Logger()

        self.panda_dict: Dict[str, Dict[int, ALL_DEV_TYPES]] = dict()

        if PANDAPOWER_AVAILABLE:
            if isinstance(file_or_net, str):
                if file_or_net.endswith(".p"):
                    self.panda_net: pandapowerNet = from_pickle(file_or_net)
                elif file_or_net.endswith(".sqlite"):
                    self.panda_net: pandapowerNet = tolerant_from_pandapower_sqlite(file_or_net)
                elif file_or_net.endswith(".json"):
                    self.panda_net: pandapowerNet = from_json(file_or_net)
                    if isinstance(self.panda_net.bus, dict):
                        # Pandas 3 writes DataFrame signatures as "pandas"; older pandapower expects this module.
                        with open(file_or_net, "r", encoding="utf-8") as file_pointer:
                            json_data: dict = json.load(file_pointer)
                        network_data: dict = json_data.get("_object", dict())
                        for table_data in network_data.values():
                            if (isinstance(table_data, dict)
                                    and table_data.get("_module", None) == "pandas"
                                    and table_data.get("_class", None) == "DataFrame"):
                                table_data["_module"] = "pandas.core.frame"
                            else:
                                pass
                        self.panda_net = json.loads(json.dumps(json_data), cls=PPJSONDecoder)
                    else:
                        pass
                elif file_or_net.endswith(".xlsx"):
                    try:
                        self.panda_net: pandapowerNet = from_excel(file_or_net)
                    except KeyError:
                        excel_tables: dict[str, pd.DataFrame] = pd.read_excel(
                            file_or_net, sheet_name=None, index_col=0, engine="openpyxl",
                        )
                        self.panda_net = pandapower_from_tables_without_geo_decoder(excel_tables)
                else:
                    raise Exception("Don't know what to do with this PandaPower file :/")

            elif isinstance(file_or_net, pandapowerNet):
                self.panda_net: pandapowerNet = file_or_net
            else:
                raise Exception(f"The argument is not recognized as a Pandapower net or file :/ {file_or_net}")

            self.logger.add_info("This seems to be a pandapower file")
            self.fBase = self.panda_net.f_hz
            Sbase = self.panda_net.sn_mva if self.panda_net.sn_mva > 0.0 else 100.0
            self.load_scale = 1 / Sbase  # To handle the terrible practice of pandapower to use Sbase to represent kW
        else:
            self.panda_net = None
            self.fBase = 50.0
            self.load_scale = 1
            self.logger.add_error(f"Pandapower unavailable: {PANDAPOWER_UNAVAILABLE_REASON}")

    def register(self, panda_type: str, panda_code: int, api_obj: ALL_DEV_TYPES):
        """
        Register a panda object and it's associated VeraGrid object
        :param panda_type: table name
        :param panda_code: index key
        :param api_obj: VeraGrid object
        """
        d = self.panda_dict.get(panda_type, None)

        if d is None:
            self.panda_dict[panda_type] = {panda_code: api_obj}
        else:
            p = d.get(panda_code, None)
            if p is None:
                d[panda_code] = api_obj
            else:
                self.logger.add_error("Panda index repeated", device_class=panda_type, value=panda_code)

    def get_api_object_by_registry(self, panda_type: str, panda_code: int) -> ALL_DEV_TYPES | None:
        """
        Get a previously registered veragrid object from a pandapower table-key
        :param panda_type: table name
        :param panda_code: index key
        :return: VeraGrid object
        """
        d = self.panda_dict.get(panda_type, None)

        if d is None:
            return None
        else:
            return d.get(panda_code, None)

    def parse_buses(self, grid: dev.MultiCircuit) -> Dict[str | int, dev.Bus]:
        """
        Add buses to the VeraGrid grid based on Pandapower data
        :param grid: MultiCircuit grid
        :return: PP row name or index to VeraGrid Bus object
        """
        bus_dictionary: Dict[str | int, dev.Bus] = dict()

        for idx, row in self.panda_net.bus.iterrows():
            elm = dev.Bus(
                name=row['name'],
                Vnom=row['vn_kv'],
                code=idx,
                vmin=row['min_vm_pu'] if 'min_vm_pu' in row else 0.9,
                vmax=row['max_vm_pu'] if 'max_vm_pu' in row else 1.1,
                active=bool(row['in_service']),
                # idtag=row.get('uuid', None)  # uuids can be repeated and mess things up
            )

            elm.rdfid = row.get('uuid', elm.idtag)

            grid.add_bus(elm)  # Add the row to the VeraGrid grid

            # add the entry bu name in the buses dict
            if row['name'] in bus_dictionary:
                self.logger.add_error("Repeated bus name", value=row['name'])
            else:
                bus_dictionary[row['name']] = elm

            # add also the entry by idx
            bus_dictionary[idx] = elm

            self.register(panda_type="bus", panda_code=idx, api_obj=elm)

        return bus_dictionary

    def parse_external_grids(self, grid: dev.MultiCircuit, bus_dictionary: Dict[str, dev.Bus]):
        """
        Add external grid (slack bus) generators to the VeraGrid grid
        :param grid: MultiCircuit grid
        :param bus_dictionary:
        :return:
        """

        for idx, row in self.panda_net.ext_grid.iterrows():
            if row["in_service"]:
                bus = bus_dictionary[row['bus']]
                elm = dev.ExternalGrid(
                    name=row['name'],
                    code=idx,
                    Vm=row['vm_pu'],
                    mode=ExternalGridMode.VD,
                    idtag=row.get('uuid', None)
                )

                elm.rdfid = row.get('uuid', elm.idtag)

                self.set_external_grid_short_circuit_data(elm=elm, row=row, vnom=bus.Vnom)

                grid.add_external_grid(bus, elm)

                self.register(panda_type="ext_grid", panda_code=idx, api_obj=elm)

    def set_external_grid_short_circuit_data(self, elm: dev.ExternalGrid, row: pd.Series, vnom: float) -> None:
        """
        Set the IEC 60909 data of an external grid.

        Interpretation: the voltage of the short-circuit power is the nominal voltage of the connection bus.

        :param elm: External grid to fill
        :param row: Row of the table ext_grid
        :param vnom: Nominal voltage of its bus (kV)
        """
        for case in ("max", "min"):
            power = get_given_number(row, f"s_sc_{case}_mva")
            rx = get_given_number(row, f"rx_{case}")
            r0x0 = get_given_number(row, f"r0x0_{case}")
            x0x = get_given_number(row, f"x0x_{case}")
            set_short_circuit_value(device=elm, prop_name="Ikq_" + case, logger=self.logger,
                                    value=power / (math.sqrt(3.0) * vnom) if power is not None and vnom > 0.0 else None)
            set_short_circuit_value(device=elm, prop_name="RX_" + case, logger=self.logger, zero_is_data=True, value=rx)
            set_short_circuit_value(device=elm, prop_name="R0X0_" + case, logger=self.logger, zero_is_data=True,
                                    value=r0x0)
            if x0x is not None and rx is not None and r0x0 is not None:
                # pandapower gives X0/X1, and the device holds the ratio of the magnitudes
                set_short_circuit_value(device=elm, prop_name="Z0Z1_" + case, logger=self.logger,
                                        value=x0x * math.hypot(1.0, r0x0) / math.hypot(1.0, rx))
            elif x0x is not None:
                self.logger.add_warning("X0/X1 without both R/X ratios, Z0/Z1 left without data", device=elm.name,
                                        device_class=elm.device_type.value, device_property=f"x0x_{case}", value=x0x)
            else:
                pass

    def set_generator_short_circuit_data(self, elm: dev.Generator, row: pd.Series) -> None:
        """
        Set the IEC 60909 data of a generator. The subtransient reactance is left without data: it is in p.u. of
        sn_mva, which the importer does not read.

        :param elm: Generator to fill
        :param row: Row of the table gen
        """
        set_short_circuit_value(device=elm, prop_name="Vnom", logger=self.logger,
                                value=get_given_number(row, "vn_kv"))
        set_short_circuit_value(device=elm, prop_name="Pfnom", logger=self.logger, maximum=1.0,
                                value=get_given_number(row, "cos_phi"))
        set_short_circuit_value(device=elm, prop_name="Rg", logger=self.logger, zero_is_data=True,
                                value=get_given_number(row, "rdss_ohm"))
        set_short_circuit_value(device=elm, prop_name="Vreg_range", logger=self.logger,
                                value=get_given_number(row, "pg_percent"))
        # r0 and x0 are not imported, so R0 and X0 have no neutral to take out
        set_given_neutral(device=elm, r_name="Rn", x_name="Xn", r=get_given_number(row, "rn_ohm"),
                          x=get_given_number(row, "xn_ohm"), logger=self.logger)

    def set_unit_transformers(self) -> None:
        """
        Set the transformer of each power station unit, once generators and transformers exist.
        """
        for idx, row in self.panda_net.gen.iterrows():
            generator = self.get_api_object_by_registry(panda_type="gen", panda_code=idx)
            code = get_given_number(row, "power_station_trafo")
            if generator is not None and code is not None:
                transformer = self.get_api_object_by_registry(panda_type="trafo", panda_code=code)
                if transformer is not None:
                    generator.unit_transformer = transformer
                else:
                    self.logger.add_warning("Power station transformer not found", device=generator.name,
                                            device_property="power_station_trafo", value=code)
            else:
                pass

    def parse_loads(self, grid: dev.MultiCircuit, bus_dictionary: Dict[str, dev.Bus]):
        """
        Add loads to the VeraGrid grid based on Pandapower data
        :param grid: MultiCircuit grid
        :param bus_dictionary:
        """

        for idx, row in self.panda_net.load.iterrows():
            if row["in_service"]:
                bus = bus_dictionary[row['bus']]
                elm = dev.Load(
                    name=row['name'],
                    code=idx,
                    P=row['p_mw'] * self.load_scale,
                    Q=row['q_mvar'] * self.load_scale,
                    idtag=row.get('uuid', None)
                )

                elm.rdfid = row.get('uuid', elm.idtag)

                grid.add_load(bus=bus, api_obj=elm)

                self.register(panda_type="load", panda_code=idx, api_obj=elm)

    def parse_shunts(self, grid: dev.MultiCircuit, bus_dictionary: Dict[str, dev.Bus]):
        """
        Add shunts to the VeraGrid grid based on Pandapower data
        :param grid: MultiCircuit grid
        :param bus_dictionary:
        """
        for idx, row in self.panda_net.shunt.iterrows():
            bus = bus_dictionary[row['bus']]
            elm = dev.Shunt(
                name=row['name'],
                code=idx,
                G=row["p_mw"] * self.load_scale,
                B=row["q_mvar"] * self.load_scale,
                idtag=row.get('uuid', None)
            )

            elm.rdfid = row.get('uuid', elm.idtag)

            grid.add_shunt(bus=bus, api_obj=elm)

            self.register(panda_type="shunt", panda_code=idx, api_obj=elm)

    def parse_lines(self, grid: dev.MultiCircuit, bus_dictionary: Dict[str, dev.Bus]):
        """
        Add lines (conductors) to the VeraGrid grid
        :param grid: MultiCircuit grid
        :param bus_dictionary:
        """

        for idx, row in self.panda_net.line.iterrows():
            bus1 = bus_dictionary[row['from_bus']]
            bus2 = bus_dictionary[row['to_bus']]

            elm = dev.Line(
                bus_from=bus1,
                bus_to=bus2,
                name=row['name'],
                code=idx,
                active=bool(row['in_service']),
                idtag=row.get('uuid', None)
            )

            elm.rdfid = row.get('uuid', elm.idtag)

            elm.fill_design_properties(
                r_ohm=row['r_ohm_per_km'],
                x_ohm=row['x_ohm_per_km'],
                c_nf=row['c_nf_per_km'],
                length=row['length_km'],
                Imax=row.get('max_i_ka', 10.0),  # max_i_ka might not be there...
                freq=grid.fBase,
                Sbase=grid.Sbase,
                apply_to_profile=False
            )

            # Uncomment the following lines if line activation status is needed
            #            if (self.lines[self.lines['id'] == idx]['Enabled'].values[0] == False):
            #                line.active = False
            grid.add_line(elm)

            self.register(panda_type="line", panda_code=idx, api_obj=elm)

    def parse_impedances(self, grid: dev.MultiCircuit, bus_dictionary: Dict[str, dev.Bus]):
        """
        Add impedances to the VeraGrid grid
        :param grid: MultiCircuit grid
        :param bus_dictionary:
        :return:
        """
        mult = 1.6  # Multiplicative factor for impedance

        # Add impedance elements to the VeraGrid grid
        for idx, row in self.panda_net.impedance.iterrows():
            bus1 = bus_dictionary[row['from_bus']]
            bus2 = bus_dictionary[row['to_bus']]

            # Calculate base impedance
            zbase = math.pow((self.panda_net.bus.loc[row['from_bus'], 'vn_kv']), 2) / grid.Sbase
            ru = row.rft_pu * row.sn_mva / zbase * mult
            xu = row.xft_pu * row.sn_mva / zbase * mult

            elm = dev.SeriesReactance(
                bus_from=bus1,
                bus_to=bus2,
                name=row['name'],
                code=idx,
                r=ru,
                x=xu,
                idtag=row.get('uuid', None)
            )

            elm.rdfid = row.get('uuid', elm.idtag)

            grid.add_series_reactance(elm)

            self.register(panda_type="impedance", panda_code=idx, api_obj=elm)

    def parse_storage(self, grid: dev.MultiCircuit, bus_dictionary: Dict[str, dev.Bus]):
        """
        Add storages to the VeraGrid grid
        :param grid: MultiCircuit grid
        :param bus_dictionary:
        :return:
        """

        for idx, row in self.panda_net.storage.iterrows():
            bus = bus_dictionary[row['bus']]
            elm = dev.Battery(
                code=idx,
                Pmin=row['min_p_mw'],
                Pmax=row['max_p_mw'],
                Qmin=row['min_q_mvar'],
                Qmax=row['max_q_mvar'],
                Sbase=row['sn_mva'],
                Enom=row['max_e_mwh'],
                active=row['in_service'],
                soc=row['soc_percent'],
                idtag=row.get('uuid', None)
            )

            elm.rdfid = row.get('uuid', elm.idtag)

            grid.add_battery(bus=bus, api_obj=elm)  # Add battery to the grid

            self.register(panda_type="storage", panda_code=idx, api_obj=elm)

    def parse_generators(self, grid: dev.MultiCircuit, bus_dictionary: Dict[str, dev.Bus]):
        """
        Add synchronous generators (row) to the VeraGrid grid
        :param grid: MultiCircuit grid
        :param bus_dictionary:
        :return:
        """

        for idx, row in self.panda_net.gen.iterrows():
            if row["in_service"]:
                bus = bus_dictionary[row['bus']]
                elm = dev.Generator(
                    name=row['name'],
                    code=idx,
                    P=row['p_mw'] * self.load_scale,
                    control_mode=GeneratorControlMode.V,
                    idtag=row.get('uuid', None),
                    vset=row["vm_pu"]
                )

                elm.rdfid = row.get('uuid', elm.idtag)

                self.set_generator_short_circuit_data(elm=elm, row=row)

                grid.add_generator(bus=bus, api_obj=elm)  # Add generator to the grid

                self.register(panda_type="gen", panda_code=idx, api_obj=elm)

    def parse_static_generators(self, grid: dev.MultiCircuit, bus_dictionary: Dict[str, dev.Bus]):
        """
        Add synchronous generators (row) to the VeraGrid grid
        :param grid: MultiCircuit grid
        :param bus_dictionary:
        :return:
        """

        for idx, row in self.panda_net.sgen.iterrows():
            if row["in_service"]:
                bus = bus_dictionary[row['bus']]
                elm = dev.StaticGenerator(
                    name=row['name'],
                    code=idx,
                    P=row['p_mw'] * self.load_scale,
                    Q=row["q_mvar"],
                    active=row['in_service'],
                    idtag=row.get('uuid', None)
                )

                elm.rdfid = row.get('uuid', elm.idtag)

                grid.add_static_generator(bus=bus, api_obj=elm)  # Add generator to the grid

                self.register(panda_type="sgen", panda_code=idx, api_obj=elm)

    def parse_transformers(self, grid: dev.MultiCircuit, bus_dictionary: Dict[str, dev.Bus]):
        """
        Add transformers to the VeraGrid grid
        :param grid: MultiCircuit grid
        :param bus_dictionary:
        """

        for idx, row in self.panda_net.trafo.iterrows():
            bus1 = bus_dictionary[row['hv_bus']]
            bus2 = bus_dictionary[row['lv_bus']]
            elm = dev.Transformer2W(
                bus_from=bus1,
                bus_to=bus2,
                name=row["name"],
                code=idx,
                HV=row['vn_hv_kv'],
                LV=row['vn_lv_kv'],
                nominal_power=row['sn_mva'],
                rate=row['sn_mva'],
                idtag=row.get('uuid', None),
            )
            elm.rdfid = row.get('uuid', elm.idtag)
            # --- Derived values ---

            mf, mt = elm.get_virtual_taps()
            if not (0.9 <= mf <= 1.1):
                self.logger.add_warning("Virtual tap 'from' out of bounds, possible transformer data error", value=mf)

            if not (0.9 <= mt <= 1.1):
                self.logger.add_warning("Virtual tap 'to' out of bounds, possible transformer data error", value=mt)

            # see: https://pandapower.readthedocs.io/en/latest/elements/trafo.html#trafo
            Pcu = row.get("vkr_percent", 0.0) / 100 * row["sn_mva"] * 1000  # copper losses in kW
            Pfe = row.get("pfe_kw", 0.0)  # iron losses in kW
            I0 = row.get('i0_percent', 0.0)  # no-load current in %
            Vsc = row.get("vk_percent", 0.0)  # short-circuit voltage (%)

            elm.fill_design_properties(
                Pcu=Pcu,
                Pfe=Pfe,
                I0=I0,
                Vsc=Vsc,
                Sbase=grid.Sbase
            )

            tc = self.extract_tap_changers(row)
            if tc is not None:
                elm.tap_changer = tc

            set_transformer_neutrals(row=row, sides={"hv": (elm, "f"), "lv": (elm, "t")}, logger=self.logger)

            grid.add_transformer2w(elm)

            self.register(panda_type="trafo", panda_code=idx, api_obj=elm)

    def extract_tap_changers(self, row) -> dev.TapChanger | None:
        """
            # Tap changer mapping (pandapower → GridCal)
            #
            # Ratio + tap_step_percent only:
            #   dV = tap_step_percent / 100
            #   asymmetry_angle = 0°
            #
            # Ratio + tap_step_percent + tap_step_degree (cross regulator):
            #   δu = tap_step_percent / 100
            #   α = tap_step_degree  (phase shift per tap, deg)
            #
            #   Conversion (UCTE):
            #     tan(α) = (δu · sinΘ) / (1 + δu · cosΘ)
            #     ⇒ Θ = α + arcsin(sin(α) / δu)
            #
            #   If ``δu = 0`` or ``|sin(α)| > δu``:
            #     Fallback → treat as Ideal phase shifter:
            #       dV = 0
            #       asymmetry_angle = α
            #
            # Symmetrical:
            #   dV = tap_step_percent / 100
            #   asymmetry_angle = 90°
            #
            # Ideal:
            #   dV = 0
            #   asymmetry_angle = tap_step_degree For "Symmetrical" and "Ideal", mapping stays as before.
        """
        tap_changer_type = row.get("tap_changer_type", None)
        dV = 0.0
        asymmetry_angle = 0.0
        tc_type = TapChangerTypes.NoRegulation
        if (tap_changer_type is not None and pd.notna(tap_changer_type)
                and pd.notna(row.get("tap_neutral", None))
                and pd.notna(row.get("tap_min", None))
                and pd.notna(row.get("tap_max", None))
                and pd.notna(row.get("tap_pos", None))):
            if tap_changer_type == "Ratio":
                # Longitudinal regulator
                dV = row['tap_step_percent'] / 100.0
                asymmetry_angle = 0.0
                tc_type = TapChangerTypes.VoltageRegulation

                # Check if cross regulator (with angle)
                if "tap_step_degree" in row and row["tap_step_degree"] != 0.0:
                    alpha = np.deg2rad(row["tap_step_degree"])  # pandapower phase shift α [rad]
                    if dV > 0 and abs(np.sin(alpha)) <= dV:
                        # Convert α -> Θ (GridCal asymmetry_angle)
                        theta = alpha + np.arcsin(np.sin(alpha) / dV)
                        asymmetry_angle = np.rad2deg(theta)
                        tc_type = TapChangerTypes.Asymmetrical
                    else:
                        # fallback: cannot map with given dV, treat as ideal angle shifter
                        asymmetry_angle = row["tap_step_degree"]
                        dV = 0.0
                        tc_type = TapChangerTypes.Asymmetrical

            elif tap_changer_type == "Symmetrical":
                dV = row['tap_step_percent'] / 100.0
                asymmetry_angle = 90.0
                tc_type = TapChangerTypes.Symmetrical

            elif tap_changer_type == "Ideal":
                dV = 0.0
                tc_type = TapChangerTypes.Asymmetrical
                asymmetry_angle = row.get("tap_step_degree", 90.0)  # default to 90° if missing

            else:
                tc_type = TapChangerTypes.NoRegulation
                dV = 0.0
                asymmetry_angle = 90.0

            # Build GridCal TapChanger
            tap_changer = dev.TapChanger(
                total_positions=row['tap_max'] - row['tap_min'] + 1,
                neutral_position=row['tap_neutral'],
                normal_position=row['tap_pos'],
                dV=dV,
                asymmetry_angle=asymmetry_angle,
                tc_type=tc_type
            )
            # Interpretation: oltc is False by default, so False does not say that the changer is off load
            on_load = row.get("oltc", None)
            tap_changer.switching = get_tap_changer_switching(
                on_load=True if pd.notna(on_load) and bool(on_load) else None
            )
            return tap_changer
        else:
            if tap_changer_type is not None and pd.notna(tap_changer_type):
                self.logger.add_warning("Pandapower tap changer has incomplete position data", device=str(row.name))
            else:
                pass
            return None

    def parse_transformers3W(self, grid: dev.MultiCircuit, bus_dictionary: Dict[str, dev.Bus]):
        """
        Add 3W transformers to the VeraGrid grid
        :param grid: MultiCircuit grid
        :param bus_dictionary:
        """

        for idx, row in self.panda_net.trafo3w.iterrows():
            bus_hv = bus_dictionary[row['hv_bus']]
            bus_mv = bus_dictionary[row['mv_bus']]
            bus_lv = bus_dictionary[row['lv_bus']]
            # Nominal voltages
            V1, V2, V3 = row.vn_hv_kv, row.vn_mv_kv, row.vn_lv_kv

            # Ratings (if available, else default to 100 MVA)
            Sn1 = getattr(row, "sn_hv_mva", grid.Sbase)
            Sn2 = getattr(row, "sn_mv_mva", grid.Sbase)
            Sn3 = getattr(row, "sn_lv_mva", grid.Sbase)

            # Build transformer
            elm = dev.Transformer3W(
                idtag=str(row.uuid),
                code=str(idx),
                name=str(row.name),
                bus1=bus_hv,
                bus2=bus_mv,
                bus3=bus_lv,
                V1=V1, V2=V2, V3=V3,
                r12=0.0, r23=0.0, r31=0.0,  # will be recomputed
                x12=0.0, x23=0.0, x31=0.0,
                rate12=Sn1, rate23=Sn2, rate31=Sn3,
            )
            elm.rdfid = row.get('uuid', elm.idtag)
            # --- Derived values ---
            # Copper losses [kW] and short-circuit voltages [%]

            Pfe = row.get("pfe_kw", 0.0)  # iron losses in kW
            I0 = row.get('i0_percent', 0.0)

            # short-circuit voltage (%)
            Vsc12 = row.get("vk_hv_percent", 0.0)
            Vsc23 = row.get("vk_mv_percent", 0.0)
            Vsc31 = row.get("vk_lv_percent", 0.0)

            # see: https://pandapower.readthedocs.io/en/latest/elements/trafo.html#trafo
            Pcu12 = row.get("vkr_hv_percent", 0.0) / 100.0 * Sn1 * 1000.0  # copper losses in kW
            Pcu23 = row.get("vkr_mv_percent", 0.0) / 100.0 * Sn2 * 1000.0  # copper losses in kW
            Pcu31 = row.get("vkr_lv_percent", 0.0) / 100.0 * Sn3 * 1000.0  # copper losses in kW

            # Fill design values (VeraGrid computes r,x from % values)
            elm.fill_from_design_values(
                V1=V1, V2=V2, V3=V3,
                Sn1=Sn1, Sn2=Sn2, Sn3=Sn3,
                Pcu12=Pcu12, Pcu23=Pcu23, Pcu31=Pcu31,
                Vsc12=Vsc12, Vsc23=Vsc23, Vsc31=Vsc31,
                Pfe=Pfe, I0=I0, Sbase=grid.Sbase,
            )

            tc = self.extract_tap_changers(row)
            if tc is not None:
                elm.winding1.tap_changer = tc

            # the external side of a winding is its from side
            set_transformer_neutrals(row=row, sides={"hv": (elm.winding1, "f"), "mv": (elm.winding2, "f"),
                                                     "lv": (elm.winding3, "f")}, logger=self.logger)

            grid.add_transformer3w(elm)

            self.register(panda_type="trafo3w", panda_code=idx, api_obj=elm)

    def parse_switches(self, grid: dev.MultiCircuit, bus_dictionary: Dict[str | int, dev.Bus]):
        """
        See: https://pandapower.readthedocs.io/en/latest/elements/switch.html
        :param grid: MultiCircuit grid
        :param bus_dictionary:
        :return:
        """

        # Add switches to the VeraGrid grid
        for idx, switch_row in self.panda_net.switch.iterrows():

            # Identify the first bus in the switch
            bus_from = bus_dictionary[switch_row['bus']]
            k = int(switch_row['element'])

            if switch_row['et'] == 'b':  # Bus-to-bus switch

                if k < grid.get_bus_number():
                    # Get the second bus directly
                    bus_to = bus_dictionary[k]

                    # Create the switch as a normal branch in VeraGrid
                    switch_branch = dev.Switch(
                        bus_from=bus_from,
                        bus_to=bus_to,
                        name=f"Switch_{switch_row['et']}_{switch_row['element']}",
                        code=idx,
                        active=switch_row['closed'],
                    )
                    switch_branch.rdfid = switch_row.get("uuid", "")
                    grid.add_switch(switch_branch)
                    self.register(panda_type="switch", panda_code=idx, api_obj=switch_branch)
                else:
                    self.logger.add_error("Switch referencing to bus out of bounds", value=k, device=f"switch {idx}")

            elif switch_row['et'] == 'l':  # switch between bus and line

                if k < grid.get_lines_number():

                    # Create the auxiliary bus if it doesn't exist
                    bus_to = dev.Bus(name=f"switch {idx} bus",
                                     Vnom=bus_from.Vnom)
                    grid.add_bus(bus_to)

                    branch = grid.lines[k]

                    if branch.bus_from == bus_from:
                        branch.bus_from = bus_to
                    elif branch.bus_to == bus_from:
                        branch.bus_to = bus_to
                    else:
                        self.logger.add_error("Disconnected switch", device=f"switch of transformer {branch.name}")

                    # Create the switch as a normal branch in VeraGrid
                    switch_branch = dev.Switch(
                        bus_from=bus_from,
                        bus_to=bus_to,
                        name=f"switch of line {branch.name}",
                        code=idx,
                        active=switch_row['closed'],
                    )
                    switch_branch.rdfid = switch_row.get("uuid", "")
                    grid.add_switch(switch_branch)
                    self.register(panda_type="switch", panda_code=idx, api_obj=switch_branch)
                else:
                    self.logger.add_error("Switch referencing to line out of bounds", value=k, device=f"switch {idx}")

            elif switch_row['et'] == 't':  # switch between bus and transformer

                if k < grid.get_transformers2w_number():

                    branch = grid.transformers2w[k]

                    # Create the auxiliary bus if it doesn't exist
                    bus_to = dev.Bus(name=f"switch {idx} bus",
                                     Vnom=bus_from.Vnom)
                    grid.add_bus(bus_to)

                    if branch.bus_from == bus_from:
                        branch.bus_from = bus_to
                    elif branch.bus_to == bus_from:
                        branch.bus_to = bus_to
                    else:
                        self.logger.add_error("Disconnected switch", device=f"switch of transformer {branch.name}")

                    # Create the switch as a normal branch in VeraGrid
                    switch_branch = dev.Switch(
                        bus_from=bus_from,
                        bus_to=bus_to,
                        name=f"switch of transformer {branch.name}",
                        code=idx,
                        active=switch_row['closed'],
                    )
                    switch_branch.rdfid = switch_row.get("uuid", "")
                    grid.add_switch(switch_branch)
                    self.register(panda_type="switch", panda_code=idx, api_obj=switch_branch)

                else:
                    self.logger.add_error("Switch referencing to transformer out of bounds",
                                          value=k, device=f"switch {idx}")

            else:
                self.logger.add_warning("TR3 switch not implemented", device=f"switch {idx}")

    def parse_measurements(self, grid: dev.MultiCircuit):
        """

        :param grid:
        :return:
        """
        df: pd.DataFrame | None = self.panda_net.get("measurement", None)
        if df is not None:
            for i, row in df.iterrows():
                name = row['name']
                m_tpe = row['measurement_type']  # v, va, p, q, i

                # bus, line, transformer, transformer3w, load, sgen, static_generator, ward, xward, external_grid
                elm_tpe = row['element_type']
                idx = row['element']  # index
                val = row['value']
                std = row['std_dev']
                side = row['side']

                api_object = self.get_api_object_by_registry(panda_type=elm_tpe, panda_code=idx)

                if api_object is not None:

                    if elm_tpe == 'bus':

                        if m_tpe == 'v':
                            grid.add_vm_measurement(dev.VmMeasurement(
                                value=val,
                                uncertainty=std,
                                api_obj=api_object,
                                name=name)
                            )
                        elif m_tpe == "va":
                            grid.add_va_measurement(dev.VaMeasurement(value=val, uncertainty=std, api_obj=api_object,
                                                                      name=name))
                        elif m_tpe == 'p':
                            grid.add_pi_measurement(dev.PiMeasurement(
                                value=val,
                                uncertainty=std,
                                api_obj=api_object,
                                name=name)
                            )
                        elif m_tpe == 'q':
                            grid.add_qi_measurement(dev.QiMeasurement(
                                value=val,
                                uncertainty=std,
                                api_obj=api_object,
                                name=name)
                            )
                        elif m_tpe == 'i':
                            vnom = api_object.Vnom if isinstance(api_object, dev.Bus) else 1.0
                            ibase = grid.Sbase / (vnom * math.sqrt(3))
                            value = val / ibase  # Convert kA to pu
                            grid.add_if_measurement(
                                dev.IfMeasurement(
                                    value=value,
                                    uncertainty=std,
                                    api_obj=api_object,
                                    name=name
                                )
                            )
                        else:
                            self.logger.add_warning(f"PandaPower {m_tpe} measurement not implemented")

                    elif elm_tpe in ['load', 'gen', 'sgen', 'shunt']:

                        if m_tpe == 'v':
                            grid.add_vm_measurement(dev.VmMeasurement(
                                value=val,
                                uncertainty=std,
                                api_obj=api_object.bus,
                                name=name)
                            )
                        elif m_tpe == "va":
                            grid.add_va_measurement(dev.VaMeasurement(value=val, uncertainty=std, api_obj=api_object,
                                                                      name=name))
                        elif m_tpe == 'p':
                            grid.add_pi_measurement(dev.PiMeasurement(
                                value=val,
                                uncertainty=std,
                                api_obj=api_object.bus,
                                name=name)
                            )
                        elif m_tpe == 'q':
                            grid.add_qi_measurement(dev.QiMeasurement(
                                value=val,
                                uncertainty=std,
                                api_obj=api_object.bus,
                                name=name)
                            )
                        elif m_tpe == 'i':
                            vnom = api_object.bus.Vnom if api_object.bus is not None else 1.0
                            ibase = grid.Sbase / (vnom * math.sqrt(3))
                            value = val / ibase  # Convert kA to pu
                            grid.add_if_measurement(
                                dev.IfMeasurement(
                                    value=value,
                                    uncertainty=std,
                                    api_obj=api_object,
                                    name=name
                                ))
                        else:
                            self.logger.add_warning(f"PandaPower {m_tpe} measurement not implemented")

                    elif elm_tpe in ['line', 'impedance', 'trafo', 'trafo3w']:
                        if m_tpe == 'p':
                            if side == 1 or side == 'from' or side == "hv":
                                if elm_tpe == "trafo3w":
                                    grid.add_pf_measurement(dev.PfMeasurement(
                                        value=val * self.load_scale,
                                        uncertainty=std,
                                        api_obj=api_object.winding1,
                                        name=name
                                    ))
                                else:
                                    grid.add_pf_measurement(dev.PfMeasurement(
                                        value=val * self.load_scale,
                                        uncertainty=std,
                                        api_obj=api_object,
                                        name=name
                                    ))
                            elif side == 2 or side == 'to' or side == "lv":
                                if elm_tpe == "trafo3w":
                                    grid.add_pt_measurement(dev.PtMeasurement(
                                        value=val * self.load_scale,
                                        uncertainty=std,
                                        api_obj=api_object.winding3,  # winding3 corresponds to bus3 and LV side
                                        name=name
                                    ))
                                else:
                                    grid.add_pt_measurement(dev.PtMeasurement(
                                        value=val * self.load_scale,
                                        uncertainty=std,
                                        api_obj=api_object,
                                        name=name
                                    ))
                            elif side == "mv":  # for trafo3w MV side
                                grid.add_pt_measurement(dev.PtMeasurement(
                                    value=val * self.load_scale,
                                    uncertainty=std,
                                    api_obj=api_object.winding2,  # bus2 is MV and winding2
                                    name=name
                                ))

                        elif m_tpe == 'q':
                            if side == 1 or side == 'from' or side == "hv":
                                if elm_tpe == "trafo3w":
                                    grid.add_qf_measurement(dev.QfMeasurement(
                                        value=val * self.load_scale,
                                        uncertainty=std,
                                        api_obj=api_object.winding1,
                                        name=name
                                    ))
                                else:
                                    grid.add_qf_measurement(dev.QfMeasurement(
                                        value=val * self.load_scale,
                                        uncertainty=std,
                                        api_obj=api_object,
                                        name=name
                                    ))

                            elif side == 2 or side == 'to' or side == "lv":
                                if elm_tpe == "trafo3w":
                                    grid.add_qt_measurement(dev.QtMeasurement(
                                        value=val * self.load_scale,
                                        uncertainty=std,
                                        api_obj=api_object.winding3,
                                        name=name
                                    ))
                                else:
                                    grid.add_qt_measurement(dev.QtMeasurement(
                                        value=val * self.load_scale,
                                        uncertainty=std,
                                        api_obj=api_object,
                                        name=name
                                    ))
                            elif side == "mv":
                                grid.add_qt_measurement(dev.QtMeasurement(
                                    value=val * self.load_scale,
                                    uncertainty=std,
                                    api_obj=api_object.winding2,
                                    name=name
                                ))
                        elif m_tpe == "i":
                            if elm_tpe == 'trafo':
                                if side == 1 or side == "hv" or side == 'from':
                                    vnom = api_object.bus_from.Vnom if api_object.bus_from is not None else 1.0
                                    ibase = grid.Sbase / (vnom * math.sqrt(3))
                                    value = val / ibase  # Convert kA to pu
                                    grid.add_if_measurement(
                                        dev.IfMeasurement(
                                            value=value,
                                            uncertainty=std,
                                            api_obj=api_object,
                                            name=name
                                        ))
                                if side == 2 or side == "lv" or side == 'to':
                                    vnom = api_object.bus_to.Vnom if api_object.bus_to is not None else 1.0
                                    ibase = grid.Sbase / (vnom * math.sqrt(3))
                                    value = val / ibase  # Convert kA to pu
                                    grid.add_it_measurement(
                                        dev.ItMeasurement(
                                            value=value,
                                            uncertainty=std,
                                            api_obj=api_object,
                                            name=name
                                        ))
                            elif elm_tpe == 'trafo3w':
                                if side == 1 or side == "hv":
                                    vnom = api_object.bus1.Vnom if api_object.bus1 is not None else 1.0
                                    ibase = grid.Sbase / (vnom * math.sqrt(3))
                                    value = val / ibase  # Convert kA to pu
                                    grid.add_if_measurement(
                                        dev.IfMeasurement(
                                            value=value,
                                            uncertainty=std,
                                            api_obj=api_object.winding1,
                                            name=name
                                        ))
                                if side == 2 or side == "mv":
                                    vnom = api_object.bus2.Vnom if api_object.bus2 is not None else 1.0
                                    ibase = grid.Sbase / (vnom * math.sqrt(3))
                                    value = val / ibase  # Convert kA to pu
                                    grid.add_it_measurement(
                                        dev.ItMeasurement(
                                            value=value,
                                            uncertainty=std,
                                            api_obj=api_object.winding2,
                                            name=name
                                        ))
                                if side == 3 or side == "lv":
                                    vnom = api_object.bus3.Vnom if api_object.bus3 is not None else 1.0
                                    ibase = grid.Sbase / (vnom * math.sqrt(3))
                                    value = val / ibase  # Convert kA to pu
                                    grid.add_it_measurement(
                                        dev.ItMeasurement(
                                            value=value,
                                            uncertainty=std,
                                            api_obj=api_object.winding3,
                                            name=name
                                        ))
                            else:
                                if side == 1 or side == 'from':
                                    vnom = api_object.bus_from.Vnom if api_object.bus_from is not None else 1.0
                                    ibase = grid.Sbase / (vnom * math.sqrt(3))
                                    value = val / ibase  # Convert kA to pu
                                    grid.add_if_measurement(
                                        dev.IfMeasurement(
                                            value=value,
                                            uncertainty=std,
                                            api_obj=api_object,
                                            name=name
                                        ))
                                if side == 2 or side == "to":
                                    vnom = api_object.bus_to.Vnom if api_object.bus_to is not None else 1.0
                                    ibase = grid.Sbase / (vnom * math.sqrt(3))
                                    value = val / ibase  # Convert kA to pu
                                    grid.add_it_measurement(
                                        dev.ItMeasurement(
                                            value=value,
                                            uncertainty=std,
                                            api_obj=api_object,
                                            name=name
                                        ))

                        else:
                            self.logger.add_warning(f"PandaPower {m_tpe} measurement type not implemented for double "
                                                    f"pole elements")
                    else:
                        self.logger.add_warning(f"PandaPower {elm_tpe} measurement type not implemented")

    def get_multicircuit(self, convert_switches: bool = True) -> dev.MultiCircuit:
        """
        Get a VeraGrid Multi-circuit from a PandaPower grid
        :return: MultiCircuit
        """
        grid = dev.MultiCircuit()

        if self.panda_net is not None:
            # grid.Sbase = self.panda_net.sn_mva if self.panda_net.sn_mva > 0.0 else 100.0  # always, the pandapower
            # For pandaPower Sbase is crazily affecting only load scaling and not the impedances
            grid.Sbase = 100.0  # always, the pandapower scaling is handled in the conversions
            grid.fBase = self.panda_net.f_hz

            bus_dict = self.parse_buses(grid=grid)
            self.parse_lines(grid=grid, bus_dictionary=bus_dict)
            self.parse_impedances(grid=grid, bus_dictionary=bus_dict)
            self.parse_loads(grid=grid, bus_dictionary=bus_dict)
            self.parse_shunts(grid=grid, bus_dictionary=bus_dict)
            self.parse_external_grids(grid=grid, bus_dictionary=bus_dict)
            self.parse_storage(grid=grid, bus_dictionary=bus_dict)
            self.parse_generators(grid=grid, bus_dictionary=bus_dict)
            self.parse_static_generators(grid=grid, bus_dictionary=bus_dict)
            self.parse_transformers(grid=grid, bus_dictionary=bus_dict)
            self.parse_transformers3W(grid=grid, bus_dictionary=bus_dict)
            self.set_unit_transformers()

            if convert_switches:
                self.parse_switches(grid=grid, bus_dictionary=bus_dict)

            self.parse_measurements(grid=grid)

        return grid
