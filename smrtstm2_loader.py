import io
import json
import os
import struct
import xml.etree.ElementTree as ET
import zlib
from typing import Any, Callable, List, Optional

import numpy as np


class _NRBFReader:
    """Vollständiger MS-NRBF (.NET BinaryFormatter) Parser für SmartStim2-Sessions."""

    def __init__(self, data: bytes):
        self.buf = io.BytesIO(data)
        self.objects: dict[int, Any] = {}
        self.class_defs: dict[int, dict[str, Any]] = {}

    def _read_byte(self) -> int:
        b = self.buf.read(1)
        if not b:
            raise EOFError("Unerwartetes Dateiende im NRBF-Stream.")
        return b[0]

    def _read_bytes(self, n: int) -> bytes:
        d = self.buf.read(n)
        if len(d) != n:
            raise EOFError(f"Erwartet {n} Bytes, erhalten {len(d)} Bytes.")
        return d

    def _read_int32(self) -> int:
        return struct.unpack("<i", self._read_bytes(4))[0]

    def _read_uint32(self) -> int:
        return struct.unpack("<I", self._read_bytes(4))[0]

    def _read_int64(self) -> int:
        return struct.unpack("<q", self._read_bytes(8))[0]

    def _read_uint64(self) -> int:
        return struct.unpack("<Q", self._read_bytes(8))[0]

    def _read_int16(self) -> int:
        return struct.unpack("<h", self._read_bytes(2))[0]

    def _read_uint16(self) -> int:
        return struct.unpack("<H", self._read_bytes(2))[0]

    def _read_float(self) -> float:
        return struct.unpack("<f", self._read_bytes(4))[0]

    def _read_double(self) -> float:
        return struct.unpack("<d", self._read_bytes(8))[0]

    def _read_len_prefixed_string(self) -> str:
        length = 0
        shift = 0
        while True:
            b = self._read_byte()
            length |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        return self._read_bytes(length).decode("utf-8", errors="replace")

    def _read_primitive(self, ptype: int) -> Any:
        if ptype == 1:  # Boolean
            return bool(self._read_byte())
        if ptype == 2:  # Byte
            return self._read_byte()
        if ptype == 3:  # Char
            b0 = self._read_byte()
            if b0 < 0x80:
                return chr(b0)
            if (b0 & 0xE0) == 0xC0:
                return bytes([b0, self._read_byte()]).decode("utf-8", errors="replace")
            if (b0 & 0xF0) == 0xE0:
                return bytes([b0, self._read_byte(), self._read_byte()]).decode("utf-8", errors="replace")
            return bytes([b0, self._read_byte(), self._read_byte(), self._read_byte()]).decode(
                "utf-8", errors="replace"
            )
        if ptype in (5, 18):  # Decimal / String
            return self._read_len_prefixed_string()
        if ptype == 6:  # Double
            return self._read_double()
        if ptype == 7:  # Int16
            return self._read_int16()
        if ptype == 8:  # Int32
            return self._read_int32()
        if ptype in (9, 12):  # Int64 / TimeSpan
            return self._read_int64()
        if ptype == 10:  # SByte
            return struct.unpack("<b", self._read_bytes(1))[0]
        if ptype == 11:  # Single
            return self._read_float()
        if ptype in (13, 16):  # DateTime / UInt64
            return self._read_uint64()
        if ptype == 14:  # UInt16
            return self._read_uint16()
        if ptype == 15:  # UInt32
            return self._read_uint32()
        if ptype == 17:  # Null
            return None
        raise ValueError(f"Nicht unterstützter NRBF-Primitivtyp: {ptype}")

    def _read_type_spec(self, binary_type: int) -> tuple[str, Any]:
        if binary_type == 0:
            return ("Primitive", self._read_byte())
        if binary_type == 1:
            return ("String", None)
        if binary_type == 2:
            return ("Object", None)
        if binary_type == 3:
            return ("SystemClass", self._read_len_prefixed_string())
        if binary_type == 4:
            cname = self._read_len_prefixed_string()
            return ("Class", (cname, self._read_int32()))
        if binary_type == 5:
            return ("ObjectArray", None)
        if binary_type == 6:
            return ("StringArray", None)
        if binary_type == 7:
            return ("PrimitiveArray", self._read_byte())
        raise ValueError(f"Unbekannter NRBF-BinaryType: {binary_type}")

    def _read_class_info(self) -> tuple[int, str, List[str]]:
        obj_id = self._read_int32()
        name = self._read_len_prefixed_string()
        member_count = self._read_int32()
        member_names = [self._read_len_prefixed_string() for _ in range(member_count)]
        return obj_id, name, member_names

    def _read_member_type_info(self, member_count: int) -> List[tuple[int, tuple[str, Any]]]:
        btypes = [self._read_byte() for _ in range(member_count)]
        return list(zip(btypes, [self._read_type_spec(bt) for bt in btypes]))

    def _read_member_value(self, btype: int, spec: tuple[str, Any]) -> Any:
        if btype == 0:
            return self._read_primitive(spec[1])
        return self._read_record()

    def _read_class_members(self, obj_id: int, meta: dict[str, Any]) -> dict[str, Any]:
        inst: dict[str, Any] = {"__class__": meta["name"]}
        self.objects[obj_id] = inst
        for mname, (bt, sp) in zip(meta["members"], meta["types"]):
            inst[mname] = self._read_member_value(bt, sp)
        return inst

    def _read_record(self) -> Any:
        rt = self._read_byte()
        if rt == 0:  # SerializedStreamHeader
            return (
                "Header",
                self._read_int32(),
                self._read_int32(),
                self._read_int32(),
                self._read_int32(),
            )
        if rt == 1:  # ClassWithId
            obj_id = self._read_int32()
            meta_id = self._read_int32()
            return self._read_class_members(obj_id, self.class_defs[meta_id])
        if rt == 4:  # SystemClassWithMembersAndTypes
            obj_id, name, members = self._read_class_info()
            meta = {"name": name, "members": members, "types": self._read_member_type_info(len(members))}
            self.class_defs[obj_id] = meta
            return self._read_class_members(obj_id, meta)
        if rt == 5:  # ClassWithMembersAndTypes
            obj_id, name, members = self._read_class_info()
            types = self._read_member_type_info(len(members))
            lib_id = self._read_int32()
            meta = {"name": name, "members": members, "types": types, "lib_id": lib_id}
            self.class_defs[obj_id] = meta
            return self._read_class_members(obj_id, meta)
        if rt == 6:  # BinaryObjectString
            obj_id = self._read_int32()
            val = self._read_len_prefixed_string()
            self.objects[obj_id] = val
            return val
        if rt == 7:  # BinaryArray
            obj_id = self._read_int32()
            arr_type = self._read_byte()
            rank = self._read_int32()
            lengths = [self._read_int32() for _ in range(rank)]
            if arr_type in (3, 4, 5):
                _ = [self._read_int32() for _ in range(rank)]
            elem_bt = self._read_byte()
            elem_sp = self._read_type_spec(elem_bt)
            total = 1
            for l in lengths:
                total *= l
            arr: List[Any] = []
            self.objects[obj_id] = arr
            i = 0
            while i < total:
                pb = self.buf.tell()
                pk = self._read_byte()
                if pk == 13:
                    cnt = self._read_byte()
                    arr.extend([None] * cnt)
                    i += cnt
                    continue
                if pk == 14:
                    cnt = self._read_int32()
                    arr.extend([None] * cnt)
                    i += cnt
                    continue
                self.buf.seek(pb)
                arr.append(self._read_member_value(elem_bt, elem_sp))
                i += 1
            return arr
        if rt == 8:  # MemberPrimitiveTyped
            return self._read_primitive(self._read_byte())
        if rt == 9:  # MemberReference
            return ("__ref__", self._read_int32())
        if rt == 10:  # ObjectNull
            return None
        if rt == 11:  # MessageEnd
            return ("__end__",)
        if rt == 12:  # BinaryLibrary
            return ("Library", self._read_int32(), self._read_len_prefixed_string())
        if rt == 13:  # ObjectNullMultiple256
            return [None] * self._read_byte()
        if rt == 14:  # ObjectNullMultiple
            return [None] * self._read_int32()
        if rt == 15:  # ArraySinglePrimitive
            obj_id = self._read_int32()
            length = self._read_int32()
            ptype = self._read_byte()
            arr = [self._read_primitive(ptype) for _ in range(length)]
            self.objects[obj_id] = arr
            return arr
        if rt in (16, 17):  # ArraySingleObject / ArraySingleString
            obj_id = self._read_int32()
            length = self._read_int32()
            arr = []
            self.objects[obj_id] = arr
            i = 0
            while i < length:
                pb = self.buf.tell()
                pk = self._read_byte()
                if pk == 13:
                    cnt = self._read_byte()
                    arr.extend([None] * cnt)
                    i += cnt
                    continue
                if pk == 14:
                    cnt = self._read_int32()
                    arr.extend([None] * cnt)
                    i += cnt
                    continue
                self.buf.seek(pb)
                arr.append(self._read_record())
                i += 1
            return arr
        raise ValueError(f"Unbekannter NRBF-RecordType {rt} an Offset {self.buf.tell() - 1}")

    def parse(self) -> Any:
        root_id: Optional[int] = None
        total_len = len(self.buf.getbuffer())
        while self.buf.tell() < total_len:
            rec = self._read_record()
            if isinstance(rec, tuple):
                if rec[0] == "Header":
                    root_id = rec[1]
                elif rec[0] == "__end__":
                    break
        return self._resolve(self.objects.get(root_id))

    def _resolve(self, obj: Any, seen: Optional[set[int]] = None) -> Any:
        if seen is None:
            seen = set()
        if isinstance(obj, tuple) and len(obj) == 2 and obj[0] == "__ref__":
            rid = obj[1]
            if rid in seen:
                return None
            return self._resolve(self.objects.get(rid), seen | {rid})
        if isinstance(obj, dict):
            return {k: self._resolve(v, seen) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._resolve(v, seen) for v in obj]
        return obj


def _detect_pattern_wave(pattern: Any, default_wave: str = "sine") -> str:
    """Erkennt die Wellenform aus dem 360-Punkte-Pattern eines SmartStim2-SubTracks."""
    if not isinstance(pattern, list) or len(pattern) < 16:
        return default_wave
    try:
        arr = np.asarray(pattern, dtype=np.float64)
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            return default_wave
        n = len(arr)
        angles = np.linspace(0.0, 2.0 * np.pi, num=n, endpoint=False)
        candidates = {
            "sine": np.sin(angles),
            "cosine": np.cos(angles),
            "square": np.where(np.sin(angles) >= 0.0, 1.0, -1.0),
            "triangle": (2.0 / np.pi) * np.arcsin(np.sin(angles)),
            "sawtooth": 2.0 * ((angles / (2.0 * np.pi)) - np.floor((angles / (2.0 * np.pi)) + 0.5)),
        }
        best_name = default_wave
        best_err = float("inf")
        for name, ref in candidates.items():
            err = float(np.mean(np.abs(arr - ref)))
            if err < best_err:
                best_err = err
                best_name = name
        return best_name if best_err < 0.15 else default_wave
    except Exception:
        return default_wave


def _subtrack_from_dict(
    st_raw: dict[str, Any],
    fallback_idx: int,
    *,
    subtrack_cls: Any,
    to_float: Callable[[Any, float], float],
    to_int: Callable[[Any, int], int],
    parse_bool: Callable[[Any, bool], bool],
    normalize_wave_type: Callable[[Any, str], str],
) -> Any:
    bf_raw = st_raw.get("BF", st_raw.get("bf"))
    bf_val = to_float(bf_raw, 0.0) if bf_raw is not None else None

    ton_raw = st_raw.get("TOn", st_raw.get("t_on"))
    ton_val = to_float(ton_raw, 0.0) if ton_raw is not None else None

    toff_raw = st_raw.get("TOff", st_raw.get("t_off"))
    toff_val = to_float(toff_raw, 0.0) if toff_raw is not None else None

    vol_raw = st_raw.get("Vol", st_raw.get("vol", 0.0))
    vol_val = to_float(vol_raw, 0.0)
    if vol_val > 1.0:
        vol_val = max(0.0, min(1.0, vol_val / 100.0))
    else:
        vol_val = max(0.0, min(1.0, vol_val))

    vol_c_val = to_float(st_raw.get("VolC", st_raw.get("volc", 0.0)), 0.0)

    detected_carrier = _detect_pattern_wave(st_raw.get("BF_Pattern"), "sine")
    detected_lfo = _detect_pattern_wave(
        st_raw.get("PAM_Pattern") if st_raw.get("PAM_Act") else st_raw.get("BFM_Pattern"),
        detected_carrier,
    )
    wave_val = normalize_wave_type(st_raw.get("Wave", st_raw.get("wave", detected_carrier)), detected_carrier)
    lfo_wave_val = normalize_wave_type(
        st_raw.get("LFOWave", st_raw.get("lfo_wave", detected_lfo)),
        detected_lfo,
    )

    return subtrack_cls(
        index=to_int(st_raw.get("Index", st_raw.get("index", fallback_idx)), fallback_idx),
        bf=bf_val,
        vol=vol_val,
        vol_c=vol_c_val,
        vol_ramp_sec=max(0.0, to_float(st_raw.get("VolRamp", st_raw.get("vol_ramp", 0.0)), 0.0)),
        t_on=ton_val,
        t_off=toff_val,
        t_att=to_float(st_raw.get("TAtt", st_raw.get("t_att", 0.0)), 0.0),
        wave_type=wave_val,
        lfo_wave_type=lfo_wave_val,
        bfm_act=parse_bool(st_raw.get("BFM_Act", st_raw.get("bfm_act", False)), False),
        bfm_mf=to_float(st_raw.get("BFM_MF", st_raw.get("bfm_mf", 0.0)), 0.0),
        bfm_md=to_float(st_raw.get("BFM_MD", st_raw.get("bfm_md", 0.0)), 0.0),
        pam_act=parse_bool(st_raw.get("PAM_Act", st_raw.get("pam_act", False)), False),
        pam_mf=to_float(st_raw.get("PAM_MF", st_raw.get("pam_mf", 0.0)), 0.0),
        pam_md=to_float(st_raw.get("PAM_MD", st_raw.get("pam_md", 0.0)), 0.0),
    )


def _session_from_smartstim2_dict(
    abs_fp: str,
    sess_raw: dict[str, Any],
    *,
    session_cls: Any,
    track_cls: Any,
    subtrack_cls: Any,
    meter_scale: Any,
    to_float: Callable[[Any, float], float],
    to_int: Callable[[Any, int], int],
    parse_bool: Callable[[Any, bool], bool],
    normalize_wave_type: Callable[[Any, str], str],
) -> Any:
    session_name = str(
        sess_raw.get("Session_Name")
        or sess_raw.get("Name")
        or os.path.splitext(os.path.basename(abs_fp))[0]
    )
    if os.path.sep in session_name or "/" in session_name:
        session_name = os.path.splitext(os.path.basename(session_name))[0]

    creator = str(sess_raw.get("Creator_Username") or sess_raw.get("Creator") or "SmartStim2")
    creation = str(sess_raw.get("Creation_DateTime") or sess_raw.get("Creation") or "")
    modification = str(sess_raw.get("Modification_DateTime") or sess_raw.get("Modification") or "")

    raw_tracks_container = sess_raw.get("m_Tracks") or sess_raw.get("tracks") or []
    if isinstance(raw_tracks_container, dict):
        items = raw_tracks_container.get("_items") or []
        size = to_int(raw_tracks_container.get("_size", len(items)), len(items))
        tracks_raw = [t for t in items[: max(0, size)] if isinstance(t, dict)]
    elif isinstance(raw_tracks_container, list):
        tracks_raw = [t for t in raw_tracks_container if isinstance(t, dict)]
    else:
        tracks_raw = []

    parsed_tracks: List[Any] = []
    for t_pos, tr_raw in enumerate(tracks_raw):
        t_name = str(tr_raw.get("m_TrackName") or tr_raw.get("Name") or tr_raw.get("name") or f"Track-{t_pos + 1}")
        t_dur = max(0.05, to_float(tr_raw.get("m_TrackTime", tr_raw.get("Time", tr_raw.get("duration", 10.0))), 10.0))
        t_idx = to_int(tr_raw.get("Index", tr_raw.get("index", t_pos)), t_pos)

        raw_t_subs = tr_raw.get("m_SubTracks") or tr_raw.get("subtracks") or []
        if isinstance(raw_t_subs, dict):
            s_items = raw_t_subs.get("_items") or []
            s_size = to_int(raw_t_subs.get("_size", len(s_items)), len(s_items))
            sub_list = [s for s in s_items[: max(0, s_size)] if isinstance(s, dict)]
        elif isinstance(raw_t_subs, list):
            sub_list = [s for s in raw_t_subs if isinstance(s, dict)]
        else:
            sub_list = []

        t_subs = [
            _subtrack_from_dict(
                st_item,
                s_pos,
                subtrack_cls=subtrack_cls,
                to_float=to_float,
                to_int=to_int,
                parse_bool=parse_bool,
                normalize_wave_type=normalize_wave_type,
            )
            for s_pos, st_item in enumerate(sub_list)
        ]

        parsed_tracks.append(
            track_cls(
                index=t_idx,
                name=t_name,
                duration=t_dur,
                subtracks=t_subs,
            )
        )

    channels = to_int(sess_raw.get("m_Channels", sess_raw.get("Channels", 2)), 2)
    if parsed_tracks:
        max_subs = max((len(t.subtracks) for t in parsed_tracks), default=0)
        channels = max(1, channels, max_subs)

    return session_cls(
        name=session_name,
        channels=max(1, channels),
        tracks=parsed_tracks,
        is_playlist=False,
        creator=creator,
        creation=creation,
        modification=modification,
        meter_scale=meter_scale,
    )


def _decompress_if_needed(raw_bytes: bytes) -> bytes:
    if len(raw_bytes) >= 2 and raw_bytes[0] == 0x78 and raw_bytes[1] in (0x01, 0x5E, 0x9C, 0xDA):
        return zlib.decompress(raw_bytes)
    try:
        return zlib.decompress(raw_bytes)
    except zlib.error:
        pass
    try:
        return zlib.decompress(raw_bytes, -zlib.MAX_WBITS)
    except zlib.error:
        return raw_bytes


def _is_nrbf_stream(data: bytes) -> bool:
    return (
        len(data) >= 17
        and data[0] == 0x00
        and data[1:5] == b"\x01\x00\x00\x00"
        and data[5:9] == b"\xff\xff\xff\xff"
    )


def _load_smartstim2_xml(
    abs_fp: str,
    xml_text: str,
    *,
    session_cls: Any,
    track_cls: Any,
    subtrack_cls: Any,
    meter_scale: Any,
    to_float: Callable[[Any, float], float],
    to_int: Callable[[Any, int], int],
    parse_bool: Callable[[Any, bool], bool],
    normalize_wave_type: Callable[[Any, str], str],
) -> Any:
    root = ET.fromstring(xml_text)
    session_name = (
        root.attrib.get("Name")
        or root.attrib.get("Session_Name")
        or os.path.splitext(os.path.basename(abs_fp))[0]
    )
    channels = to_int(root.attrib.get("Channels", root.attrib.get("m_Channels", "2")), 2)
    tracks: List[Any] = []

    tracks_elem = root.find("Tracks")
    track_nodes = tracks_elem.findall("Track") if tracks_elem is not None else root.findall(".//Track")
    for t_pos, t_elem in enumerate(track_nodes):
        t_name = t_elem.attrib.get("Name") or t_elem.attrib.get("m_TrackName") or f"Track-{t_pos + 1}"
        t_time_raw = t_elem.attrib.get("Time") or t_elem.attrib.get("m_TrackTime") or "1.0"
        t_time = max(0.05, to_float(t_time_raw, 1.0))
        t_index = to_int(t_elem.attrib.get("Index", t_pos), t_pos)

        subtracks: List[Any] = []
        subtracks_elem = t_elem.find("Subtracks")
        sub_nodes = subtracks_elem.findall("Subtrack") if subtracks_elem is not None else t_elem.findall(".//Subtrack")
        for s_pos, s_elem in enumerate(sub_nodes):
            s_idx = to_int(s_elem.attrib.get("Index", s_pos), s_pos)

            def get_val(tag_name: str, default: Optional[str] = None) -> Optional[str]:
                if tag_name in s_elem.attrib:
                    return s_elem.attrib.get(tag_name)
                el = s_elem.find(tag_name)
                if el is not None:
                    if "V" in el.attrib:
                        return el.attrib.get("V")
                    if el.text and el.text.strip():
                        return el.text.strip()
                return default

            bf_raw = get_val("BF")
            bf_val = to_float(bf_raw, 0.0) if bf_raw is not None else None
            ton_raw = get_val("TOn")
            ton_val = to_float(ton_raw, 0.0) if ton_raw is not None else None
            toff_raw = get_val("TOff")
            toff_val = to_float(toff_raw, 0.0) if toff_raw is not None else None

            vol_raw = to_float(get_val("Vol", "0.0"), 0.0)
            vol_val = max(0.0, min(1.0, vol_raw / 100.0 if vol_raw > 1.0 else vol_raw))

            wave_val = normalize_wave_type(get_val("Wave", "sine"), "sine")
            lfo_wave_val = normalize_wave_type(get_val("LFOWave", wave_val), wave_val)

            subtracks.append(
                subtrack_cls(
                    index=s_idx,
                    bf=bf_val,
                    vol=vol_val,
                    vol_c=to_float(get_val("VolC", "0.0"), 0.0),
                    vol_ramp_sec=max(0.0, to_float(get_val("VolRamp", "0.0"), 0.0)),
                    t_on=ton_val,
                    t_off=toff_val,
                    t_att=to_float(get_val("TAtt", "0.0"), 0.0),
                    wave_type=wave_val,
                    lfo_wave_type=lfo_wave_val,
                    bfm_act=parse_bool(get_val("BFM_Act", "false"), False),
                    bfm_mf=to_float(get_val("BFM_MF", "0.0"), 0.0),
                    bfm_md=to_float(get_val("BFM_MD", "0.0"), 0.0),
                    pam_act=parse_bool(get_val("PAM_Act", "false"), False),
                    pam_mf=to_float(get_val("PAM_MF", "0.0"), 0.0),
                    pam_md=to_float(get_val("PAM_MD", "0.0"), 0.0),
                )
            )

        tracks.append(
            track_cls(
                index=t_index,
                name=t_name,
                duration=t_time,
                subtracks=subtracks,
            )
        )

    return session_cls(
        name=session_name,
        channels=max(1, channels),
        tracks=tracks,
        is_playlist=False,
        creator=root.attrib.get("Creator", "SmartStim2"),
        meter_scale=meter_scale,
    )


def load_smartstim2_file(
    filepath: str,
    *,
    session_cls: Any,
    track_cls: Any,
    subtrack_cls: Any,
    meter_scale: Any,
    to_float: Callable[[Any, float], float],
    to_int: Callable[[Any, int], int],
    parse_bool: Callable[[Any, bool], bool],
    normalize_wave_type: Callable[[Any, str], str],
    sexp_loader: Optional[Callable[[str], Any]] = None,
) -> Any:
    """Lädt eine .SmrtStm2-Datei (zlib + .NET BinaryFormatter, unkomprimiert, JSON, XML, S-Expression)."""
    abs_fp = os.path.abspath(filepath)
    with open(abs_fp, "rb") as f:
        raw_bytes = f.read()

    payload_bytes = _decompress_if_needed(raw_bytes)

    if _is_nrbf_stream(payload_bytes):
        root_obj = _NRBFReader(payload_bytes).parse()
        if not isinstance(root_obj, dict):
            raise ValueError(f"Ungültige SmartStim2-BinaryFormatter-Struktur in '{os.path.basename(abs_fp)}'.")
        return _session_from_smartstim2_dict(
            abs_fp,
            root_obj,
            session_cls=session_cls,
            track_cls=track_cls,
            subtrack_cls=subtrack_cls,
            meter_scale=meter_scale,
            to_float=to_float,
            to_int=to_int,
            parse_bool=parse_bool,
            normalize_wave_type=normalize_wave_type,
        )

    raw_text = payload_bytes.decode("utf-8-sig", errors="replace")
    stripped = raw_text.lstrip()

    if stripped.startswith("{"):
        data = json.loads(stripped)
        if isinstance(data, dict):
            if isinstance(data.get("player_export"), dict):
                pe = data["player_export"]
                sess_dict = dict(pe.get("session") or {})
                if "tracks" in pe:
                    sess_dict["m_Tracks"] = pe["tracks"]
            elif isinstance(data.get("session"), dict):
                sess_dict = dict(data["session"])
                if "tracks" in data:
                    sess_dict["m_Tracks"] = data["tracks"]
            else:
                sess_dict = data
            return _session_from_smartstim2_dict(
                abs_fp,
                sess_dict,
                session_cls=session_cls,
                track_cls=track_cls,
                subtrack_cls=subtrack_cls,
                meter_scale=meter_scale,
                to_float=to_float,
                to_int=to_int,
                parse_bool=parse_bool,
                normalize_wave_type=normalize_wave_type,
            )

    if stripped.startswith("<"):
        return _load_smartstim2_xml(
            abs_fp,
            stripped,
            session_cls=session_cls,
            track_cls=track_cls,
            subtrack_cls=subtrack_cls,
            meter_scale=meter_scale,
            to_float=to_float,
            to_int=to_int,
            parse_bool=parse_bool,
            normalize_wave_type=normalize_wave_type,
        )

    if stripped.startswith("(") and callable(sexp_loader):
        sess = sexp_loader(abs_fp)
        sess.meter_scale = meter_scale
        return sess

    raise ValueError(f"Unbekanntes oder ungültiges .SmrtStm2-Format in '{os.path.basename(abs_fp)}'.")