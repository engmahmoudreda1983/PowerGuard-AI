"""Reader for Easergy / MiCOM P63x transformer differential settings files (.x3v, S1 Studio / S1 Agile export).

The file is a text header followed by 7-byte records: group (1 byte), address (1 byte), value (int32, little endian),
one spare byte. A setting with address GGG.AAA is the record (GGG, AAA). Transformer data of group 019 (P63x manuals):
  019.016 reference power Sref (0.1 MVA)          019.017 / .018 / .019 nominal voltage, end a / b / c (0.1 kV)
  019.010 / .011 vector group number end a-b / a-c  019.020 ... primary currents of the CTs and the reference currents follow.
"""
import re
import struct

_REC = 7


def _records(data):
    head_end = data.find(b'\x05\x00', 0x60)
    start0 = head_end if head_end > 0 else 0xa0
    best, recs = -1, {}
    for off in range(_REC):
        r, ok = {}, 0
        for i in range(start0 + off, len(data) - _REC + 1, _REC):
            g, a, v = data[i], data[i + 1], struct.unpack('<i', data[i + 2:i + 6])[0]
            if data[i + 6] == 0:
                ok += 1
            r.setdefault((g, a), v)
        if ok > best:
            best, recs = ok, r
    return recs


def read_x3v(data):
    """Model and transformer values of a P63x .x3v settings file: model, MVA, voltages of the ends (kV), vector group numbers."""
    head = data[:0xb0].decode('latin-1', 'replace')
    m = re.search(r'Model:\s*(P\d{3}[-\w]*)', head)
    r = _records(data)
    get = lambda a: r.get((19, a))  # noqa: E731
    out = {'model': m.group(1) if m else ''}
    if get(16) and 0 < get(16) < 100000:
        out['MVA'] = get(16) / 10.0
    kv = [get(a) / 10.0 for a in (17, 18, 19) if get(a) and 0 < get(a) < 10000]      # ends a, b, c (end d is unused here)
    if kv:
        out['ends kV'] = kv
        out['HV kV'] = max(kv)
        if min(kv) < max(kv):
            out['LV kV'] = min(kv)
    vg = [get(a) for a in (10, 11) if get(a) is not None and 0 <= get(a) <= 11]
    if vg:
        out['vector group numbers'] = vg
    return out


def equipment_values(data):
    """The values of read_x3v in the form of the equipment-document reader (MVA, HV kV, LV kV)."""
    x = read_x3v(data)
    return {k: x[k] for k in ('MVA', 'HV kV', 'LV kV') if k in x}, x
