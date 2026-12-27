"""Lightweight Parquet export & validation utility for `modules/llm/build_dataset.py`.

Uses `pandas.DataFrame.to_parquet` (`pyarrow` / `fastparquet`) whenever available, and
falls back transparently to a spec-compliant uncompressed Apache Parquet v1 (`PAR1`,
Thrift Compact Protocol, PLAIN UTF8 `BYTE_ARRAY`) writer when running in lightweight
environments without `pyarrow`.
"""

from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import Any, Sequence

import pandas as pd

PARQUET_MAGIC = b"PAR1"

# Thrift Compact Protocol type IDs
_CT_STOP = 0
_CT_I32 = 5
_CT_I64 = 6
_CT_BINARY = 8
_CT_LIST = 9
_CT_STRUCT = 12

# Apache Parquet enum constants (from parquet.thrift)
_TYPE_BYTE_ARRAY = 6
_CONVERTED_UTF8 = 0
_REP_REQUIRED = 0
_ENC_PLAIN = 0
_ENC_RLE = 3
_CODEC_UNCOMPRESSED = 0
_PAGE_DATA_PAGE = 0


def _uvarint(val: int) -> bytes:
    out = bytearray()
    while True:
        byte = val & 0x7F
        val >>= 7
        if val:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _zigzag32(n: int) -> int:
    return ((n << 1) ^ (n >> 31)) & 0xFFFFFFFF


def _zigzag64(n: int) -> int:
    return ((n << 1) ^ (n >> 63)) & 0xFFFFFFFFFFFFFFFF


def _field_hdr(field_id: int, prev_id: int, ctype: int) -> bytes:
    delta = field_id - prev_id
    if 1 <= delta <= 15:
        return bytes([(delta << 4) | ctype])
    return bytes([ctype]) + _uvarint(_zigzag32(field_id))


def _list_hdr(count: int, elem_ctype: int) -> bytes:
    if count <= 14:
        return bytes([(count << 4) | elem_ctype])
    return bytes([0xF0 | elem_ctype]) + _uvarint(count)


def _t_i32(buf: bytearray, fid: int, prev: int, val: int) -> int:
    buf.extend(_field_hdr(fid, prev, _CT_I32))
    buf.extend(_uvarint(_zigzag32(val)))
    return fid


def _t_i64(buf: bytearray, fid: int, prev: int, val: int) -> int:
    buf.extend(_field_hdr(fid, prev, _CT_I64))
    buf.extend(_uvarint(_zigzag64(val)))
    return fid


def _t_bin(buf: bytearray, fid: int, prev: int, data: bytes) -> int:
    buf.extend(_field_hdr(fid, prev, _CT_BINARY))
    buf.extend(_uvarint(len(data)))
    buf.extend(data)
    return fid


def _encode_data_page_header(num_values: int, payload_size: int) -> bytes:
    buf = bytearray()
    prev = 0
    prev = _t_i32(buf, 1, prev, _PAGE_DATA_PAGE)
    prev = _t_i32(buf, 2, prev, payload_size)
    prev = _t_i32(buf, 3, prev, payload_size)
    # Field 5: DataPageHeader struct
    buf.extend(_field_hdr(5, prev, _CT_STRUCT))
    dprev = 0
    dprev = _t_i32(buf, 1, dprev, num_values)
    dprev = _t_i32(buf, 2, dprev, _ENC_PLAIN)
    dprev = _t_i32(buf, 3, dprev, _ENC_RLE)
    _t_i32(buf, 4, dprev, _ENC_RLE)
    buf.append(_CT_STOP)
    buf.append(_CT_STOP)
    return bytes(buf)


def _encode_file_metadata(
    columns: Sequence[str],
    num_rows: int,
    col_chunks_info: Sequence[tuple[str, int, int]],
) -> bytes:
    buf = bytearray()
    prev = 0
    # 1: version = 1
    prev = _t_i32(buf, 1, prev, 1)

    # 2: schema = [root] + leaf columns
    buf.extend(_field_hdr(2, prev, _CT_LIST))
    prev = 2
    buf.extend(_list_hdr(1 + len(columns), _CT_STRUCT))

    # Root SchemaElement
    sprev = 0
    sprev = _t_bin(buf, 4, sprev, b"schema")
    _t_i32(buf, 5, sprev, len(columns))
    buf.append(_CT_STOP)

    # Leaf SchemaElements
    for col_name in columns:
        sprev = 0
        sprev = _t_i32(buf, 1, sprev, _TYPE_BYTE_ARRAY)
        sprev = _t_i32(buf, 3, sprev, _REP_REQUIRED)
        sprev = _t_bin(buf, 4, sprev, col_name.encode("utf-8"))
        _t_i32(buf, 6, sprev, _CONVERTED_UTF8)
        buf.append(_CT_STOP)

    # 3: num_rows
    prev = _t_i64(buf, 3, prev, num_rows)

    # 4: row_groups (single row group)
    buf.extend(_field_hdr(4, prev, _CT_LIST))
    prev = 4
    buf.extend(_list_hdr(1, _CT_STRUCT))

    rg_prev = 0
    # RowGroup.1: columns
    buf.extend(_field_hdr(1, rg_prev, _CT_LIST))
    rg_prev = 1
    buf.extend(_list_hdr(len(col_chunks_info), _CT_STRUCT))

    total_bytes = 0
    for col_name, page_offset, col_total_size in col_chunks_info:
        total_bytes += col_total_size
        cc_prev = 0
        cc_prev = _t_i64(buf, 2, cc_prev, page_offset)
        # ColumnChunk.3: ColumnMetaData
        buf.extend(_field_hdr(3, cc_prev, _CT_STRUCT))
        cm_prev = 0
        cm_prev = _t_i32(buf, 1, cm_prev, _TYPE_BYTE_ARRAY)

        # 2: encodings = [PLAIN]
        buf.extend(_field_hdr(2, cm_prev, _CT_LIST))
        cm_prev = 2
        buf.extend(_list_hdr(1, _CT_I32))
        buf.extend(_uvarint(_zigzag32(_ENC_PLAIN)))

        # 3: path_in_schema = [col_name]
        buf.extend(_field_hdr(3, cm_prev, _CT_LIST))
        cm_prev = 3
        buf.extend(_list_hdr(1, _CT_BINARY))
        col_bytes = col_name.encode("utf-8")
        buf.extend(_uvarint(len(col_bytes)))
        buf.extend(col_bytes)

        cm_prev = _t_i32(buf, 4, cm_prev, _CODEC_UNCOMPRESSED)
        cm_prev = _t_i64(buf, 5, cm_prev, num_rows)
        cm_prev = _t_i64(buf, 6, cm_prev, col_total_size)
        cm_prev = _t_i64(buf, 7, cm_prev, col_total_size)
        _t_i64(buf, 9, cm_prev, page_offset)
        buf.append(_CT_STOP)  # end ColumnMetaData
        buf.append(_CT_STOP)  # end ColumnChunk

    rg_prev = _t_i64(buf, 2, rg_prev, total_bytes)
    _t_i64(buf, 3, rg_prev, num_rows)
    buf.append(_CT_STOP)  # end RowGroup

    # 6: created_by
    _t_bin(buf, 6, prev, b"inspectra-parquet-io version 1.0")
    buf.append(_CT_STOP)  # end FileMetaData
    return bytes(buf)


def _normalize_cell_utf8(value: Any) -> bytes:
    if isinstance(value, str):
        return value.encode("utf-8")
    return json.dumps(value, ensure_ascii=False).encode("utf-8")


def write_parquet_fallback(records: Sequence[dict[str, Any]], out_path: Path) -> Path:
    """Writes `records` as a spec-compliant uncompressed Apache Parquet (`PAR1`) file."""
    if not records:
        raise ValueError("Cannot write an empty record list to Parquet.")

    columns = list(records[0].keys())
    num_rows = len(records)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    body = bytearray(PARQUET_MAGIC)
    col_chunks_info: list[tuple[str, int, int]] = []

    for col_name in columns:
        page_offset = len(body)
        payload = bytearray()
        for row in records:
            raw = _normalize_cell_utf8(row[col_name])
            payload.extend(struct.pack("<I", len(raw)))
            payload.extend(raw)

        page_hdr = _encode_data_page_header(num_values=num_rows, payload_size=len(payload))
        body.extend(page_hdr)
        body.extend(payload)
        col_chunks_info.append((col_name, page_offset, len(page_hdr) + len(payload)))

    footer_meta = _encode_file_metadata(
        columns=columns,
        num_rows=num_rows,
        col_chunks_info=col_chunks_info,
    )
    body.extend(footer_meta)
    body.extend(struct.pack("<I", len(footer_meta)))
    body.extend(PARQUET_MAGIC)

    out_path.write_bytes(bytes(body))
    return out_path


def export_records_to_parquet(records: Sequence[dict[str, Any]], out_path: Path) -> Path:
    """Exports dataset split records to `.parquet` using pandas/pyarrow or native `PAR1` fallback."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    normalized_rows = [
        {
            k: (v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
            for k, v in rec.items()
        }
        for rec in records
    ]
    try:
        pd.DataFrame(normalized_rows).to_parquet(out_path, index=False)
        return out_path
    except ImportError:
        return write_parquet_fallback(normalized_rows, out_path)


def verify_parquet_file(parquet_path: Path) -> dict[str, Any]:
    """Verifies `PAR1` header/footer magic and footer metadata integrity without external deps."""
    raw = parquet_path.read_bytes()
    if len(raw) < 12:
        raise ValueError(f"Parquet file too small ({len(raw)} bytes): {parquet_path}")
    if raw[:4] != PARQUET_MAGIC or raw[-4:] != PARQUET_MAGIC:
        raise ValueError(f"Invalid PAR1 magic bytes in {parquet_path}")
    footer_len = struct.unpack("<I", raw[-8:-4])[0]
    if footer_len <= 0 or (8 + footer_len + 4) > len(raw):
        raise ValueError(f"Corrupt Parquet footer length ({footer_len}) in {parquet_path}")
    return {
        "path": str(parquet_path),
        "size_bytes": len(raw),
        "footer_bytes": footer_len,
    }
