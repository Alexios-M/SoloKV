"""Pure-Python GGUF v3 sidecar exporter for SoloKV cross-layer shared KV projections.

Converts calibrated `solokv_*.safetensors` files into compact `~33-65 MB` `.gguf` sidecar
files directly readable by `ggml` / `llama.cpp` / `Strata` without modifying base model GGUFs.
Pre-folds per-layer `far_k_log_scale` into `d_k_rope` and `d_k_nope` in FP32 so C++ runtimes
need zero extra per-group scaling ops.
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata value types
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_STRING = 8

# ggml_type ids
_GGML_TYPE_F32 = 0
_GGML_TYPE_F16 = 1


def _pack_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv_uint32(key: str, val: int) -> bytes:
    return _pack_string(key) + struct.pack("<II", _GGUF_TYPE_UINT32, int(val))


def _pack_kv_string(key: str, val: str) -> bytes:
    return _pack_string(key) + struct.pack("<I", _GGUF_TYPE_STRING) + _pack_string(str(val))


def _align_up(offset: int, align: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    rem = offset % align
    return offset if rem == 0 else offset + (align - rem)


def _write_gguf_v3(
    dst: Path,
    kv_items: list[tuple[str, str, Any]],
    tensors: list[tuple[str, np.ndarray, int]],
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
) -> Path:
    """Writes a standard GGUF v3 file byte-compatible with `gguf_init_from_file`."""
    header_parts: list[bytes] = [
        GGUF_MAGIC,
        struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kv_items)),
    ]
    for kind, key, val in kv_items:
        if kind == "u32":
            header_parts.append(_pack_kv_uint32(key, int(val)))
        elif kind == "str":
            header_parts.append(_pack_kv_string(key, str(val)))
        else:
            raise ValueError(f"Unsupported GGUF metadata kind: {kind!r}")

    data_offset = 0
    tensor_blobs: list[tuple[bytes, int]] = []
    for name, arr, ggml_type in tensors:
        import numpy as np

        arr_c = np.ascontiguousarray(arr)
        if arr_c.ndim != 2:
            raise ValueError(f"Expected 2D tensor for {name!r}, got shape {arr_c.shape}")
        # PyTorch/NumPy C-order (out_dim, in_dim) -> ggml ne[0]=in_dim (contiguous), ne[1]=out_dim
        out_dim, in_dim = arr_c.shape
        raw = arr_c.tobytes()
        rel_off = _align_up(data_offset, alignment)
        pad_before = rel_off - data_offset
        header_parts.append(
            _pack_string(name)
            + struct.pack("<IQQIQ", 2, int(in_dim), int(out_dim), int(ggml_type), int(rel_off))
        )
        tensor_blobs.append((raw, pad_before))
        data_offset = rel_off + len(raw)

    header_bytes = b"".join(header_parts)
    header_pad = _align_up(len(header_bytes), alignment) - len(header_bytes)

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.gguf")
    with open(tmp, "wb") as f:
        f.write(header_bytes)
        if header_pad:
            f.write(b"\x00" * header_pad)
        for raw, pad_before in tensor_blobs:
            if pad_before:
                f.write(b"\x00" * pad_before)
            f.write(raw)
    tmp.replace(dst)
    return dst


def export_safetensors_to_gguf(
    src_path: str | Path,
    dst_path: str | Path | None = None,
    dtype: str = "f16",
) -> Path:
    """Exports a single calibrated `solokv_*.safetensors` file to `solokv_*.gguf`."""
    import numpy as np
    import torch

    try:
        from .codec import SoloKVCodec, sanitize_model_id
    except ImportError:
        from solokv.codec import SoloKVCodec, sanitize_model_id

    src = Path(src_path)
    if dst_path is None:
        dst = src.with_suffix(".gguf")
    else:
        dst = Path(dst_path)
        if dst.is_dir():
            dst = dst / src.with_suffix(".gguf").name

    dtype_norm = dtype.strip().lower()
    if dtype_norm in ("f16", "fp16", "float16"):
        np_dtype = np.float16
        ggml_type = _GGML_TYPE_F16
    elif dtype_norm in ("f32", "fp32", "float32"):
        np_dtype = np.float32
        ggml_type = _GGML_TYPE_F32
    else:
        raise ValueError(f"Unsupported GGUF export dtype {dtype!r}; expected 'f16' or 'f32'")

    codec = SoloKVCodec.from_safetensors(src)
    L_fa = codec.L_fa
    G = codec.G
    hd = codec.hd
    d_rot = codec.d_rot
    d_nope = codec.d_nope
    r_dim = codec.block_rope_dims
    d_abs = codec.d_abs

    kv_items: list[tuple[str, str, Any]] = [
        ("str", "general.architecture", "solokv"),
        ("str", "general.name", f"SoloKV-{codec.tier}"),
        ("u32", "general.alignment", GGUF_DEFAULT_ALIGNMENT),
        ("u32", "solokv.version", 2),
        ("str", "solokv.model_id", sanitize_model_id(codec.model_id)),
        ("str", "solokv.tier", codec.tier),
        ("str", "solokv.quant_rope", codec.quant_rope),
        ("str", "solokv.quant_abs", codec.quant_abs),
        ("u32", "solokv.l_fa", L_fa),
        ("u32", "solokv.n_head_kv", G),
        ("u32", "solokv.head_dim", hd),
        ("u32", "solokv.d_rot", d_rot),
        ("u32", "solokv.d_nope", d_nope),
        ("u32", "solokv.d_slot", codec.d_slot),
        ("u32", "solokv.block_rope_dims", r_dim),
        ("u32", "solokv.d_abs", d_abs),
    ]

    tensors: list[tuple[str, np.ndarray, int]] = []
    for l in range(L_fa):
        k_sc = torch.exp(codec.far_k_log_scale[l].detach().float().clamp(-1.5, 1.5))  # [G]

        e_kr = codec.E_k_rope[l].detach().float().cpu().numpy().astype(np_dtype)
        d_kr_t = codec.D_k_rope[l].detach().float().view(G, d_rot, r_dim) * k_sc.view(G, 1, 1)
        d_kr = d_kr_t.reshape(G * d_rot, r_dim).cpu().numpy().astype(np_dtype)

        tensors.append((f"solokv.fa.{l}.e_k_rope", e_kr, ggml_type))
        tensors.append((f"solokv.fa.{l}.d_k_rope", d_kr, ggml_type))

        if d_nope > 0 and codec.E_k_nope is not None and codec.D_k_nope is not None:
            e_kn = codec.E_k_nope[l].detach().float().cpu().numpy().astype(np_dtype)
            d_kn_t = codec.D_k_nope[l].detach().float().view(G, d_nope, d_abs) * k_sc.view(G, 1, 1)
            d_kn = d_kn_t.reshape(G * d_nope, d_abs).cpu().numpy().astype(np_dtype)
            tensors.append((f"solokv.fa.{l}.e_k_nope", e_kn, ggml_type))
            tensors.append((f"solokv.fa.{l}.d_k_nope", d_kn, ggml_type))

        e_v = codec.E_v[l].detach().float().cpu().numpy().astype(np_dtype)
        d_v = codec.D_v[l].detach().float().cpu().numpy().astype(np_dtype)
        tensors.append((f"solokv.fa.{l}.e_v", e_v, ggml_type))
        tensors.append((f"solokv.fa.{l}.d_v", d_v, ggml_type))

    return _write_gguf_v3(dst, kv_items, tensors)


def export_caches_to_gguf(
    src: str | Path,
    out_dir: str | Path | None = None,
    dtype: str = "f16",
) -> list[Path]:
    """Exports a single `solokv_*.safetensors` file or all tiers in a directory to `.gguf`."""
    p = Path(src)
    if p.is_file():
        dst = Path(out_dir) / p.with_suffix(".gguf").name if out_dir else p.with_suffix(".gguf")
        return [export_safetensors_to_gguf(p, dst, dtype=dtype)]
    if not p.is_dir():
        raise FileNotFoundError(f"Source path not found: {p}")

    files = sorted(p.glob("solokv_*.safetensors"))
    if not files and (p / "solokv_caches").is_dir():
        files = sorted((p / "solokv_caches").glob("solokv_*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No solokv_*.safetensors files found under {p}")

    target_dir = Path(out_dir) if out_dir else p
    target_dir.mkdir(parents=True, exist_ok=True)
    return [export_safetensors_to_gguf(f, target_dir / f.with_suffix(".gguf").name, dtype=dtype) for f in files]


def _read_gguf_string(f) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8")


def _read_gguf_value_raw(f, vtype: int) -> bytes:
    """Reads a GGUF v3 metadata value and returns its exact raw bytes."""
    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vtype in fixed:
        return f.read(fixed[vtype])
    if vtype == 8:  # STRING
        hdr = f.read(8)
        (n,) = struct.unpack("<Q", hdr)
        return hdr + f.read(n)
    if vtype == 9:  # ARRAY
        hdr = f.read(12)
        elem_type, count = struct.unpack("<IQ", hdr)
        if elem_type in fixed:
            return hdr + f.read(fixed[elem_type] * count)
        chunks = [hdr]
        for _ in range(count):
            chunks.append(_read_gguf_value_raw(f, elem_type))
        return b"".join(chunks)
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def _parse_gguf_v3_layout(path: Path) -> tuple[int, list[tuple[str, int, bytes]], list[tuple[str, list[int], int, int]], int]:
    """Parses GGUF v3 header without loading tensor payloads.

    Returns `(alignment, kv_entries[(key, vtype, raw_val_bytes)], tensors[(name, dims, ggml_type, rel_offset)], data_start)`.
    """
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file: {path}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if version != 3:
            raise ValueError(f"Expected GGUF v3, got v{version} in {path}")
        alignment = GGUF_DEFAULT_ALIGNMENT
        kv_entries: list[tuple[str, int, bytes]] = []
        for _ in range(n_kv):
            key = _read_gguf_string(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            raw_val = _read_gguf_value_raw(f, vtype)
            if key == "general.alignment" and vtype == _GGUF_TYPE_UINT32:
                (alignment,) = struct.unpack("<I", raw_val)
            kv_entries.append((key, vtype, raw_val))
        tensor_entries: list[tuple[str, list[int], int, int]] = []
        for _ in range(n_tensors):
            name = _read_gguf_string(f)
            (ndims,) = struct.unpack("<I", f.read(4))
            dims = list(struct.unpack(f"<{ndims}Q", f.read(8 * ndims)))
            ggml_type, rel_off = struct.unpack("<IQ", f.read(12))
            tensor_entries.append((name, dims, ggml_type, rel_off))
        data_start = _align_up(f.tell(), alignment)
    return alignment, kv_entries, tensor_entries, data_start


def embed_solokv_into_gguf(
    base_gguf_path: str | Path,
    solokv_path: str | Path,
    out_gguf_path: str | Path,
    dtype: str = "f16",
    chunk_bytes: int = 16 * 1024 * 1024,
) -> Path:
    """Streaming-merges SoloKV `solokv.*` metadata & tensors into an existing model `.gguf` (<200 MB RAM).

    Accepts either a `solokv_*.gguf` sidecar or a `solokv_*.safetensors` file.
    """
    base_p = Path(base_gguf_path)
    skv_p = Path(solokv_path)
    out_p = Path(out_gguf_path)

    tmp_skv_gguf: Path | None = None
    if skv_p.suffix.lower() == ".safetensors":
        tmp_skv_gguf = out_p.with_suffix(".skv_tmp.gguf")
        export_safetensors_to_gguf(skv_p, tmp_skv_gguf, dtype=dtype)
        skv_gguf_p = tmp_skv_gguf
    else:
        skv_gguf_p = skv_p

    try:
        align_b, kv_b, tens_b, data_start_b = _parse_gguf_v3_layout(base_p)
        _, kv_s, tens_s, data_start_s = _parse_gguf_v3_layout(skv_gguf_p)

        base_data_size = base_p.stat().st_size - data_start_b
        skv_data_size = skv_gguf_p.stat().st_size - data_start_s

        # Strip any pre-existing `solokv.*` metadata/tensors from base if re-embedding,
        # and update `split.tensors.count` if embedding into shard 1 of a split GGUF.
        merged_kv: list[tuple[str, int, bytes]] = []
        for k, vt, rv in kv_b:
            if k.startswith("solokv."):
                continue
            if k == "split.tensors.count" and vt in (_GGUF_TYPE_UINT32, 5) and len(rv) == 4:
                fmt = "<I" if vt == _GGUF_TYPE_UINT32 else "<i"
                (old_cnt,) = struct.unpack(fmt, rv)
                rv = struct.pack(fmt, old_cnt + len(tens_s))
            merged_kv.append((k, vt, rv))
        for k, vt, rv in kv_s:
            if k.startswith("solokv."):
                merged_kv.append((k, vt, rv))

        if any(name.startswith("solokv.") for (name, _, _, _) in tens_b):
            raise ValueError(f"Base GGUF {base_p} already contains solokv.* tensors")

        pad_between = _align_up(base_data_size, align_b) - base_data_size
        skv_offset_shift = base_data_size + pad_between

        merged_tensors: list[tuple[str, list[int], int, int]] = list(tens_b)
        for name, dims, gtype, rel_off in tens_s:
            merged_tensors.append((name, dims, gtype, skv_offset_shift + rel_off))

        hdr_parts: list[bytes] = [
            GGUF_MAGIC,
            struct.pack("<IQQ", GGUF_VERSION, len(merged_tensors), len(merged_kv)),
        ]
        for k, vt, rv in merged_kv:
            hdr_parts.append(_pack_string(k) + struct.pack("<I", vt) + rv)
        for name, dims, gtype, rel_off in merged_tensors:
            hdr_parts.append(
                _pack_string(name)
                + struct.pack("<I", len(dims))
                + struct.pack(f"<{len(dims)}Q", *dims)
                + struct.pack("<IQ", gtype, rel_off)
            )
        hdr_bytes = b"".join(hdr_parts)
        hdr_pad = _align_up(len(hdr_bytes), align_b) - len(hdr_bytes)

        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_p.with_suffix(".tmp.gguf")
        with open(tmp_out, "wb") as fout:
            fout.write(hdr_bytes)
            if hdr_pad:
                fout.write(b"\x00" * hdr_pad)
            with open(base_p, "rb") as fb:
                fb.seek(data_start_b)
                rem = base_data_size
                while rem > 0:
                    buf = fb.read(min(chunk_bytes, rem))
                    if not buf:
                        break
                    fout.write(buf)
                    rem -= len(buf)
            if pad_between:
                fout.write(b"\x00" * pad_between)
            with open(skv_gguf_p, "rb") as fs:
                fs.seek(data_start_s)
                rem = skv_data_size
                while rem > 0:
                    buf = fs.read(min(chunk_bytes, rem))
                    if not buf:
                        break
                    fout.write(buf)
                    rem -= len(buf)
        tmp_out.replace(out_p)
        return out_p
    finally:
        if tmp_skv_gguf is not None and tmp_skv_gguf.exists():
            tmp_skv_gguf.unlink(missing_ok=True)

