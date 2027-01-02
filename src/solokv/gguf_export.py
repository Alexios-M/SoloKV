"""Pure-Python GGUF v3 sidecar exporter for SoloKV cross-layer shared KV projections.

Converts calibrated `solokv_*.safetensors` files into compact `~33-65 MB` `.gguf` sidecar
files directly readable by `ggml` / `llama.cpp` / `Strata` without modifying base model GGUFs.
Pre-folds per-layer `far_k_log_scale` into `d_k_rope` and `d_k_nope` in FP32 so C++ runtimes
need zero extra per-group scaling ops.
"""
from __future__ import annotations

import json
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


def _resolve_tier_slice_quants(tier: str, quant_rope: str | None = None, quant_abs: str | None = None) -> tuple[str, str]:
    """Torch-free slice quantizer resolver matching `solokv.kernels.resolve_slice_quants`."""
    def _norm(q: str) -> str:
        ql = q.strip().lower()
        if ql in ("bf16", "fp16", "f16", "16bit"):
            return "bf16"
        if ql in ("fp8", "fp8_e4m3", "e4m3", "8bit"):
            return "fp8_e4m3"
        if ql in ("int4", "int4_g64", "4bit", "w4", "extreme"):
            return "int4_g64"
        raise ValueError(f"Unsupported SoloKV quant_mode: {q!r}")

    if quant_rope is not None and quant_abs is not None:
        return _norm(quant_rope), _norm(quant_abs)
    tl = str(tier).strip().lower()
    if tl in ("bf16", "fp16", "5x"):
        return "bf16", "bf16"
    if tl in ("fp8", "fp8_e4m3", "10x"):
        return "bf16", "fp8_e4m3"
    if tl in ("int4", "int4_g64", "20x", "extreme", "40x"):
        return "fp8_e4m3", "int4_g64"
    q = _norm(tl)
    return q, q


def _load_solokv_safetensors_numpy(path: Path) -> tuple[dict[str, str], dict[str, "np.ndarray"]]:
    """Reads a `solokv_v2` `.safetensors` file into `(metadata, f32_tensors)` using pure NumPy + stdlib (no torch)."""
    import numpy as np

    with open(path, "rb") as f:
        hdr_raw = f.read(8)
        if len(hdr_raw) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        (hdr_len,) = struct.unpack("<Q", hdr_raw)
        if hdr_len > 100 * 1024 * 1024:
            raise ValueError(f"Unreasonable safetensors header size ({hdr_len} bytes) in {path}")
        header = json.loads(f.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len
        meta_raw = header.get("__metadata__") or {}
        meta = {str(k): str(v) for k, v in meta_raw.items()}
        tensors: dict[str, np.ndarray] = {}
        for name, info in header.items():
            if name == "__metadata__":
                continue
            dtype = str(info["dtype"]).upper()
            shape = tuple(int(d) for d in info["shape"])
            start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            f.seek(data_base + start)
            raw = f.read(end - start)
            if len(raw) != end - start:
                raise ValueError(f"Truncated tensor {name!r} in {path}")
            if dtype == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2")
                arr = (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape).copy()
            elif dtype == "F16":
                arr = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
            elif dtype == "F32":
                arr = np.frombuffer(raw, dtype="<f4").astype(np.float32).reshape(shape).copy()
            elif dtype == "F64":
                arr = np.frombuffer(raw, dtype="<f8").astype(np.float32).reshape(shape)
            else:
                raise ValueError(f"Unsupported safetensors dtype {dtype!r} for tensor {name!r} in {path}")
            tensors[name] = arr
    return meta, tensors


def export_safetensors_to_gguf(
    src_path: str | Path,
    dst_path: str | Path | None = None,
    dtype: str = "f16",
) -> Path:
    """Exports a single calibrated `solokv_*.safetensors` file to `solokv_*.gguf` without importing torch."""
    import numpy as np

    try:
        from .plan import sanitize_model_id
    except ImportError:
        from solokv.plan import sanitize_model_id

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

    md, st_tensors = _load_solokv_safetensors_numpy(src)
    for req_key in ("L_fa", "G", "hd", "d_slot", "d_rot", "block_rope_dims"):
        if req_key not in md:
            raise ValueError(f"Missing required SoloKV metadata key {req_key!r} in {src}")
    L_fa = int(md["L_fa"])
    G = int(md["G"])
    hd = int(md["hd"])
    d_rot = int(md["d_rot"])
    d_nope = hd - d_rot
    d_slot = int(md["d_slot"])
    r_dim = int(md["block_rope_dims"])
    d_abs = d_slot - r_dim
    tier = md.get("tier", "fp8").strip().lower()
    q_mode = md.get("quant_mode")
    quant_rope, quant_abs = _resolve_tier_slice_quants(
        tier,
        md.get("quant_rope") or q_mode,
        md.get("quant_abs") or q_mode,
    )

    kv_items: list[tuple[str, str, Any]] = [
        ("str", "general.architecture", "solokv"),
        ("str", "general.name", f"SoloKV-{tier}"),
        ("u32", "general.alignment", GGUF_DEFAULT_ALIGNMENT),
        ("u32", "solokv.version", 2),
        ("str", "solokv.model_id", sanitize_model_id(md.get("model_id", ""))),
        ("str", "solokv.tier", tier),
        ("str", "solokv.quant_rope", quant_rope),
        ("str", "solokv.quant_abs", quant_abs),
        ("u32", "solokv.l_fa", L_fa),
        ("u32", "solokv.n_head_kv", G),
        ("u32", "solokv.head_dim", hd),
        ("u32", "solokv.d_rot", d_rot),
        ("u32", "solokv.d_nope", d_nope),
        ("u32", "solokv.d_slot", d_slot),
        ("u32", "solokv.block_rope_dims", r_dim),
        ("u32", "solokv.d_abs", d_abs),
    ]

    e_kr_all = st_tensors["E_k_rope"]
    d_kr_all = st_tensors["D_k_rope"]
    e_v_all = st_tensors["E_v"]
    d_v_all = st_tensors["D_v"]
    e_kn_all = st_tensors.get("E_k_nope")
    d_kn_all = st_tensors.get("D_k_nope")
    far_k_all = st_tensors.get("far_k_log_scale")

    tensors: list[tuple[str, np.ndarray, int]] = []
    for l in range(L_fa):
        if far_k_all is not None:
            k_sc = np.exp(np.clip(far_k_all[l].astype(np.float32), -1.5, 1.5))  # [G]
        else:
            k_sc = np.ones((G,), dtype=np.float32)

        e_kr = e_kr_all[l].astype(np_dtype)
        d_kr_t = d_kr_all[l].astype(np.float32).reshape(G, d_rot, r_dim) * k_sc.reshape(G, 1, 1)
        d_kr = d_kr_t.reshape(G * d_rot, r_dim).astype(np_dtype)

        tensors.append((f"solokv.fa.{l}.e_k_rope", e_kr, ggml_type))
        tensors.append((f"solokv.fa.{l}.d_k_rope", d_kr, ggml_type))

        if d_nope > 0 and e_kn_all is not None and d_kn_all is not None:
            e_kn = e_kn_all[l].astype(np_dtype)
            d_kn_t = d_kn_all[l].astype(np.float32).reshape(G, d_nope, d_abs) * k_sc.reshape(G, 1, 1)
            d_kn = d_kn_t.reshape(G * d_nope, d_abs).astype(np_dtype)
            tensors.append((f"solokv.fa.{l}.e_k_nope", e_kn, ggml_type))
            tensors.append((f"solokv.fa.{l}.d_k_nope", d_kn, ggml_type))

        e_v = e_v_all[l].astype(np_dtype)
        d_v = d_v_all[l].astype(np_dtype)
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

        # Strip any pre-existing trailing `solokv.*` metadata/tensors from base if re-embedding,
        # and update `split.tensors.count` if embedding into shard 1 of a split GGUF.
        old_skv_indices = [idx for idx, (name, _, _, _) in enumerate(tens_b) if name.startswith("solokv.")]
        n_old_skv = len(old_skv_indices)
        if n_old_skv > 0:
            expected_tail = list(range(len(tens_b) - n_old_skv, len(tens_b)))
            if old_skv_indices != expected_tail:
                raise ValueError(
                    f"Base GGUF {base_p} contains non-trailing solokv.* tensors; pass the unembedded base GGUF."
                )
            first_skv_off = tens_b[old_skv_indices[0]][3]
            tens_b_clean = tens_b[: len(tens_b) - n_old_skv]
            if any(rel_off > first_skv_off for (_, _, _, rel_off) in tens_b_clean):
                raise ValueError(
                    f"Base GGUF {base_p} has base tensors located after solokv.* payload offset {first_skv_off}."
                )
            base_data_size = first_skv_off
        else:
            tens_b_clean = list(tens_b)

        merged_kv: list[tuple[str, int, bytes]] = []
        for k, vt, rv in kv_b:
            if k.startswith("solokv."):
                continue
            if k == "split.tensors.count" and vt in (_GGUF_TYPE_UINT32, 5) and len(rv) == 4:
                fmt = "<I" if vt == _GGUF_TYPE_UINT32 else "<i"
                (old_cnt,) = struct.unpack(fmt, rv)
                rv = struct.pack(fmt, old_cnt - n_old_skv + len(tens_s))
            merged_kv.append((k, vt, rv))
        for k, vt, rv in kv_s:
            if k.startswith("solokv."):
                merged_kv.append((k, vt, rv))

        pad_between = _align_up(base_data_size, align_b) - base_data_size
        skv_offset_shift = base_data_size + pad_between

        merged_tensors: list[tuple[str, list[int], int, int]] = list(tens_b_clean)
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

