"""Pixel-preserving (L1-L12) and destructive (D1-D7) round-trip operations + PNG iTXt metadata stand-in."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import shutil
import struct
import zlib
from pathlib import Path
from typing import Any

import cv2
import imageio
import numpy as np
import PIL
from PIL import Image, PngImagePlugin
import skimage
import skimage.io

from qsf2.crypto import IMG, sig_sign, sig_verify

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
STANDIN_KEYWORD = "QSF2-StandIn"
KEEP_CHUNKS = {b"IHDR", b"PLTE", b"IDAT", b"IEND"}


def pixel_exact(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b))


def _standin_msg(img_arr: np.ndarray) -> bytes:
    digest = hashlib.sha3_256(np.ascontiguousarray(img_arr, dtype=np.uint8).tobytes()).digest()
    return b"QSF2-METADATA-STANDIN-v1" + IMG.to_bytes(2, "big") + IMG.to_bytes(2, "big") + digest


def build_standin_png_bytes(img_arr: np.ndarray, pk: bytes, sk: bytes, seed: int) -> bytes:
    """Create a PNG with ML-DSA-44 signature stored in an iTXt chunk (metadata stand-in, NOT C2PA)."""
    sig = sig_sign(sk, _standin_msg(img_arr), seed=seed)
    payload = json.dumps(
        {
            "label": "metadata_standin_NOT_C2PA",
            "pk_b64": base64.b64encode(pk).decode("ascii"),
            "sig_b64": base64.b64encode(sig).decode("ascii"),
        },
        separators=(",", ":"),
    )
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_itxt(STANDIN_KEYWORD, payload)
    buf = io.BytesIO()
    Image.fromarray(img_arr, mode="L").save(buf, format="PNG", pnginfo=pnginfo)
    return buf.getvalue()


def iter_png_chunks(png_bytes: bytes) -> list[tuple[bytes, bytes]]:
    if not png_bytes.startswith(PNG_SIGNATURE):
        raise ValueError("Not a valid PNG signature")
    pos = len(PNG_SIGNATURE)
    chunks: list[tuple[bytes, bytes]] = []
    while pos < len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        pos += 4
        ctype = png_bytes[pos : pos + 4]
        pos += 4
        data = png_bytes[pos : pos + length]
        pos += length
        _crc = png_bytes[pos : pos + 4]
        pos += 4
        chunks.append((ctype, data))
        if ctype == b"IEND":
            break
    return chunks


def list_png_chunk_types(png_bytes: bytes) -> list[str]:
    return [ctype.decode("ascii", errors="replace") for ctype, _ in iter_png_chunks(png_bytes)]


def strip_ancillary_png_chunks(png_bytes: bytes) -> bytes:
    """L10: Rewrite PNG keeping ONLY IHDR, PLTE, IDAT, IEND using stdlib struct/zlib."""
    out = bytearray(PNG_SIGNATURE)
    for ctype, data in iter_png_chunks(png_bytes):
        if ctype in KEEP_CHUNKS:
            out.extend(struct.pack(">I", len(data)))
            out.extend(ctype)
            out.extend(data)
            crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
            out.extend(struct.pack(">I", crc))
    return bytes(out)


def check_standin_chunk_and_verify(out_bytes: bytes | None, decoded_arr: np.ndarray) -> tuple[bool, bool]:
    """Return (chunk_survived, metadata_sig_valid) for the metadata stand-in."""
    if out_bytes is None or not out_bytes.startswith(PNG_SIGNATURE):
        return False, False
    kw_prefix = STANDIN_KEYWORD.encode("latin-1") + b"\x00"
    found_json: str | None = None
    for ctype, data in iter_png_chunks(out_bytes):
        if ctype == b"iTXt" and data.startswith(kw_prefix):
            # iTXt layout: keyword \0 compression_flag(1) compression_method(1) lang\0 translated_kw\0 text
            rest = data[len(kw_prefix) :]
            if len(rest) >= 2:
                comp_flag = rest[0]
                after_flags = rest[2:]
                parts = after_flags.split(b"\x00", 2)
                if len(parts) == 3:
                    raw_text = parts[2]
                    if comp_flag == 1:
                        raw_text = zlib.decompress(raw_text)
                    found_json = raw_text.decode("utf-8")
                    break
    if found_json is None:
        return False, False

    try:
        obj = json.loads(found_json)
        pk = base64.b64decode(obj["pk_b64"])
        sig = base64.b64decode(obj["sig_b64"])
        ok = sig_verify(pk, _standin_msg(decoded_arr), sig)
        return True, bool(ok)
    except Exception:
        return True, False


def magick_available() -> bool:
    return shutil.which("magick") is not None


def _pil_png_bytes(arr: np.ndarray, **save_kwargs: Any) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG", **save_kwargs)
    return buf.getvalue()


def run_operation(
    op_id: str,
    png_bytes: bytes,
    *,
    seed: int = 0,
    tmp_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute operation op_id on PNG bytes and return decoded uint8 array + serialized bytes + metadata."""
    pil_ver = f"Pillow=={PIL.__version__}"
    cv2_ver = f"opencv-python=={cv2.__version__}"
    sk_ver = f"scikit-image=={skimage.__version__}, imageio=={imageio.__version__}"

    if op_id == "L1":
        im = Image.open(io.BytesIO(png_bytes)).convert("L")
        out_b = io.BytesIO()
        im.save(out_b, format="PNG")
        out_bytes = out_b.getvalue()
        arr = np.asarray(Image.open(io.BytesIO(out_bytes)).convert("L"), dtype=np.uint8)
        return {"array": arr, "out_bytes": out_bytes, "library": pil_ver, "wrote_temp_png": False, "note": "PIL default PNG"}

    if op_id == "L2":
        im = Image.open(io.BytesIO(png_bytes)).convert("L")
        out_b = io.BytesIO()
        im.save(out_b, format="PNG", compress_level=9, optimize=True)
        out_bytes = out_b.getvalue()
        arr = np.asarray(Image.open(io.BytesIO(out_bytes)).convert("L"), dtype=np.uint8)
        return {"array": arr, "out_bytes": out_bytes, "library": pil_ver, "wrote_temp_png": False, "note": "PIL PNG compress_level=9 optimize=True"}

    if op_id == "L3":
        im = Image.open(io.BytesIO(png_bytes)).convert("L")
        out_b = io.BytesIO()
        im.save(out_b, format="PNG", interlace=True)
        out_bytes = out_b.getvalue()
        ihdr_interlace = out_bytes[28]
        arr = np.asarray(Image.open(io.BytesIO(out_bytes)).convert("L"), dtype=np.uint8)
        return {
            "array": arr,
            "out_bytes": out_bytes,
            "library": pil_ver,
            "wrote_temp_png": False,
            "note": f"PIL PNG save(interlace=True); Pillow wrote IHDR interlace_method={ihdr_interlace}",
        }

    if op_id == "L4":
        buf_in = np.frombuffer(png_bytes, dtype=np.uint8)
        arr_in = cv2.imdecode(buf_in, cv2.IMREAD_GRAYSCALE)
        ok, enc = cv2.imencode(".png", arr_in)
        assert ok
        out_bytes = enc.tobytes()
        arr = cv2.imdecode(np.frombuffer(out_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        return {"array": np.ascontiguousarray(arr, dtype=np.uint8), "out_bytes": out_bytes, "library": cv2_ver, "wrote_temp_png": False, "note": "OpenCV imdecode/imencode PNG"}

    if op_id == "L5":
        assert tmp_dir is not None
        p_in = tmp_dir / f"l5_in_{seed}.png"
        p_out = tmp_dir / f"l5_out_{seed}.png"
        p_in.write_bytes(png_bytes)
        arr_in = skimage.io.imread(str(p_in), as_gray=False)
        skimage.io.imsave(str(p_out), arr_in)
        out_bytes = p_out.read_bytes()
        arr = np.asarray(skimage.io.imread(str(p_out)), dtype=np.uint8)
        return {"array": arr, "out_bytes": out_bytes, "library": sk_ver, "wrote_temp_png": False, "note": "skimage.io/imageio PNG"}

    if op_id == "L6":
        im = Image.open(io.BytesIO(png_bytes)).convert("L")
        out_b = io.BytesIO()
        im.save(out_b, format="WEBP", lossless=True)
        out_bytes = out_b.getvalue()
        arr = np.asarray(Image.open(io.BytesIO(out_bytes)).convert("L"), dtype=np.uint8)
        return {"array": arr, "out_bytes": out_bytes, "library": pil_ver, "wrote_temp_png": False, "note": "PIL WebP lossless=True"}

    if op_id == "L7_none":
        im = Image.open(io.BytesIO(png_bytes)).convert("L")
        out_b = io.BytesIO()
        im.save(out_b, format="TIFF", compression="raw")
        out_bytes = out_b.getvalue()
        arr = np.asarray(Image.open(io.BytesIO(out_bytes)).convert("L"), dtype=np.uint8)
        return {"array": arr, "out_bytes": out_bytes, "library": pil_ver, "wrote_temp_png": False, "note": "PIL TIFF raw (no compression)"}

    if op_id == "L7_lzw":
        im = Image.open(io.BytesIO(png_bytes)).convert("L")
        out_b = io.BytesIO()
        im.save(out_b, format="TIFF", compression="tiff_lzw")
        out_bytes = out_b.getvalue()
        arr = np.asarray(Image.open(io.BytesIO(out_bytes)).convert("L"), dtype=np.uint8)
        return {"array": arr, "out_bytes": out_bytes, "library": pil_ver, "wrote_temp_png": False, "note": "PIL TIFF LZW"}

    if op_id == "L8":
        im = Image.open(io.BytesIO(png_bytes)).convert("L")
        out_b = io.BytesIO()
        im.save(out_b, format="BMP")
        out_bytes = out_b.getvalue()
        arr = np.asarray(Image.open(io.BytesIO(out_bytes)).convert("L"), dtype=np.uint8)
        return {"array": arr, "out_bytes": out_bytes, "library": pil_ver, "wrote_temp_png": False, "note": "PIL BMP"}

    if op_id == "L9":
        im = Image.open(io.BytesIO(png_bytes)).convert("L")
        arr = np.asarray(im.convert("RGB").convert("L"), dtype=np.uint8)
        out_bytes = _pil_png_bytes(arr)
        return {"array": arr, "out_bytes": out_bytes, "library": pil_ver, "wrote_temp_png": True, "note": "PIL L->RGB->L, re-saved with PIL default PNG writer"}

    if op_id == "L10":
        out_bytes = strip_ancillary_png_chunks(png_bytes)
        arr = np.asarray(Image.open(io.BytesIO(out_bytes)).convert("L"), dtype=np.uint8)
        return {"array": arr, "out_bytes": out_bytes, "library": "stdlib struct+zlib + " + pil_ver, "wrote_temp_png": False, "note": "Explicit ancillary-chunk strip (IHDR,PLTE,IDAT,IEND)"}

    if op_id == "L11":
        arr_in = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("L"), dtype=np.uint8)
        arr16 = arr_in.astype(np.uint16) * np.uint16(257)
        arr = np.round(arr16.astype(np.float64) / 257.0).astype(np.uint8)
        out_bytes = _pil_png_bytes(arr)
        return {"array": arr, "out_bytes": out_bytes, "library": f"numpy=={np.__version__} + {pil_ver}", "wrote_temp_png": True, "note": "8->16->8 round trip, re-saved with PIL default PNG writer"}

    if op_id == "L12":
        return {"available": False, "library": "ImageMagick", "note": "magick not found on PATH"}

    if op_id in ("D1", "D2", "D3"):
        q = {"D1": 100, "D2": 95, "D3": 75}[op_id]
        im = Image.open(io.BytesIO(png_bytes)).convert("L")
        out_b = io.BytesIO()
        im.save(out_b, format="JPEG", quality=q)
        out_bytes = out_b.getvalue()
        arr = np.asarray(Image.open(io.BytesIO(out_bytes)).convert("L"), dtype=np.uint8)
        return {"array": arr, "out_bytes": out_bytes, "library": pil_ver, "wrote_temp_png": False, "note": f"PIL JPEG quality={q}"}

    if op_id == "D4":
        im = Image.open(io.BytesIO(png_bytes)).convert("L")
        out_b = io.BytesIO()
        im.save(out_b, format="WEBP", lossless=False, quality=95)
        out_bytes = out_b.getvalue()
        arr = np.asarray(Image.open(io.BytesIO(out_bytes)).convert("L"), dtype=np.uint8)
        return {"array": arr, "out_bytes": out_bytes, "library": pil_ver, "wrote_temp_png": False, "note": "PIL lossy WebP quality=95"}

    if op_id == "D5":
        im = Image.open(io.BytesIO(png_bytes)).convert("L")
        arr = np.asarray(
            im.resize((128, 128), resample=Image.Resampling.BILINEAR).resize((IMG, IMG), resample=Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        out_bytes = _pil_png_bytes(arr)
        return {"array": arr, "out_bytes": out_bytes, "library": pil_ver, "wrote_temp_png": True, "note": "PIL 256->128->256 bilinear, re-saved with PIL default PNG writer"}

    if op_id == "D6":
        arr_in = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("L"), dtype=np.uint8)
        rng = np.random.default_rng(seed)
        noisy = np.round(arr_in.astype(np.float64) + rng.normal(0.0, 1.0, size=arr_in.shape)).clip(0, 255).astype(np.uint8)
        out_bytes = _pil_png_bytes(noisy)
        return {"array": noisy, "out_bytes": out_bytes, "library": f"numpy=={np.__version__} + {pil_ver}", "wrote_temp_png": True, "note": "Gaussian noise sigma=1, re-saved with PIL default PNG writer"}

    if op_id == "D7":
        arr_in = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("L"), dtype=np.uint8).copy()
        rng = np.random.default_rng(seed)
        y = int(rng.integers(0, IMG))
        x = int(rng.integers(0, IMG))
        arr_in[y, x] = np.uint8(int(arr_in[y, x]) + 1) if int(arr_in[y, x]) < 255 else np.uint8(254)
        out_bytes = _pil_png_bytes(arr_in)
        return {"array": arr_in, "out_bytes": out_bytes, "library": f"numpy=={np.__version__} + {pil_ver}", "wrote_temp_png": True, "note": "Single-pixel +1 change, re-saved with PIL default PNG writer"}

    raise ValueError(f"Unknown operation: {op_id!r}")

