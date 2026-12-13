"""Cryptographic and payload-binding primitives for QStegoForge v2."""

from __future__ import annotations

import hashlib
from typing import Union

import numpy as np
from dilithium_py.ml_dsa import ML_DSA_44
from kyber_py.ml_kem import ML_KEM_512

IMG = 256
BLOCK = 16
N_BLOCKS = (IMG // BLOCK) ** 2  # 256 blocks, row-major
SUBDIGEST_BITS = 32
PAYLOAD_BITS_PER_BLOCK = SUBDIGEST_BITS + 1  # 33 bits


def _seed_to_bytes(domain: bytes, seed: int, length: int) -> bytes:
    """Deterministically expand an integer seed with domain separation using SHAKE-256."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an int or None, got {type(seed).__name__}")
    seed_int = int(seed)
    seed_repr = seed_int.to_bytes((seed_int.bit_length() + 8) // 8 or 1, "big", signed=True)
    return hashlib.shake_256(domain + len(seed_repr).to_bytes(4, "big") + seed_repr).digest(length)


def _label_bytes(label: Union[bytes, bytearray, str]) -> bytes:
    if isinstance(label, str):
        return label.encode("utf-8")
    if isinstance(label, (bytes, bytearray)):
        return bytes(label)
    raise TypeError(f"label must be bytes or str, got {type(label).__name__}")


def kem_keygen(seed: int | None = None) -> tuple[bytes, bytes]:
    """Generate an ML-KEM-512 keypair (ek, dk).

    When seed is provided, derives (ek, dk) deterministically via ML_KEM_512.key_derive
    without mutating any process-wide DRBG state.
    """
    if seed is None:
        ek, dk = ML_KEM_512.keygen()
        return ek, dk
    seed64 = _seed_to_bytes(b"QSF2-kem-keygen", seed, 64)
    ek, dk = ML_KEM_512.key_derive(seed64)
    return ek, dk


def kem_encaps(ek: bytes, seed: int | None = None) -> tuple[bytes, bytes]:
    """Encapsulate against ML-KEM-512 ek, returning (ct, K).

    Note: kyber_py.ml_kem.ML_KEM_512.encaps returns (K, ct); this wrapper
    normalizes the order to (ct, K). When seed is provided, uses
    ML_KEM_512._encaps_internal deterministically without mutating global DRBG state.
    """
    if seed is None:
        shared_key, ct = ML_KEM_512.encaps(ek)
        return ct, shared_key
    m = _seed_to_bytes(b"QSF2-kem-encaps", seed, 32)
    shared_key, ct = ML_KEM_512._encaps_internal(ek, m)
    return ct, shared_key


def kem_decaps(dk: bytes, ct: bytes) -> bytes:
    """Decapsulate ML-KEM-512 ciphertext ct with decapsulation key dk, returning K."""
    return ML_KEM_512.decaps(dk, ct)


def sig_keygen(seed: int | None = None) -> tuple[bytes, bytes]:
    """Generate an ML-DSA-44 keypair (pk, sk).

    When seed is provided, derives (pk, sk) deterministically via ML_DSA_44.key_derive
    without mutating any process-wide DRBG state.
    """
    if seed is None:
        pk, sk = ML_DSA_44.keygen()
        return pk, sk
    zeta = _seed_to_bytes(b"QSF2-sig-keygen", seed, 32)
    pk, sk = ML_DSA_44.key_derive(zeta)
    return pk, sk


def sig_sign(sk: bytes, msg: bytes, seed: int | None = None) -> bytes:
    """Sign msg with ML-DSA-44 secret key sk.

    When seed is None, uses OS randomness via ML_DSA_44.sign(..., deterministic=False).
    When seed is provided, derives a 32-byte hedged randomness token from seed and
    calls ML_DSA_44._sign_internal without mutating global DRBG state.
    """
    if not isinstance(msg, (bytes, bytearray)):
        raise TypeError(f"msg must be bytes, got {type(msg).__name__}")
    msg_bytes = bytes(msg)
    if seed is None:
        return ML_DSA_44.sign(sk, msg_bytes, deterministic=False)
    rnd = _seed_to_bytes(b"QSF2-sig-sign", seed, 32)
    # Match FIPS 204 ML_DSA_44.sign formatting with empty context (ctx = b"")
    m_prime = bytes([0, 0]) + msg_bytes
    return ML_DSA_44._sign_internal(sk, m_prime, rnd)


def sig_verify(pk: bytes, msg: bytes, sig: bytes) -> bool:
    """Verify an ML-DSA-44 signature for msg under public key pk."""
    if not isinstance(msg, (bytes, bytearray)):
        raise TypeError(f"msg must be bytes, got {type(msg).__name__}")
    try:
        return bool(ML_DSA_44.verify(pk, bytes(msg), sig))
    except Exception:
        return False


def canonical(img: np.ndarray) -> np.ndarray:
    """Return a contiguous uint8 2D copy of img with bit-plane 0 cleared (img & 0xFE)."""
    arr = np.asarray(img)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D image array, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        raise TypeError(f"Expected uint8 image array, got dtype {arr.dtype}")
    return np.ascontiguousarray(arr & np.uint8(0xFE), dtype=np.uint8)


def global_digest(img: np.ndarray) -> bytes:
    """Compute SHA3-256(b'QSF2-global' + canonical(img).tobytes()) -> 32 bytes."""
    can = canonical(img)
    return hashlib.sha3_256(b"QSF2-global" + can.tobytes()).digest()


def block_digests(img: np.ndarray) -> list[bytes]:
    """Compute 4-byte SHA3-256 sub-digest for each 16x16 block in row-major order."""
    can = canonical(img)
    if can.shape != (IMG, IMG):
        raise ValueError(f"Expected image shape ({IMG}, {IMG}), got {can.shape}")
    blocks_per_side = IMG // BLOCK
    digests: list[bytes] = []
    for by in range(blocks_per_side):
        y0, y1 = by * BLOCK, (by + 1) * BLOCK
        for bx in range(blocks_per_side):
            x0, x1 = bx * BLOCK, (bx + 1) * BLOCK
            b = by * blocks_per_side + bx
            blk = np.ascontiguousarray(can[y0:y1, x0:x1], dtype=np.uint8)
            d = hashlib.sha3_256(b"QSF2-block" + b.to_bytes(2, "big") + blk.tobytes()).digest()[:4]
            digests.append(d)
    return digests


def keystream(K: bytes, label: Union[bytes, bytearray, str], nbits: int) -> np.ndarray:
    """Generate nbits pseudorandom bits (uint8 array, MSB first) via SHAKE-256."""
    if nbits < 0:
        raise ValueError(f"nbits must be non-negative, got {nbits}")
    if nbits == 0:
        return np.zeros(0, dtype=np.uint8)
    lbl = _label_bytes(label)
    nbytes = (nbits + 7) // 8
    raw = hashlib.shake_256(b"QSF2-ks" + len(lbl).to_bytes(4, "big") + lbl + bytes(K)).digest(nbytes)
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="big")
    return bits[:nbits].astype(np.uint8)


class _ShakeByteStream:
    """Deterministic unlimited byte stream backed by counter-mode SHAKE-256."""

    def __init__(self, prefix: bytes, chunk_size: int = 64) -> None:
        self._prefix = prefix
        self._chunk_size = chunk_size
        self._counter = 0
        self._buf = b""
        self._pos = 0

    def read_u32(self) -> int:
        while len(self._buf) - self._pos < 4:
            tail = self._buf[self._pos :]
            nxt = hashlib.shake_256(self._prefix + self._counter.to_bytes(8, "big")).digest(
                self._chunk_size
            )
            self._counter += 1
            self._buf = tail + nxt
            self._pos = 0
        val = int.from_bytes(self._buf[self._pos : self._pos + 4], "big")
        self._pos += 4
        return val


def keyed_permutation(K: bytes, label: Union[bytes, bytearray, str], n: int) -> list[int]:
    """Deterministic Fisher-Yates permutation of 0..n-1 using SHAKE-256 + rejection sampling."""
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if n <= 1:
        return list(range(n))
    if n > (1 << 32):
        raise ValueError(f"n={n} exceeds 32-bit rejection sampler range")

    lbl = _label_bytes(label)
    stream = _ShakeByteStream(b"QSF2-perm" + len(lbl).to_bytes(4, "big") + lbl + bytes(K))
    arr = list(range(n))
    u32_space = 1 << 32

    for i in range(n - 1, 0, -1):
        m = i + 1
        limit = u32_space - (u32_space % m)
        while True:
            r = stream.read_u32()
            if r < limit:
                j = r % m
                break
        arr[i], arr[j] = arr[j], arr[i]
    return arr


def block_payload_bits(img: np.ndarray) -> np.ndarray:
    """Return uint8 array of shape (256, 33): 32-bit sub-digest + 1 global-digest bit per block."""
    g_digest = global_digest(img)
    g_bits = np.unpackbits(np.frombuffer(g_digest, dtype=np.uint8), bitorder="big")
    b_digests = block_digests(img)

    out = np.zeros((N_BLOCKS, PAYLOAD_BITS_PER_BLOCK), dtype=np.uint8)
    for b in range(N_BLOCKS):
        b_bits = np.unpackbits(np.frombuffer(b_digests[b], dtype=np.uint8), bitorder="big")
        out[b, :SUBDIGEST_BITS] = b_bits
        out[b, SUBDIGEST_BITS] = g_bits[b]
    return out


def encrypt_payload(bits: np.ndarray, K: bytes) -> np.ndarray:
    """Encrypt bit array by XORing with keystream(K, b'payload', bits.size)."""
    arr = np.asarray(bits, dtype=np.uint8)
    ks = keystream(K, b"payload", arr.size).reshape(arr.shape)
    return (arr ^ ks).astype(np.uint8)


def decrypt_payload(bits: np.ndarray, K: bytes) -> np.ndarray:
    """Decrypt bit array by XORing with keystream(K, b'payload', bits.size)."""
    return encrypt_payload(bits, K)


def block_sites(K: bytes, b: int) -> list[int]:
    """Return the 33 embedding pixel offsets (row*16 + col) inside block b."""
    if not (0 <= b < N_BLOCKS):
        raise ValueError(f"Block index b must be in [0, {N_BLOCKS}), got {b}")
    perm = keyed_permutation(K, b"perm" + b.to_bytes(2, "big"), BLOCK * BLOCK)
    return perm[:PAYLOAD_BITS_PER_BLOCK]

