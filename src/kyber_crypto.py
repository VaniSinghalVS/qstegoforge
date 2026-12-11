"""
kyber_crypto.py — CRYSTALS-Kyber Post-Quantum Cryptography Layer
Handles key generation, watermark encryption via Kyber KEM,
and SHA-3 hashing for the QStegoForge pipeline.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import hashlib
import secrets
import numpy as np
from kyber_py.kyber import Kyber512
import config


def generate_keypair():
    """Generate a Kyber512 public/private key pair."""
    public_key, private_key = Kyber512.keygen()
    print(f"[Kyber] Public key size  : {len(public_key)} bytes")
    print(f"[Kyber] Private key size : {len(private_key)} bytes")
    return public_key, private_key


def encrypt_watermark(public_key: bytes) -> tuple:
    """
    Encapsulate a shared secret using the public key.
    The shared secret becomes our watermark encryption key.
    """
    shared_secret, ciphertext = Kyber512.encaps(public_key)
    print(f"[Kyber] Ciphertext size    : {len(ciphertext)} bytes")
    print(f"[Kyber] Shared secret size : {len(shared_secret)} bytes")
    return ciphertext, shared_secret


def decrypt_watermark(private_key: bytes, ciphertext: bytes) -> bytes:
    """Decapsulate and recover the shared secret using the private key."""
    shared_secret = Kyber512.decaps(private_key, ciphertext)    
    return shared_secret


from cryptography.hazmat.primitives.kdf.hkdf import HKDFExpand
from cryptography.hazmat.primitives import hashes

def generate_watermark_payload(shared_secret: bytes) -> np.ndarray:
    """
    Derive a fixed-length watermark bit array from the shared secret
    using HKDF-Expand (RFC 5869) with SHA3-256.
    """
    num_bytes = config.WATERMARK_BITS // 8
    
    hkdf_payload = HKDFExpand(
        algorithm=hashes.SHA3_256(),
        length=num_bytes,
        info=b"qstegoforge-watermark-payload-v1"
    )
    payload_bytes = hkdf_payload.derive(shared_secret)

    all_bits = []
    for byte in payload_bytes:
        all_bits.extend([int(b) for b in format(byte, '08b')])

    payload = all_bits[:config.WATERMARK_BITS]
    return np.array(payload, dtype=np.uint8)


def generate_position_seed(shared_secret: bytes, patch_index: int = None) -> int:
    """
    Derive a seed for pseudo-random position selection from the shared secret
    using HKDF-Expand with SHA3-256. Includes patch index for domain separation.
    """
    info = b"qstegoforge-position-seed-v1"
    if patch_index is not None:
        info += b"-patch-" + str(patch_index).encode()
        
    hkdf_seed = HKDFExpand(
        algorithm=hashes.SHA3_256(),
        length=32,
        info=info
    )
    seed_bytes = hkdf_seed.derive(shared_secret)
    # Convert 32 bytes to a seed integer
    return int.from_bytes(seed_bytes[:4], byteorder='big')


def compute_image_hash(img: np.ndarray) -> str:
    """Compute SHA-3 hash of an image array for tamper detection."""
    return hashlib.new(config.HASH_ALGORITHM, img.tobytes()).hexdigest()


def verify_shared_secrets(secret1: bytes, secret2: bytes) -> bool:
    """Constant-time comparison of two shared secrets."""
    return secrets.compare_digest(secret1, secret2)


if __name__ == "__main__":
    print("=== Testing Kyber Crypto Pipeline ===\n")

    pub_key, priv_key = generate_keypair()

    ciphertext, secret_sender = encrypt_watermark(pub_key)

    secret_receiver = decrypt_watermark(priv_key, ciphertext)

    match = verify_shared_secrets(secret_sender, secret_receiver)
    print(f"\n[Kyber] Shared secrets match : {match}")

    payload = generate_watermark_payload(secret_sender)
    print(f"[SHA-3] Watermark payload    : {len(payload)} bits")
    print(f"[SHA-3] First 16 bits        : {payload[:16]}")

    print("\n=== Kyber Crypto: OK ===")
