"""Generate an RSA key pair for the Snowflake agent user.

Writes keys/rsa_key.p8 (private, never commit it) and prints the public key
body to paste into RSA_PUBLIC_KEY in sql/05_agent_setup.sql.

Usage:
    python scripts/generate_keypair.py
"""
from __future__ import annotations

from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

keys = Path("keys")
keys.mkdir(exist_ok=True)
private_path = keys / "rsa_key.p8"
if private_path.exists():
    raise SystemExit(f"{private_path} already exists. Delete it first if you want a new key.")

key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
private_path.write_bytes(
    key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
)
private_path.chmod(0o600)

public_pem = key.public_key().public_bytes(
    encoding=serialization.Encoding.PEM,
    format=serialization.PublicFormat.SubjectPublicKeyInfo,
).decode()
body = "".join(line for line in public_pem.splitlines() if "-----" not in line)
(keys / "rsa_key.pub").write_text(public_pem)

print(f"Private key written to {private_path} (keep it secret; keys/ is gitignored).\n")
print("Paste this into RSA_PUBLIC_KEY in sql/05_agent_setup.sql:\n")
print(body)
