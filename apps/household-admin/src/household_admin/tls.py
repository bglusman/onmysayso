"""Self-signed TLS certificate generation and SHA-256 fingerprint for the admin page.

Uses ``cryptography`` (already in ``uv.lock`` via ``esphome-satellite`` -> ``aioesphomeapi``). Certificates include all advertised host
names and local IP addresses as Subject Alternative Names, and are kept across restarts while valid and covering the current names.
"""

from __future__ import annotations

import datetime
import ipaddress
import os
import secrets
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from household_admin.files import private_dir

CERT_NAME = "tls-cert.pem"
KEY_NAME = "tls-key.pem"
VALID_DAYS = 397  # matches modern browser leaf-cert validity caps
WARNING_EXPLANATION = (
    "Because this certificate was made on this computer rather than signed by a public authority, your browser will show a warning "
    "(\"Your connection is not private\" or \"Potential security risk\"). That is expected for a home server. Check that the certificate "
    "fingerprint shown by your browser matches the one printed next to the one-time code before choosing to continue."
)


@dataclass(frozen=True)
class TlsCert:
    cert_path: Path
    key_path: Path
    fingerprint: str  # SHA-256 colon-separated uppercase hex
    names: tuple[str, ...]
    created: bool = False


def format_fingerprint(digest: bytes) -> str:
    return ":".join(f"{b:02X}" for b in digest)


def _san_entries(names: Sequence[str], addresses: Sequence[str]) -> tuple[list[str], list[ipaddress.IPv4Address | ipaddress.IPv6Address]]:
    dns: dict[str, None] = {"localhost": None}
    ips: dict[ipaddress.IPv4Address | ipaddress.IPv6Address, None] = {ipaddress.ip_address("127.0.0.1"): None}
    for n in names:
        clean = n.strip().lower().rstrip(".")
        if clean:
            try:
                ips[ipaddress.ip_address(clean.strip("[]"))] = None
            except ValueError:
                dns[clean] = None
    for a in addresses:
        try:
            ips[ipaddress.ip_address(a.strip("[]"))] = None
        except ValueError:
            continue
    return list(dns), list(ips)


def cert_fingerprint(cert_path: Path) -> str:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes

    cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
    return format_fingerprint(cert.fingerprint(hashes.SHA256()))


def _cert_covers(
    cert_path: Path,
    key_path: Path,
    wanted_dns: list[str],
    stable_ips: list[ipaddress.IPv4Address | ipaddress.IPv6Address],
    now: datetime.datetime,
) -> str | None:
    """Return the fingerprint if the existing cert/key pair is private, valid, matching, and covers the stable names."""
    if cert_path.is_symlink() or key_path.is_symlink() or not (cert_path.is_file() and key_path.is_file()):
        return None
    if stat.S_IMODE(key_path.lstat().st_mode) & 0o077:
        return None
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization

    try:
        cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
        if cert.not_valid_before_utc > now or cert.not_valid_after_utc <= now + datetime.timedelta(days=7):
            return None
        key = serialization.load_pem_private_key(key_path.read_bytes(), password=None)
        cert_pub = cert.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
        key_pub = key.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
        if cert_pub != key_pub:
            return None
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        have_dns = {d.lower() for d in san.get_values_for_type(x509.DNSName)}
        have_ips = set(san.get_values_for_type(x509.IPAddress))
    except Exception:  # noqa: BLE001
        return None
    if not set(wanted_dns) <= have_dns or not set(stable_ips) <= have_ips:
        return None
    return format_fingerprint(cert.fingerprint(hashes.SHA256()))


def ensure_self_signed(
    admin_dir: Path,
    *,
    names: Sequence[str],
    addresses: Sequence[str] = (),
    stable_ips: Sequence[str] = (),
    now: datetime.datetime | None = None,
) -> TlsCert:
    """Create or reuse a self-signed EC P-256 certificate in ``admin_dir`` covering ``names`` and ``addresses``.

    Only ``names`` and ``stable_ips`` (plus ``localhost`` and ``127.0.0.1``) trigger regeneration on restart, so DHCP or
    temporary IPv6 / bridge address changes do not churn the certificate.
    """
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    folder = private_dir(admin_dir)
    cert_path = folder / CERT_NAME
    key_path = folder / KEY_NAME
    wanted_dns, wanted_ips = _san_entries(names, addresses)
    _, required_ips = _san_entries((), stable_ips)
    moment = now or datetime.datetime.now(datetime.timezone.utc)
    if (fp := _cert_covers(cert_path, key_path, wanted_dns, required_ips, moment)) is not None:
        return TlsCert(cert_path=cert_path, key_path=key_path, fingerprint=fp, names=tuple(wanted_dns), created=False)

    key = ec.generate_private_key(ec.SECP256R1())
    common = wanted_dns[0] if wanted_dns else "localhost"
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common)])
    san_list: list[x509.GeneralName] = [*(x509.DNSName(d) for d in wanted_dns), *(x509.IPAddress(ip) for ip in wanted_ips)]
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(moment - datetime.timedelta(minutes=5))
        .not_valid_after(moment + datetime.timedelta(days=VALID_DAYS))
        .add_extension(x509.SubjectAlternativeName(san_list), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(digital_signature=True, key_encipherment=False, content_commitment=False, data_encipherment=False, key_agreement=False,
                          key_cert_sign=False, crl_sign=False, encipher_only=False, decipher_only=False),
            critical=True,
        )
        .add_extension(x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(key, hashes.SHA256())
    )
    key_bytes = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    cert_bytes = cert.public_bytes(serialization.Encoding.PEM)
    _write_bytes(key_path, key_bytes, 0o600)
    _write_bytes(cert_path, cert_bytes, 0o644)
    return TlsCert(cert_path=cert_path, key_path=key_path, fingerprint=format_fingerprint(cert.fingerprint(hashes.SHA256())), names=tuple(wanted_dns), created=True)


def _write_bytes(path: Path, data: bytes, mode: int) -> None:
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(6)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
