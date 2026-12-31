"""``household-admin check``: report reachable names/addresses, whether an mDNS name was taken, port binding, TLS fingerprint,
and whether a local firewall may be in the way (as far as can be known from this machine)."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from household_admin import mdns, ports, tls


@dataclass(frozen=True)
class FirewallStatus:
    state: str  # "open" | "blocked" | "unknown"
    summary: str
    detail: str = ""


@dataclass(frozen=True)
class CheckReport:
    backend: str
    claims: list[mdns.NameClaim]
    addresses: list[str]
    port: int
    port_tried: list[tuple[int, ports.BindStatus]]
    redirect_from_80: bool
    tls: bool
    tls_fingerprint: str
    urls: list[str]
    firewall: FirewallStatus
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "mdns_backend": self.backend,
            "names": [{"requested": c.requested, "actual": c.actual, "host": c.host, "taken": c.taken, "ok": c.ok, "error": c.error} for c in self.claims],
            "addresses": self.addresses,
            "port": self.port,
            "port_tried": [{"port": p, "status": s} for p, s in self.port_tried],
            "redirect_from_80": self.redirect_from_80,
            "tls": self.tls,
            "tls_fingerprint": self.tls_fingerprint,
            "urls": self.urls,
            "firewall": {"state": self.firewall.state, "summary": self.firewall.summary, "detail": self.firewall.detail},
            "warnings": self.warnings,
        }


def check_firewall(
    port: int,
    *,
    mdns_on: bool,
    redirect_80: bool,
    which: Callable[[str], str | None] = shutil.which,
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> FirewallStatus:
    """Best-effort read-only check of the local firewall. Never elevates or changes rules."""
    needed_tcp = [port] + ([80] if redirect_80 and port != 80 else [])
    hint = f"Ensure TCP {', '.join(str(p) for p in needed_tcp)}" + (" and UDP 5353 (mDNS)" if mdns_on else "") + " are allowed on your home network."
    if which("ufw"):
        try:
            done = run(["ufw", "status"], capture_output=True, text=True, timeout=3, check=False)
            out = (done.stdout or "").strip()
            if done.returncode == 0 and out:
                low = out.lower()
                if "status: inactive" in low:
                    return FirewallStatus("open", "ufw is inactive.", "")
                if "status: active" in low:
                    missing = [f"tcp/{p}" for p in needed_tcp if not _ufw_allows(low, p, "tcp")]
                    if mdns_on and not _ufw_allows(low, 5353, "udp"):
                        missing.append("udp/5353")
                    if missing:
                        return FirewallStatus("blocked", f"ufw is active and no allow rule was found for {', '.join(missing)}.", hint)
                    return FirewallStatus("open", "ufw is active and allows the admin port" + (" and mDNS." if mdns_on else "."), "")
        except (OSError, subprocess.TimeoutExpired):
            pass
    if which("nft"):
        try:
            done = run(["nft", "list", "ruleset"], capture_output=True, text=True, timeout=3, check=False)
            if done.returncode == 0:
                text = (done.stdout or "").lower()
                if not text.strip():
                    return FirewallStatus("open", "nftables has no rules loaded.", "")
                if "policy drop" in text or "policy reject" in text:
                    missing = [f"tcp/{p}" for p in needed_tcp if f"dport {p}" not in text]
                    if mdns_on and "dport 5353" not in text:
                        missing.append("udp/5353")
                    if missing:
                        return FirewallStatus("blocked", f"nftables drops/rejects by default and may block {', '.join(missing)}.", hint)
                return FirewallStatus("unknown", "nftables rules are loaded; could not prove reachability from here.", hint)
        except (OSError, subprocess.TimeoutExpired):
            pass
    return FirewallStatus("unknown", "Cannot tell whether a firewall is in the way from here (no readable ufw or nftables status).", hint)


def _ufw_allows(lower_output: str, port: int, proto: str) -> bool:
    for line in lower_output.splitlines():
        if "allow" not in line:
            continue
        if f"{port}/{proto}" in line or f"{port} " in line:
            return True
        if proto == "udp" and port == 5353 and "mdns" in line:
            return True
        if proto == "tcp" and port == 80 and ("http" in line and "https" not in line):
            return True
        if proto == "tcp" and port == 443 and "https" in line:
            return True
    return False


def build_urls(*, scheme: str, port: int, claims: Sequence[mdns.NameClaim], addresses: Sequence[str], lan: bool) -> list[str]:
    default_port = 443 if scheme == "https" else 80
    suffix = "" if port == default_port else f":{port}"
    out: list[str] = []
    for c in claims:
        if c.ok:
            out.append(f"{scheme}://{c.host}{suffix}/")
    shown_addrs = addresses if lan else ["127.0.0.1", "localhost"]
    for a in shown_addrs:
        out.append(f"{scheme}://{mdns.format_host_for_url(a)}{suffix}/")
    return list(dict.fromkeys(out))


def run_check(
    *,
    host: str,
    port: int | None,
    auto_port: bool,
    primary_name: str,
    use_tls: bool,
    self_signed: bool,
    tls_cert: Path | None,
    folder: Path | None = None,
    addresses: Sequence[str] | None = None,
    binder: Callable[[str, int], ports.BindStatus] = ports.probe_bind,
    mdns_backend: str | None = None,
    is_taken: Callable[[str], bool] | None = None,
    fw_which: Callable[[str], str | None] = shutil.which,
    fw_run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> CheckReport:
    """Inspect how the admin page can be reached without changing anything."""
    lan = host not in ("127.0.0.1", "localhost", "::1")
    addrs = list(addresses) if addresses is not None else mdns.local_addresses()
    scheme = "https" if use_tls else "http"
    warnings: list[str] = []

    if lan and mdns.normalize_name(primary_name) != mdns.OFF:
        backend, claims = mdns.check_mdns_names(primary_name, backend=mdns_backend, is_taken=is_taken)
        for c in claims:
            if c.taken and c.ok:
                warnings.append(f"Name {mdns.fqdn(c.requested)} was taken on this network; using {c.host}.")
            elif not c.ok:
                warnings.append(f"Could not claim {mdns.fqdn(c.requested)}: {c.error}.")
    else:
        backend, claims = (mdns.OFF if not lan else mdns.normalize_name(primary_name)), []

    chosen_port = port if port is not None else ports.FALLBACK_PORT
    tried: list[tuple[int, ports.BindStatus]] = []
    if auto_port:
        try:
            choice = ports.pick_port(host, tls=use_tls, fallback=chosen_port, binder=binder)
            chosen_port, tried = choice.port, choice.tried
        except OSError as exc:
            warnings.append(str(exc))
            tried = [(p, binder(host, p)) for p in ports.preferred_ports(tls=use_tls, fallback=chosen_port)]
    else:
        status = binder(host, chosen_port)
        tried = [(chosen_port, status)]
        if status == "in_use":
            warnings.append(f"Port {chosen_port} is already in use.")
        elif status == "denied":
            warnings.append(f"Port {chosen_port} cannot be bound without CAP_NET_BIND_SERVICE.")

    redirect_80 = lan and chosen_port != 80 and binder(host, 80) == "ok"
    fp = ""
    if self_signed and folder is not None:
        cert_file = folder / "admin" / tls.CERT_NAME
        if cert_file.is_file():
            try:
                fp = tls.cert_fingerprint(cert_file)
            except Exception:  # noqa: BLE001
                warnings.append("Existing self-signed certificate could not be read.")
    elif tls_cert is not None and tls_cert.is_file():
        try:
            fp = tls.cert_fingerprint(tls_cert)
        except Exception:  # noqa: BLE001
            warnings.append("Configured TLS certificate could not be read.")

    if lan and not use_tls:
        warnings.append("Plain HTTP on the home network is not allowed: anyone observing or tampering with traffic can act as the owner and capture your password, session cookie, tokens, satellite keys, and settings.")

    fw = check_firewall(chosen_port, mdns_on=bool(claims), redirect_80=redirect_80, which=fw_which, run=fw_run)
    urls = build_urls(scheme=scheme, port=chosen_port, claims=claims, addresses=addrs, lan=lan)
    return CheckReport(
        backend=backend,
        claims=claims,
        addresses=addrs,
        port=chosen_port,
        port_tried=tried,
        redirect_from_80=redirect_80,
        tls=use_tls,
        tls_fingerprint=fp,
        urls=urls,
        firewall=fw,
        warnings=warnings,
    )


def format_report(report: CheckReport) -> str:
    lines = ["On My Say-So admin check", ""]
    lines.append(f"  mDNS backend: {report.backend}")
    if report.claims:
        for c in report.claims:
            state = "TAKEN -> using " + c.host if c.taken and c.ok else ("unavailable (" + c.error + ")" if not c.ok else "free")
            lines.append(f"  Name {mdns.fqdn(c.requested)}: {state}")
    lines.append(f"  Port: {report.port}" + (" (with redirect from port 80)" if report.redirect_from_80 else ""))
    for p, status in report.port_tried:
        if p != report.port:
            lines.append(f"    tried port {p}: {status}")
    lines.append(f"  TLS: {'on' if report.tls else 'off (plain HTTP)'}" + (f" (SHA-256: {report.tls_fingerprint})" if report.tls_fingerprint else ""))
    lines.append("  Reachable at:")
    for url in report.urls:
        lines.append(f"    {url}")
    lines.append(f"  Firewall: {report.firewall.state} — {report.firewall.summary}")
    if report.firewall.detail:
        lines.append(f"    {report.firewall.detail}")
    for w in report.warnings:
        lines.append(f"  Warning: {w}")
    return "\n".join(lines) + "\n"
