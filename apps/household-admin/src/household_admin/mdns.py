"""Advertise the admin page on the home network over mDNS (sayso.local, onmysayso.local).

Prefers Avahi on Linux when ``avahi-publish-address``, ``avahi-publish-service`` and the Avahi daemon socket are present; otherwise uses
the pure-Python ``zeroconf`` package (already in ``uv.lock`` via ``esphome-satellite`` -> ``aioesphomeapi``), which also works inside
LXC containers without Avahi.

No outbound connections are made here; local addresses are read via ``ifaddr``.
"""

from __future__ import annotations

import ipaddress
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

log = logging.getLogger("household_admin")

DEFAULT_NAME = "sayso"
SECOND_NAME = "onmysayso"
OFF = "off"
MAX_SUFFIX = 20
_LABEL = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_AVAHI_SOCKETS = (Path("/run/avahi-daemon/socket"), Path("/var/run/avahi-daemon/socket"))


def normalize_name(value: str) -> str:
    """Validate and normalize an mDNS host label (without ``.local``), or return ``"off"``."""
    raw = value.strip().lower().removesuffix(".")
    if raw in ("", OFF):
        return OFF
    raw = raw.removesuffix(".local")
    if not _LABEL.fullmatch(raw):
        raise ValueError("mDNS name must be 'off' or a plain host label (lowercase letters, digits, hyphens; no dots or spaces)")
    return raw


def candidate_names(primary: str) -> list[str]:
    """The labels to advertise: the configured name, plus ``onmysayso`` as a second name when mDNS is on."""
    norm = normalize_name(primary)
    if norm == OFF:
        return []
    return [norm] if norm == SECOND_NAME else [norm, SECOND_NAME]


def fqdn(label: str) -> str:
    return f"{label}.local"


def format_host_for_url(host: str) -> str:
    """Wrap bare IPv6 literals in brackets for URLs and HTTP Host headers."""
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return host
    return f"[{addr.compressed}]" if addr.version == 6 else addr.compressed


_VIRTUAL_IFACE_PREFIXES = ("docker", "br-", "veth", "virbr", "cni", "flannel", "kube", "tun", "tap")


def _is_virtual_iface(name: str) -> bool:
    low = name.lower()
    return any(low.startswith(p) for p in _VIRTUAL_IFACE_PREFIXES)


def local_addresses() -> list[str]:
    """Unicast IPv4 and global/ULA IPv6 addresses on this machine (no link-local or multicast), real interfaces before virtual bridges."""
    import ifaddr

    real: dict[str, None] = {}
    virt: dict[str, None] = {}
    try:
        adapters = ifaddr.get_adapters()
    except OSError as exc:
        log.warning("could not list network addresses: %s", type(exc).__name__)
        return ["127.0.0.1"]
    for adapter in adapters:
        target = virt if _is_virtual_iface(getattr(adapter, "name", "")) else real
        for info in adapter.ips:
            raw = info.ip[0] if isinstance(info.ip, tuple) else str(info.ip)
            raw = raw.partition("%")[0]
            try:
                addr = ipaddress.ip_address(raw)
            except ValueError:
                continue
            if addr.is_unspecified or addr.is_multicast or addr.is_link_local:
                continue
            target[addr.compressed] = None
    seen = {**real, **{k: None for k in virt if k not in real}}
    if "127.0.0.1" not in seen:
        seen = {"127.0.0.1": None, **seen}
    return list(seen)


def lan_addresses(addresses: Sequence[str]) -> list[str]:
    """Non-loopback addresses from ``addresses``."""
    out: list[str] = []
    for raw in addresses:
        try:
            addr = ipaddress.ip_address(raw)
        except ValueError:
            continue
        if not addr.is_loopback and not addr.is_unspecified and not addr.is_link_local and not addr.is_multicast:
            out.append(addr.compressed)
    return out


@dataclass(frozen=True)
class NameClaim:
    requested: str
    actual: str
    taken: bool
    ok: bool = True
    error: str = ""

    @property
    def host(self) -> str:
        return fqdn(self.actual)


@dataclass
class Advertisement:
    backend: str
    claims: list[NameClaim] = field(default_factory=list)
    error: str = ""
    _stop: Callable[[], None] = field(default=lambda: None, repr=False)

    @property
    def names(self) -> list[str]:
        return [c.host for c in self.claims if c.ok]

    def stop(self) -> None:
        try:
            self._stop()
        except Exception as exc:  # noqa: BLE001
            log.warning("stopping mDNS advertisement failed: %s", type(exc).__name__)


class NameProbe(Protocol):
    def is_taken(self, label: str) -> bool: ...


class Advertiser(Protocol):
    backend: str

    def advertise(self, claims: Sequence[NameClaim], *, port: int, tls: bool, addresses: Sequence[str]) -> Advertisement: ...


def choose_label(requested: str, is_taken: Callable[[str], bool], *, max_suffix: int = MAX_SUFFIX) -> NameClaim:
    """Pick ``requested``, or ``requested-2``, ``requested-3``, ... when the name is already taken on this network."""
    if not is_taken(requested):
        return NameClaim(requested=requested, actual=requested, taken=False)
    for n in range(2, max_suffix + 1):
        candidate = f"{requested}-{n}"
        if not is_taken(candidate):
            return NameClaim(requested=requested, actual=candidate, taken=True)
    return NameClaim(requested=requested, actual=requested, taken=True, ok=False, error=f"names {requested} through {requested}-{max_suffix} are all taken")


def avahi_available(
    *,
    platform: str = sys.platform,
    which: Callable[[str], str | None] = shutil.which,
    exists: Callable[[Path], bool] = lambda p: p.exists(),
) -> bool:
    if not platform.startswith("linux"):
        return False
    if not (which("avahi-publish-address") and which("avahi-publish-service")):
        return False
    return any(exists(p) for p in _AVAHI_SOCKETS)


def detect_backend(
    *,
    primary: str,
    platform: str = sys.platform,
    which: Callable[[str], str | None] = shutil.which,
    exists: Callable[[Path], bool] = lambda p: p.exists(),
    has_zeroconf: Callable[[], bool] | None = None,
) -> str:
    if normalize_name(primary) == OFF:
        return OFF
    if avahi_available(platform=platform, which=which, exists=exists):
        return "avahi"
    if has_zeroconf is None:
        has_zeroconf = _zeroconf_present
    return "zeroconf" if has_zeroconf() else "none"


def _zeroconf_present() -> bool:
    try:
        import zeroconf  # noqa: F401
    except ImportError:
        return False
    return True


def _avahi_is_taken(label: str, run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run) -> bool:
    if shutil.which("avahi-resolve") is None:
        return False
    try:
        done = run(["avahi-resolve", "-n", "-4", fqdn(label)], capture_output=True, text=True, timeout=2.5, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0 and fqdn(label) in (done.stdout or "").lower()


def _avahi_advertise(
    claims: Sequence[NameClaim],
    *,
    port: int,
    tls: bool,
    addresses: Sequence[str],
    popen: Callable[..., Any] = subprocess.Popen,
    check_delay: float | None = None,
) -> Advertisement:
    procs: list[Any] = []
    lan = lan_addresses(addresses)
    addr = lan[0] if lan else "127.0.0.1"
    service_type = "_https._tcp" if tls else "_http._tcp"
    delay = (0.1 if popen is subprocess.Popen else 0.0) if check_delay is None else check_delay
    final_claims: list[NameClaim] = []
    errors: list[str] = []
    try:
        for claim in claims:
            if not claim.ok:
                final_claims.append(claim)
                continue
            pair = [
                popen(["avahi-publish-address", "-R", claim.host, addr], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL),
                popen(["avahi-publish-service", "-H", claim.host, claim.actual, service_type, str(port), "path=/"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL),
            ]
            if delay > 0:
                time.sleep(delay)
            failed = next((rc for p in pair if (rc := p.poll()) is not None), None)
            if failed is not None:
                _terminate_procs(pair)
                msg = f"avahi-publish failed for {claim.host} (exit {failed})"
                errors.append(msg)
                final_claims.append(NameClaim(requested=claim.requested, actual=claim.actual, taken=claim.taken, ok=False, error=msg))
                continue
            procs.extend(pair)
            final_claims.append(claim)
    except OSError as exc:
        _terminate_procs(procs)
        return Advertisement("avahi", list(claims), error=f"avahi-publish failed ({type(exc).__name__})")
    return Advertisement("avahi", final_claims, error="; ".join(errors), _stop=lambda: _terminate_procs(procs))


def _terminate_procs(procs: Sequence[Any]) -> None:
    """Stop subprocesses we started by their own PID (never pkill/killall)."""
    for proc in procs:
        try:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=3)
        except Exception as exc:  # noqa: BLE001
            try:
                proc.kill()
            except Exception as kill_exc:  # noqa: BLE001
                log.debug("killing avahi helper failed: %s (%s)", type(exc).__name__, type(kill_exc).__name__)


class ZeroconfAdvertiser:
    backend = "zeroconf"

    def __init__(self, *, zc_factory: Callable[[], Any] | None = None, info_factory: Callable[..., Any] | None = None) -> None:
        self._zc_factory = zc_factory
        self._info_factory = info_factory

    def _factories(self) -> tuple[Callable[[], Any], Callable[..., Any]]:
        if self._zc_factory is not None and self._info_factory is not None:
            return self._zc_factory, self._info_factory
        from zeroconf import ServiceInfo, Zeroconf

        return self._zc_factory or Zeroconf, self._info_factory or ServiceInfo

    def probe_taken(self, zc: Any, label: str, service_type: str) -> bool:
        try:
            info = zc.get_service_info(service_type, f"{label}.{service_type}", timeout=600)
        except Exception:  # noqa: BLE001
            return False
        return info is not None

    def probe_address_taken(self, zc: Any, label: str, own_addresses: Sequence[str] = ()) -> bool:
        """Return True if another device holds an A or AAAA record for ``<label>.local.`` in zeroconf's cache."""
        cache = getattr(zc, "cache", None)
        if cache is None:
            return False
        own = set()
        for raw in own_addresses:
            try:
                own.add(ipaddress.ip_address(raw).compressed)
            except ValueError:
                continue
        host_fqdn = f"{label}.local."
        try:
            entries = cache.entries_with_name(host_fqdn)
        except Exception:  # noqa: BLE001
            return False
        for entry in entries:
            raw_addr = getattr(entry, "address", None)
            if not raw_addr:
                continue
            try:
                found = ipaddress.ip_address(raw_addr).compressed
            except ValueError:
                continue
            if found not in own:
                return True
        return False

    def advertise(
        self,
        claims: Sequence[NameClaim],
        *,
        port: int,
        tls: bool,
        addresses: Sequence[str],
    ) -> Advertisement:
        from zeroconf import NonUniqueNameException

        zc_factory, info_factory = self._factories()
        service_type = "_https._tcp.local." if tls else "_http._tcp.local."
        own_lan = lan_addresses(addresses) or ["127.0.0.1"]
        packed = [ipaddress.ip_address(a).packed for a in own_lan]
        try:
            zc = zc_factory()
        except OSError as exc:
            return Advertisement("zeroconf", list(claims), error=f"mDNS unavailable ({type(exc).__name__})")
        registered: list[Any] = []
        final_claims: list[NameClaim] = []
        for claim in claims:
            if not claim.ok:
                final_claims.append(claim)
                continue
            current = claim
            chosen: NameClaim | None = None
            for attempt in range(MAX_SUFFIX):
                candidate = current.actual if attempt == 0 else f"{claim.requested}-{attempt + 1}"
                taken = current.taken or attempt > 0
                if self.probe_address_taken(zc, candidate, own_addresses=addresses):
                    continue
                info = info_factory(
                    service_type,
                    f"{candidate}.{service_type}",
                    addresses=packed,
                    port=port,
                    properties={"path": "/", "name": candidate},
                    server=f"{candidate}.local.",
                )
                try:
                    zc.register_service(info, cooperating_responders=False)
                except NonUniqueNameException:
                    continue
                except OSError as exc:
                    _close_zeroconf(zc, registered)
                    return Advertisement("zeroconf", final_claims, error=f"mDNS register failed ({type(exc).__name__})")
                registered.append(info)
                chosen = NameClaim(requested=claim.requested, actual=candidate, taken=taken)
                break
            final_claims.append(chosen or NameClaim(requested=claim.requested, actual=claim.requested, taken=True, ok=False, error="all candidate names are taken"))
        return Advertisement("zeroconf", final_claims, _stop=lambda: _close_zeroconf(zc, registered))


def _close_zeroconf(zc: Any, infos: Sequence[Any]) -> None:
    for info in infos:
        try:
            zc.unregister_service(info)
        except Exception as exc:  # noqa: BLE001
            log.debug("unregistering mDNS service failed: %s", type(exc).__name__)
    try:
        zc.close()
    except Exception as exc:  # noqa: BLE001
        log.debug("closing zeroconf failed: %s", type(exc).__name__)


def resolve_claims(
    primary: str,
    *,
    is_taken: Callable[[str], bool],
) -> list[NameClaim]:
    return [choose_label(label, is_taken) for label in candidate_names(primary)]


def start_advertising(
    primary: str,
    *,
    port: int,
    tls: bool,
    addresses: Sequence[str],
    backend: str | None = None,
    is_taken: Callable[[str], bool] | None = None,
    advertiser: Advertiser | None = None,
) -> Advertisement:
    """Resolve conflicts and start advertising the host names and ``_http._tcp`` / ``_https._tcp`` service."""
    norm = normalize_name(primary)
    if norm == OFF:
        return Advertisement(OFF, [])
    chosen_backend = backend or detect_backend(primary=norm)
    if chosen_backend in (OFF, "none"):
        return Advertisement(chosen_backend, [NameClaim(requested=n, actual=n, taken=False, ok=False, error="no mDNS backend available") for n in candidate_names(norm)],
                             error="neither avahi nor zeroconf is available")
    if advertiser is not None:
        probe = is_taken or (lambda _label: False)
        return advertiser.advertise(resolve_claims(norm, is_taken=probe), port=port, tls=tls, addresses=addresses)
    if chosen_backend == "avahi":
        probe = is_taken or _avahi_is_taken
        claims = resolve_claims(norm, is_taken=probe)
        return _avahi_advertise(claims, port=port, tls=tls, addresses=addresses)
    zc_adv = ZeroconfAdvertiser()
    probe = is_taken or (lambda _label: False)
    claims = resolve_claims(norm, is_taken=probe)
    return zc_adv.advertise(claims, port=port, tls=tls, addresses=addresses)


def check_mdns_names(
    primary: str,
    *,
    backend: str | None = None,
    is_taken: Callable[[str], bool] | None = None,
) -> tuple[str, list[NameClaim]]:
    """Read-only probe used by ``household-admin check``."""
    norm = normalize_name(primary)
    if norm == OFF:
        return OFF, []
    chosen_backend = backend or detect_backend(primary=norm)
    if chosen_backend == "none":
        return chosen_backend, [NameClaim(requested=n, actual=n, taken=False, ok=False, error="no mDNS backend available") for n in candidate_names(norm)]
    if is_taken is not None:
        return chosen_backend, resolve_claims(norm, is_taken=is_taken)
    if chosen_backend == "avahi":
        return chosen_backend, resolve_claims(norm, is_taken=_avahi_is_taken)
    # Without modifying the network, probe via Zeroconf browse briefly.
    try:
        from zeroconf import Zeroconf
    except ImportError:
        return "none", [NameClaim(requested=n, actual=n, taken=False, ok=False, error="zeroconf not installed") for n in candidate_names(norm)]
    zc_adv = ZeroconfAdvertiser()
    try:
        zc = Zeroconf()
    except OSError:
        return chosen_backend, [NameClaim(requested=n, actual=n, taken=False, ok=True, error="could not probe mDNS") for n in candidate_names(norm)]
    try:
        def _probe(label: str) -> bool:
            return (
                zc_adv.probe_address_taken(zc, label, own_addresses=local_addresses())
                or zc_adv.probe_taken(zc, label, "_http._tcp.local.")
                or zc_adv.probe_taken(zc, label, "_https._tcp.local.")
            )

        return chosen_backend, resolve_claims(norm, is_taken=_probe)
    finally:
        zc.close()


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False
