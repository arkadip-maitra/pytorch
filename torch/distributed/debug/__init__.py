import ipaddress
import logging
import multiprocessing
import os
import re
import socket
from typing import Literal, TYPE_CHECKING

# import for registration side effect
import torch.distributed.debug._handlers
from torch._C._distributed_c10d import _WorkerServer
from torch.distributed.debug._store import get_rank, tcpstore_client


if TYPE_CHECKING:
    from torch.distributed.debug._frontend import DebugHandler


__all__ = [
    "start_debug_server",
    "stop_debug_server",
]

logger: logging.Logger = logging.getLogger(__name__)

_WORKER_SERVER: _WorkerServer | None = None
_DEBUG_SERVER_PROC: multiprocessing.Process | None = None


_VALID_HOSTNAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _format_host_for_url(host: str) -> str:
    host = host.strip()
    if not host:
        raise ValueError("Advertise host cannot be empty")
    bracketed = host.startswith("[") and host.endswith("]")
    inner = host[1:-1] if bracketed else host
    if "%" in inner:
        raise ValueError(f"IPv6 zone IDs are not supported in advertise host: {host!r}")
    try:
        addr = ipaddress.ip_address(inner)
    except ValueError:
        addr = None
    if isinstance(addr, ipaddress.IPv6Address):
        return f"[{addr}]"
    if bracketed or not _VALID_HOSTNAME_RE.match(host):
        raise ValueError(
            f"Advertise host must be a valid hostname or IP without a port: {host!r}"
        )
    return host


def _parse_ip(ip: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    if "%" in ip:
        return None
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return None
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    return addr


def _probe_master_route(master_addr: str) -> str | None:
    target = master_addr.strip()
    if target.startswith("[") and target.endswith("]"):
        target = target[1:-1]
    if not target:
        return None
    try:
        infos = socket.getaddrinfo(target, 1, type=socket.SOCK_DGRAM)
    except OSError:
        return None
    for family, socktype, proto, _, sockaddr in infos:
        peer_host = sockaddr[0]
        if not isinstance(peer_host, str):
            continue
        peer_addr = _parse_ip(peer_host)
        try:
            with socket.socket(family, socktype, proto) as sock:
                sock.connect(sockaddr)
                local_ip = sock.getsockname()[0]
        except OSError:
            continue
        if not isinstance(local_ip, str):
            continue
        local_addr = _parse_ip(local_ip)
        if local_addr is None or (
            local_addr.is_link_local
            or local_addr.is_unspecified
            or local_addr.is_multicast
        ):
            continue
        if not local_addr.is_loopback or (
            peer_addr is not None and peer_addr.is_loopback
        ):
            return local_ip
    return None


def _resolve_advertise_host() -> str:
    """Resolve a host/IP reachable by rank 0 in multi-node or Kubernetes pods."""
    override = os.environ.get("TORCH_DEBUG_SERVER_ADVERTISE_HOST", "").strip()
    if override:
        return override

    master_addr = os.environ.get("MASTER_ADDR", "").strip()
    if master_addr:
        routed_ip = _probe_master_route(master_addr)
        if routed_ip:
            return routed_ip

    return socket.gethostname()


def start_debug_server(
    port: int = 25999,
    worker_port: int = 0,
    start_method: Literal["fork", "spawn", "forkserver"] | None = None,
    dump_dir: str | None = None,
    dump_interval: float = 60.0,
    enabled_dumps: set[str] | None = None,
    handlers: list["DebugHandler"] | None = None,
    fetch_timeout: float = 60.0,
) -> None:
    """
    Start the debug server stack on all workers. The frontend debug server is
    only started on rank0 while the per rank worker servers are started on all
    ranks.

    This server provides an HTTP frontend that allows for debugging slow and
    deadlocked distributed jobs across all ranks simultaneously. This collects
    data such as stack traces, FlightRecorder events, and performance profiles.

    This depends on dependencies which are not installed by default.

    Dependencies:
    - Jinja2
    - aiohttp

    WARNING: This is intended to only be used in trusted network environments.
    The debug server is not designed to be secure and should not be exposed to
    the public internet. See SECURITY.md for more details.

    WARNING: This is an experimental feature and may change at any time.

    Args:
        port (int): The port to start the frontend debug server on.
        worker_port (int): The port to start the worker server on. Defaults to 0, which
            will cause the worker server to bind to an ephemeral port.
        start_method (str | None): The multiprocessing start method to use for the
            frontend server process. One of "fork", "spawn", or "forkserver".
            If None, uses the default start method. Using "spawn" is recommended
            when using CUDA or when fork safety is a concern.
        dump_dir (str | None): Directory to write periodic debug dumps to. If None,
            periodic dumping is disabled.
        dump_interval (float): Seconds between periodic dumps. Defaults to 60.
        enabled_dumps (set[str] | None): Set of handler dump filenames to enable
            (e.g. {"stacks", "fr_trace", "tcpstore"}). If None, all handlers that
            implement dump() are enabled.
        handlers (list[DebugHandler] | None): List of debug handlers to use. If None,
            uses the default handlers. See torch.distributed.debug._handlers for
            the default handlers.
        fetch_timeout (float): Timeout in seconds for fetching data from individual
            workers. Defaults to 60. Workers that don't respond within this time
            will be reported as unavailable.

    Environment variables:
        TORCH_DEBUG_SERVER_ADVERTISE_HOST: Optional hostname or IP address for
            each worker to advertise in TCPStore instead of probing the local
            interface toward ``MASTER_ADDR`` or falling back to
            ``socket.gethostname()``.
    """
    global _WORKER_SERVER, _DEBUG_SERVER_PROC

    if _WORKER_SERVER is not None:
        raise AssertionError("debug server already started")
    if _DEBUG_SERVER_PROC is not None:
        raise AssertionError("debug server already started")

    logger.info("Starting debug server on port %d", port)

    store = tcpstore_client()

    RANK = get_rank()
    advertise_host = _format_host_for_url(_resolve_advertise_host())
    _WORKER_SERVER = _WorkerServer("::", worker_port)
    store.set(f"rank{RANK}", f"http://{advertise_host}:{_WORKER_SERVER.port}")

    if RANK == 0:
        from torch.distributed.debug._debug_handlers import default_handlers
        from torch.distributed.debug._frontend import main

        if handlers is None:
            handlers = default_handlers()
        if enabled_dumps is None:
            enabled_dumps = {
                "stacks",
                "fr_trace",
                "torchcomms_health_check",
                "c10d_health_check",
            }

        main_kwargs = {
            "port": port,
            "dump_dir": dump_dir,
            "dump_interval": dump_interval,
            "enabled_dumps": enabled_dumps,
            "handlers": handlers,
            "fetch_timeout": fetch_timeout,
        }

        if start_method is not None:
            ctx = multiprocessing.get_context(start_method)
            # pyre-ignore[16]: BaseContext has Process attribute at runtime
            _DEBUG_SERVER_PROC = ctx.Process(
                target=main, kwargs=main_kwargs, daemon=True
            )
        else:
            _DEBUG_SERVER_PROC = multiprocessing.Process(
                target=main, kwargs=main_kwargs, daemon=True
            )
        _DEBUG_SERVER_PROC.start()


def stop_debug_server() -> None:
    """
    Shutdown the debug server and stop the frontend debug server process.
    """
    global _WORKER_SERVER, _DEBUG_SERVER_PROC

    if _DEBUG_SERVER_PROC is None:
        raise AssertionError
    if _WORKER_SERVER is None:
        raise AssertionError

    logger.info("Stopping debug server")

    _DEBUG_SERVER_PROC.terminate()
    _WORKER_SERVER.shutdown()
    _DEBUG_SERVER_PROC.join()

    _WORKER_SERVER = None
    _DEBUG_SERVER_PROC = None
