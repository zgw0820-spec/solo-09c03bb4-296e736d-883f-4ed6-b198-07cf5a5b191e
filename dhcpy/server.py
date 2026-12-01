"""DHCP server: allocate per-VLAN leases from the relay's Option 82.

The server is *relay-only*: it never learns the access VLAN from the UDP
source address, only from the Agent Circuit ID sub-option that the relay
inserted.  Offers echo that exact Option 82 back and carry the pool
selection in yiaddr / router / domain.

Leases are keyed by (VLAN, MAC) so that the same cloned MAC appearing on two
access VLANs at once can hold one lease in each pool independently.
"""

from __future__ import annotations

import heapq
import ipaddress
import socket
import threading
import time
from collections import deque
from dataclasses import dataclass

from . import option82, packets
from .config import LEASE_TIME, SHARED_BOOTFILE, SHARED_DNS, SHARED_TFTP, ServerConfig


@dataclass
class Lease:
    vlan: int
    ip: str
    mac: str
    xid: int
    binding: str | None
    pool: str
    granted_at: float


@dataclass
class ServerLogEntry:
    ts: float
    kind: str
    detail: str

    def as_dict(self) -> dict:
        return {"ts": self.ts, "kind": self.kind, "detail": self.detail}


@dataclass
class PendingOffer:
    """An Offer whose due time has been fixed; unbuilt until it is sent."""

    due: float
    """Absolute monotonic deadline captured when the Discover was queued."""
    parsed: object
    ip: str
    relay_info: bytes
    vlan: int
    pool_name: str
    delay: float


class LeaseManager:
    def __init__(self, pools):
        self._pools = pools
        self._leases: dict[int, dict[str, Lease]] = {vlan: {} for vlan in pools}
        self._by_client: dict[tuple[int, str], Lease] = {}
        self._lock = threading.Lock()

    def allocate(self, vlan: int, mac: str, xid: int, binding: str | None) -> tuple[str, str] | None:
        """Return (ip, pool_name) or None when the VLAN pool is exhausted/unknown."""
        with self._lock:
            pool = self._pools.get(vlan)
            if pool is None:
                return None
            key = (vlan, mac)
            existing = self._by_client.get(key)
            if existing is not None:
                # Same client, same VLAN: renew the same address (idempotent retransmit).
                existing.xid = xid
                existing.binding = binding
                return existing.ip, existing.pool
            used = set(self._leases[vlan].keys())
            for offset in range(pool.capacity):
                candidate = str(
                    ipaddress.ip_address(int(ipaddress.ip_address(pool.pool_start)) + offset)
                )
                if candidate in used:
                    continue
                lease = Lease(
                    vlan=vlan,
                    ip=candidate,
                    mac=mac,
                    xid=xid,
                    binding=binding,
                    pool=f"vlan{vlan}",
                    granted_at=time.time(),
                )
                self._leases[vlan][candidate] = lease
                self._by_client[key] = lease
                return candidate, lease.pool
            return None

    def release(self, vlan: int, mac: str) -> bool:
        with self._lock:
            key = (vlan, mac)
            lease = self._by_client.pop(key, None)
            if lease is None:
                return False
            if self._leases.get(lease.vlan, {}).get(lease.ip) is lease:
                del self._leases[lease.vlan][lease.ip]
            return True

    def reset(self) -> None:
        with self._lock:
            self._leases = {vlan: {} for vlan in self._pools}
            self._by_client.clear()

    def snapshot(self) -> dict:
        with self._lock:
            return {
                vlan: [
                    self._lease_dict(lease)
                    for lease in sorted(leases.values(), key=lambda x: ipaddress.ip_address(x.ip))
                ]
                for vlan, leases in self._leases.items()
            }

    @staticmethod
    def _lease_dict(lease: Lease) -> dict:
        return {
            "vlan": lease.vlan,
            "ip": lease.ip,
            "mac": lease.mac,
            "xid": f"0x{lease.xid:08x}",
            "binding": lease.binding,
            "pool": lease.pool,
            "granted_at": lease.granted_at,
        }


class DelayController:
    """Reply delay: either one-shot (next Offer) or sticky (every Offer)."""

    def __init__(self, default: float = 0.0):
        self._one_shot: float | None = None
        self._sticky: float = max(0.0, float(default))
        self._lock = threading.Lock()

    def arm(self, seconds: float, sticky: bool = False) -> None:
        value = max(0.0, min(float(seconds), 60.0))
        with self._lock:
            if sticky:
                self._sticky = value
            else:
                self._one_shot = value

    def clear(self) -> None:
        with self._lock:
            self._one_shot = None
            self._sticky = 0.0

    def consume(self) -> float:
        with self._lock:
            if self._one_shot is not None:
                value, self._one_shot = self._one_shot, None
                return value
            return self._sticky

    def peek(self) -> float:
        """Return the delay the next Offer would get, without consuming it."""
        with self._lock:
            if self._one_shot is not None:
                return self._one_shot
            return self._sticky

    def state(self) -> dict:
        with self._lock:
            return {"one_shot": self._one_shot, "sticky": self._sticky}


class DelayQueue:
    """Holds delayed Offers and sends them from one shared scheduler thread.

    Design notes
    -------------
    * At most ``maxsize`` Offers may be waiting; a Discover that would need a
      delay while the queue is full is refused *before* it is allocated a
      lease and *before* a delay is consumed (see ``DhcpServer.handle_datagram``).
    * Each entry's deadline is captured at enqueue time.  Changing the delay
      afterwards does not move already-queued Offers.
    * Entries are ordered by deadline (a heap), so a later short delay jumps
      ahead of an older, longer one.
    * One dedicated scheduler thread sends every due Offer; no thread is
      created per waiting packet.
    """

    def __init__(self, maxsize: int = 16):
        self._maxsize = max(1, int(maxsize))
        self._heap: list[tuple[float, int, PendingOffer]] = []
        self._seq = 0
        self._reserved = 0
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._send_fn = None

    # --- wiring ------------------------------------------------------------
    def bind(self, send) -> None:
        """``send(entry)`` is called from the scheduler when an Offer is due."""
        self._send_fn = send

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="dhcp-delay-scheduler", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        with self._lock:
            self._heap.clear()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._thread = None

    # --- queue -------------------------------------------------------------
    def reserve(self) -> bool:
        """Claim a slot atomically; ``enqueue``/``release_reserve`` finish it."""
        with self._lock:
            if len(self._heap) + self._reserved >= self._maxsize:
                return False
            self._reserved += 1
            return True

    def release_reserve(self) -> None:
        with self._lock:
            self._reserved = max(0, self._reserved - 1)

    def enqueue(self, entry: PendingOffer) -> None:
        """Enqueue a reserved entry and wake the scheduler."""
        with self._lock:
            self._seq += 1
            heapq.heappush(self._heap, (entry.due, self._seq, entry))
        self._wake.set()

    def try_enqueue(self, entry: PendingOffer) -> bool:
        """Reserve a slot and enqueue in one step, or return False when full."""
        if not self.reserve():
            return False
        self.enqueue(entry)
        self.release_reserve()
        return True

    def drain(self, entry: PendingOffer | None = None) -> None:
        """Remove a pending entry (or all of them, when ``entry`` is None)."""
        with self._lock:
            if entry is None:
                self._heap.clear()
            else:
                self._heap = [item for item in self._heap if item[2] is not entry]
                heapq.heapify(self._heap)

    def pending(self) -> int:
        with self._lock:
            return len(self._heap)

    def pending_entries(self) -> list[dict]:
        now = time.monotonic()
        with self._lock:
            entries = sorted((e[0], e[1], e[2]) for e in self._heap)
        return [
            {
                "xid": f"0x{entry.parsed.xid:08x}",
                "vlan": entry.vlan,
                "yiaddr": entry.ip,
                "delay": entry.delay,
                "remaining": round(max(0.0, due - now), 3),
            }
            for due, _seq, entry in entries
        ]

    def stats(self) -> dict:
        with self._lock:
            return {
                "pending": len(self._heap),
                "max": self._maxsize,
            }

    # --- scheduler ---------------------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                due = self._heap[0][0] if self._heap else None
            if due is None:
                self._wake.wait(0.25)
                self._wake.clear()
                continue
            now = time.monotonic()
            if due > now:
                self._wake.wait(min(due - now, 0.25))
                self._wake.clear()
                if self._stop.is_set():
                    break
                continue
            with self._lock:
                if not self._heap:
                    continue
                due, _seq, entry = self._heap[0]
                if due > time.monotonic():
                    continue
                heapq.heappop(self._heap)
            if self._send_fn is not None:
                try:
                    self._send_fn(entry)
                except Exception:
                    # A failure while sending one Offer must not kill the
                    # scheduler thread for every other waiting Offer.
                    pass


class DhcpServer:
    """Option-82-aware DHCP server with a bounded, shared delayed-reply queue.

    Bounded queue
    -------------
    At most ``delay_queue_max`` Offers may be waiting.  A Discover that would
    need a delay while the queue is full is dropped *before* a lease is
    allocated and *before* a delay is consumed, and counted in
    ``stats["delay_queue_full"]``.  A zero delay skips the queue entirely (it
    is sent straight from the receive loop over UDP), so it still works when
    the queue is full.

    Ordering
    --------
    Each Offer gets its absolute due time when it is enqueued.  The pending
    table is a min-heap ordered by that deadline, so a re-armed delay does not
    move an already queued Offer, and a newly queued short delay is sent before
    an older long one.  One ``dhcp-delay-scheduler`` thread sends every due
    Offer; no thread is created per waiting packet.
    """

    def __init__(self, config: ServerConfig):
        self.config = config
        self.leases = LeaseManager(config.pools)
        self.delay = DelayController(config.default_delay)
        self.log: deque[ServerLogEntry] = deque(maxlen=500)
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._running = False
        self._thread: threading.Thread | None = None
        self.delay_queue = DelayQueue(config.delay_queue_max)
        self.delay_queue.bind(self._send_queued_offer)
        self.stats = {
            "received": 0,
            "offered": 0,
            "no_option82": 0,
            "untrusted_option82": 0,
            "unknown_vlan": 0,
            "exhausted": 0,
            "bad_packet": 0,
            "delay_queue_full": 0,
        }
        self._offers: deque[dict] = deque(maxlen=200)

    # --- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.bind(self.config.bind.as_tuple())
        sock.settimeout(0.2)
        self._sock = sock
        self._running = True
        self.delay_queue.start()
        self._thread = threading.Thread(target=self._loop, name="dhcp-server", daemon=True)
        self._thread.start()
        self._record("start", f"listening on {self.config.bind}")

    def stop(self) -> None:
        self._running = False
        self.delay_queue.stop()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2)

    def _loop(self) -> None:
        while self._running:
            try:
                data, addr = self._sock.recvfrom(4096)  # type: ignore[union-attr]
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                self.handle_datagram(data, addr)
            except Exception as exc:  # pragma: no cover - defensive
                self._record("error", f"handler crashed: {exc}")

    # --- packet handling ---------------------------------------------------
    def handle_datagram(self, data: bytes, addr) -> dict | None:
        """Synchronous handler; returns the Offer bytes when sent immediately."""
        with self._lock:
            self.stats["received"] += 1
        parsed = packets.parse_bytes(data)
        if parsed is None or parsed.message_type != 1:  # DISCOVER
            with self._lock:
                self.stats["bad_packet"] += 1
            self._record("drop", f"non-Discover or unparsable datagram from {addr[0]}:{addr[1]}")
            return None

        relay_info = parsed.relay_info
        if packets.is_option82_empty(relay_info):
            with self._lock:
                self.stats["no_option82"] += 1
            self._record(
                "drop",
                f"xid=0x{parsed.xid:08x} giaddr={parsed.giaddr}: no Option 82 "
                "(direct client or non-aware relay) - ignored",
            )
            return None

        if not self.config.accepts_relay(parsed.giaddr):
            # RFC 3046: Option 82 is relay-supplied. A client that injects one
            # directly (giaddr = 0) must not be able to pick its own VLAN pool.
            with self._lock:
                self.stats["untrusted_option82"] += 1
            self._record(
                "drop",
                f"xid=0x{parsed.xid:08x} giaddr={parsed.giaddr}: Option 82 not from a "
                "trusted relay - ignored",
            )
            return None

        try:
            info = option82.decode(relay_info)
        except option82.Option82Error as exc:
            with self._lock:
                self.stats["no_option82"] += 1
            self._record("drop", f"xid=0x{parsed.xid:08x}: malformed Option 82 ({exc})")
            return None

        vlan = info["vlan"]
        if vlan not in self.config.pools:
            with self._lock:
                self.stats["unknown_vlan"] += 1
            self._record("drop", f"xid=0x{parsed.xid:08x}: no pool for VLAN {vlan!r}")
            return None

        delay = self.delay.peek()
        if delay <= 0:
            # Zero delay always goes out immediately over UDP, even when the
            # delay queue is full.
            return self._deliver_now(parsed, vlan, info, relay_info)

        due = time.monotonic() + delay
        if not self.delay_queue.reserve():
            # Queue full: refuse before allocating a lease or consuming the
            # delay, so the one-shot stays armed for the next Discover.
            self._drop_queue_full(parsed, vlan, info, delay)
            return None

        allocated = self.leases.allocate(vlan, parsed.client_mac, parsed.xid, info["binding"])
        if allocated is None:
            self.delay_queue.release_reserve()
            with self._lock:
                self.stats["exhausted"] += 1
            self._record("drop", f"xid=0x{parsed.xid:08x}: VLAN {vlan} pool exhausted")
            return None
        ip, pool_name = allocated
        self.delay.consume()

        self._record(
            "discover",
            f"xid=0x{parsed.xid:08x} mac={parsed.client_mac} giaddr={parsed.giaddr} "
            f"port={info['port']} vlan={vlan} binding={info['binding']} -> pool {pool_name}, "
            f"yiaddr={ip}, reply delayed {delay:.2f}s",
        )
        self.delay_queue.enqueue(
            PendingOffer(
                due=due,
                parsed=parsed,
                ip=ip,
                relay_info=relay_info,
                vlan=vlan,
                pool_name=pool_name,
                delay=delay,
            )
        )
        self.delay_queue.release_reserve()
        return None

    def _deliver_now(self, parsed, vlan: int, info: dict, relay_info: bytes) -> bytes | None:
        allocated = self.leases.allocate(vlan, parsed.client_mac, parsed.xid, info["binding"])
        if allocated is None:
            with self._lock:
                self.stats["exhausted"] += 1
            self._record("drop", f"xid=0x{parsed.xid:08x}: VLAN {vlan} pool exhausted")
            return None
        ip, pool_name = allocated
        self._record(
            "discover",
            f"xid=0x{parsed.xid:08x} mac={parsed.client_mac} giaddr={parsed.giaddr} "
            f"port={info['port']} vlan={vlan} binding={info['binding']} -> pool {pool_name}, "
            f"yiaddr={ip}",
        )
        return self._send_offer(parsed, ip, relay_info, vlan, pool_name, 0.0)

    def _drop_queue_full(self, parsed, vlan: int, info: dict, delay: float) -> None:
        with self._lock:
            self.stats["delay_queue_full"] += 1
        self._record(
            "drop",
            f"xid=0x{parsed.xid:08x} mac={parsed.client_mac} vlan={vlan} "
            f"binding={info['binding']}: delay queue full ({self.delay_queue.pending()} pending) "
            f"- Discover dropped, no address allocated, {delay:.2f}s delay not consumed",
        )

    def _send_queued_offer(self, entry: PendingOffer) -> None:
        try:
            self._send_offer(
                entry.parsed, entry.ip, entry.relay_info, entry.vlan, entry.pool_name, entry.delay
            )
        except Exception as exc:  # pragma: no cover - scheduler must not die
            self._record("error", f"delayed Offer send failed: {exc}")

    def _send_offer(self, parsed, ip: str, relay_info: bytes, vlan: int, pool_name: str, delay: float) -> bytes | None:
        pool = self.config.pools[vlan]
        offer = packets.build_offer(
            parsed, server_ip=self.config.server_id, yiaddr=ip, pool=pool, relay_info=relay_info
        )
        dest = (
            (parsed.giaddr, self.config.relay_port)
            if parsed.giaddr != "0.0.0.0"
            else ("255.255.255.255", 68)
        )
        if self._sock is not None and self._running:
            try:
                self._sock.sendto(offer, dest)
            except OSError as exc:
                self._record("error", f"send to relay {dest[0]}:{dest[1]} failed: {exc}")
                return None
        with self._lock:
            self.stats["offered"] += 1
            self._offers.append(
                {
                    "ts": time.time(),
                    "xid": f"0x{parsed.xid:08x}",
                    "mac": parsed.client_mac,
                    "vlan": vlan,
                    "binding": option82.decode(relay_info)["binding"],
                    "yiaddr": ip,
                    "relay": f"{dest[0]}:{dest[1]}",
                    "delay": delay,
                }
            )
        self._record(
            "offer",
            f"xid=0x{parsed.xid:08x} mac={parsed.client_mac} vlan={vlan} pool={pool_name} "
            f"yiaddr={ip} -> relay {dest[0]}:{dest[1]} "
            f"(Option 82 echoed unchanged, delay={delay:.2f}s)",
        )
        return offer

    # --- introspection -----------------------------------------------------
    def _record(self, kind: str, detail: str) -> None:
        with self._lock:
            self.log.append(ServerLogEntry(ts=time.time(), kind=kind, detail=detail))

    def state(self) -> dict:
        with self._lock:
            log = [e.as_dict() for e in self.log]
            stats = dict(self.stats)
            offers = [dict(o) for o in reversed(self._offers)]
        queue_state = self.delay_queue.stats()
        queue_state["entries"] = self.delay_queue.pending_entries()
        queue_state["dropped_full"] = stats["delay_queue_full"]
        return {
            "role": "server",
            "server_id": self.config.server_id,
            "bind": str(self.config.bind),
            "pools": [
                {
                    "vlan": p.vlan,
                    "cidr": p.cidr,
                    "range": f"{p.pool_start}-{p.pool_end}",
                    "router": p.router,
                    "domain": p.domain,
                    "dns": SHARED_DNS,
                    "tftp": SHARED_TFTP,
                    "bootfile": SHARED_BOOTFILE,
                    "lease_time": LEASE_TIME,
                }
                for p in self.config.pools.values()
            ],
            "delay": self.delay.state(),
            "delay_queue": queue_state,
            "leases": self.leases.snapshot(),
            "offers": offers,
            "stats": stats,
            "log": list(reversed(log)),
        }
