"""Delayed-Offer scheduler: bounded queue, fixed deadlines, zero-delay path.

These tests drive ``DhcpServer.handle_datagram`` directly with synthetic
Discovers (no relay needed) while capturing the Offers that would be sent
through a fake socket.  This keeps the timing behaviour deterministic and
avoids sleeping for seconds.
"""

from __future__ import annotations

import threading
import time
import unittest
from unittest import mock

from dhcpy import option82, packets
from dhcpy.config import Endpoint, ServerConfig, default_pools
from dhcpy.server import DhcpServer, DelayQueue, PendingOffer

MAC = "02:00:00:aa:bb:cc"
MAC_BYTES = packets.mac_to_bytes(MAC)


class FakeSocket:
    """Records every sendto and optionally holds the first send open."""

    def __init__(self):
        self.sent: list[tuple[bytes, tuple]] = []
        self.hold = threading.Event()
        self.hold.set()
        self.in_send = threading.Event()
        self.block_next = False

    def sendto(self, payload, addr):
        if self.block_next:
            self.block_next = False
            self.in_send.set()
            self.hold.wait()
            self.sent.append((payload, addr))
            return
        self.sent.append((payload, addr))


class DelayedOfferTests(unittest.TestCase):
    def make_server(self, queue_max: int = 2) -> DhcpServer:
        server = DhcpServer(
            ServerConfig(
                bind=Endpoint("127.0.1.2", 0),
                server_id="127.0.1.2",
                relay_port=67,
                pools=default_pools(),
                delay_queue_max=queue_max,
            )
        )
        server._sock = FakeSocket()
        server._running = True
        server.delay_queue.start()
        self.addCleanup(server.delay_queue.stop)
        return server

    def discover(
        self, server: DhcpServer, xid: int, vlan: int = 10, port: str = "A", mac: bytes = MAC_BYTES
    ) -> bytes:
        binding = f"{port}-000001"
        raw = packets.build_discover(
            xid, mac, "pxe-clone", relay_requested=True, giaddr="127.0.2.1"
        )
        parsed = packets.parse_bytes(raw)
        parsed.dhcp.options = [
            opt
            for opt in parsed.dhcp.options
            if opt != "end"
            and not (
                isinstance(opt, tuple)
                and (opt[0] == 82 or opt[0] == "relay_agent_information")
            )
        ] + [(82, option82.encode(port, vlan, binding)), "end"]
        return bytes(parsed.packet)

    def test_shared_single_scheduler_thread(self):
        server = self.make_server(queue_max=4)
        server.delay.arm(0.4, sticky=True)
        for index in range(3):
            server.handle_datagram(self.discover(server, 0x1000 + index), ("127.0.2.1", 67))
        names = [t.name for t in threading.enumerate()]
        self.assertEqual(names.count("dhcp-delay-scheduler"), 1)
        time.sleep(0.8)
        self.assertEqual(server.delay_queue.pending(), 0)
        self.assertEqual(len(server._sock.sent), 3)
        self.assertEqual(server.state()["stats"]["offered"], 3)

    def test_zero_delay_uses_udp_without_the_scheduler(self):
        server = self.make_server(queue_max=1)
        offer = server.handle_datagram(self.discover(server, 0x1001), ("127.0.2.1", 67))
        self.assertIsInstance(offer, bytes)
        self.assertEqual(server.delay_queue.pending(), 0)
        self.assertEqual(len(server._sock.sent), 1)

    def test_zero_delay_still_sends_when_queue_full(self):
        server = self.make_server(queue_max=1)
        server.delay.arm(3.0, sticky=True)
        server.handle_datagram(self.discover(server, 0x1002), ("127.0.2.1", 67))
        self.assertEqual(server.delay_queue.pending(), 1)
        # Queue is full, but zero-delay Offers must not be refused.
        server.delay.clear()
        sent_before = len(server._sock.sent)
        offer = server.handle_datagram(self.discover(server, 0x1003), ("127.0.2.1", 67))
        self.assertIsInstance(offer, bytes)
        self.assertEqual(len(server._sock.sent), sent_before + 1)
        self.assertEqual(server.delay_queue.pending(), 1)

    def test_queue_full_drops_discover_without_lease_or_consumed_delay(self):
        server = self.make_server(queue_max=1)
        server.delay.arm(2.0)  # one-shot
        server.handle_datagram(self.discover(server, 0x1004), ("127.0.2.1", 67))
        self.assertEqual(server.delay_queue.pending(), 1)
        self.assertEqual(server.delay.state()["one_shot"], None)  # consumed by #1
        server.delay.arm(2.0)  # arm a fresh one-shot for the next Discover
        leases_before = server.leases.snapshot()
        offers_before = len(server.state()["offers"])

        dropped = server.handle_datagram(self.discover(server, 0x1005), ("127.0.2.1", 67))

        self.assertIsNone(dropped)
        state = server.state()
        self.assertEqual(state["stats"]["delay_queue_full"], 1)
        self.assertEqual(len(state["offers"]), offers_before)
        self.assertEqual(server.leases.snapshot(), leases_before)
        # The one-shot delay was not consumed by the rejected Discover.
        self.assertEqual(server.delay.state()["one_shot"], 2.0)

    def test_queued_offer_keeps_its_original_deadline_when_delay_changes(self):
        server = self.make_server(queue_max=4)
        server.delay.arm(2.0, sticky=True)
        server.handle_datagram(self.discover(server, 0x1100), ("127.0.2.1", 67))
        original = server.state()["delay_queue"]["entries"][0]
        server.delay.arm(0.1, sticky=True)  # later Discovers are short, #1 stays 2s
        server.handle_datagram(self.discover(server, 0x1101), ("127.0.2.1", 67))
        entries = server.state()["delay_queue"]["entries"]
        self.assertEqual(entries[0]["xid"], "0x00001101")
        self.assertEqual(entries[1]["xid"], "0x00001100")
        self.assertAlmostEqual(entries[1]["delay"], 2.0)
        self.assertAlmostEqual(entries[1]["remaining"], original["remaining"], delta=0.2)
        time.sleep(0.25)
        # The short one has already been sent; the long one is still waiting.
        self.assertEqual(server.delay_queue.pending(), 1)
        self.assertEqual(len(server._sock.sent), 1)

    def test_queue_full_does_not_allocate_a_lease_per_dropped_mac(self):
        server = self.make_server(queue_max=2)
        server.delay.arm(2.0, sticky=True)
        # Three distinct clients on one port: the third must be refused and
        # must not hold an address (leases are keyed by VLAN+MAC).
        for index in range(3):
            mac = bytes.fromhex("020000aabb") + bytes([index + 1])
            result = server.handle_datagram(
                self.discover(server, 0x1300 + index, mac=mac), ("127.0.2.1", 67)
            )
            self.assertIsNone(result)
        state = server.state()
        macs = {lease["mac"] for lease in state["leases"][10]}
        self.assertEqual(len(macs), 2, "only the two queued Discovers hold leases")
        self.assertEqual(state["stats"]["delay_queue_full"], 1)
        self.assertEqual(server.delay_queue.pending(), 2)

    def test_scheduler_does_not_block_receive_loop_while_sending(self):
        server = self.make_server(queue_max=2)
        sock = server._sock
        sock.block_next = True
        sock.hold.clear()
        server.delay.arm(0.05, sticky=True)
        server.handle_datagram(self.discover(server, 0x1200), ("127.0.2.1", 67))
        self.assertTrue(sock.in_send.wait(1.0), "scheduler should be inside sendto")
        time.sleep(0.05)
        # While the scheduler thread is stuck in sendto, the receive thread
        # can still deliver a zero-delay Offer (no lock spans the send).
        server.delay.clear()
        offer = server.handle_datagram(self.discover(server, 0x1201), ("127.0.2.1", 67))
        self.assertIsInstance(offer, bytes)
        self.assertEqual(sock.sent[-1][0], offer)
        sock.hold.set()


class DelayQueueUnitTests(unittest.TestCase):
    def test_reserve_caps_pending_plus_reserved(self):
        queue = DelayQueue(maxsize=2)
        self.assertTrue(queue.reserve())
        self.assertTrue(queue.reserve())
        self.assertFalse(queue.reserve())
        queue.release_reserve()
        self.assertTrue(queue.reserve())
        queue.release_reserve()
        queue.release_reserve()
        self.assertEqual(queue.pending(), 0)

    def test_drain_empties_queue(self):
        queue = DelayQueue(maxsize=3)
        sent = []
        queue.bind(sent.append)
        queue.start()
        self.addCleanup(queue.stop)
        self.assertTrue(queue.try_enqueue(PendingOffer(1e9, mock.Mock(xid=1), "10.0.0.1", b"", 10, "vlan10", 5.0)))
        self.assertEqual(queue.pending(), 1)
        queue.drain()
        self.assertEqual(queue.pending(), 0)
        self.assertEqual(sent, [])


if __name__ == "__main__":
    unittest.main()
