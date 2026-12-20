"""Property tests for the audit URL policy (#145): ``check_audit_url``, ``parse_allowlist``, ``_ip_literal``,
``_embedded_v4`` and ``_address_is_link_local`` in ``app.repair.url_policy``.

The example tests pin the host spellings someone thought of; these generate the rest. Where the standard
library is a second implementation (``socket.inet_aton``, ``ipaddress``), the property is agreement with it.
Elsewhere it is what must hold for any input: a link-local host is refused whatever the allowlist and the
configured origins say, and no text makes a check raise.

No network: nothing here resolves a name.
"""

import ipaddress
import socket
import unittest

import conftest  # noqa: F401  hypothesis profiles (unittest does not load conftest.py itself)
from hypothesis import example, given
from hypothesis import strategies as st

from app.repair.url_policy import (
    _address_is_link_local,
    _embedded_v4,
    _ip_literal,
    check_audit_url,
    parse_allowlist,
)

v4_ints = st.integers(min_value=0, max_value=2**32 - 1)
# 169.254.0.0/16, with the two ends and the well-known metadata address always worth a try.
link_local_v4 = st.one_of(
    st.integers(min_value=0xA9FE0000, max_value=0xA9FEFFFF),
    st.sampled_from([0xA9FE0000, 0xA9FEFFFF, 0xA9FEA9FE]),
)
link_local_v6 = st.integers(min_value=0, max_value=2**118 - 1).map(lambda low: ipaddress.IPv6Address((0x3FA << 118) | low))
any_text = st.text(st.characters(exclude_categories=[]), max_size=120)  # lone surrogates too: JSON can carry them
ports = st.one_of(st.none(), st.integers(min_value=1, max_value=65535))


def _number(value: int, base: str) -> str:
    """One number of an ``inet_aton`` address: decimal, hex (either case of ``x``) or octal."""
    if base == "hex":
        return hex(value)
    if base == "HEX":
        return "0X" + format(value, "X")
    if base == "oct":
        return "0" + format(value, "o")
    return str(value)


@st.composite
def v4_spellings(draw, values=v4_ints) -> tuple[int, str]:
    """(address, a spelling ``inet_aton`` reads as it): 1 to 4 numbers, each in its own base, the last
    one filling the remaining bytes (``a.b.c.d``, ``a.b.cd``, ``a.bcd``, ``abcd``)."""
    value = draw(values)
    count = draw(st.integers(min_value=1, max_value=4))
    numbers = [(value >> (8 * (3 - i))) & 0xFF for i in range(count - 1)]
    numbers.append(value & (2 ** (8 * (5 - count)) - 1))
    bases = st.sampled_from(["dec", "hex", "HEX", "oct"])
    return value, ".".join(_number(n, draw(bases)) for n in numbers)


def _v6_carriers(value: int) -> list[ipaddress.IPv6Address]:
    """The IPv6 addresses that carry IPv4 ``value``: mapped, 6to4, NAT64 and IPv4-compatible."""
    carriers = [
        ipaddress.IPv6Address((0xFFFF << 32) | value),
        ipaddress.IPv6Address((0x2002 << 112) | (value << 80)),
        ipaddress.IPv6Address((0x64FF9B << 96) | value),
    ]
    if value > 0xFFFF:  # ::a.b.c.d; below that it is ::, ::1 and other plain IPv6
        carriers.append(ipaddress.IPv6Address(value))
    return carriers


@st.composite
def link_local_hosts(draw) -> str:
    """A link-local address as a URL host: any IPv4 spelling (maybe with a trailing dot), IPv4 carried
    in IPv6 (compressed, exploded or with a dotted tail), or fe80::/10 (maybe with a zone)."""
    kind = draw(st.sampled_from(["v4", "carried", "v6"]))
    if kind == "v4":
        _, host = draw(v4_spellings(link_local_v4))
        return host + draw(st.sampled_from(["", "."]))
    if kind == "carried":
        value = draw(link_local_v4)
        ip = draw(st.sampled_from(_v6_carriers(value)))
        dotted = ip.exploded.rsplit(":", 2)[0] + ":" + str(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
        text = draw(st.sampled_from([ip.compressed, ip.exploded, ip.exploded.upper(), dotted]))
        return f"[{text}]"
    ip = draw(link_local_v6)
    zone = draw(st.sampled_from(["", "%25eth0", "%eth0", "%251"]))
    return f"[{draw(st.sampled_from([ip.compressed, ip.exploded, ip.compressed.upper()]))}{zone}]"


def _inet_aton(host: str):
    """What the socket layer makes of ``host``, or None when it refuses it."""
    try:
        return ipaddress.IPv4Address(socket.inet_aton(host))
    except (OSError, ValueError):
        return None


class LinkLocalIsAlwaysRefused(unittest.TestCase):
    @given(host=link_local_hosts(), scheme=st.sampled_from(["http", "https", "HTTP"]), port=ports,
           path=st.sampled_from(["", "/", "/audit", "/audit?x=1#y"]),
           userinfo=st.sampled_from(["", "user@", "user:pw@"]))
    @example(host="2852039166", scheme="http", port=None, path="", userinfo="")
    @example(host="0xA9FEA9FE", scheme="http", port=None, path="", userinfo="")
    @example(host="169.254.43518", scheme="https", port=8765, path="/", userinfo="")
    @example(host="169.254.169.254.", scheme="http", port=None, path="", userinfo="")
    @example(host="[::ffff:169.254.169.254]", scheme="http", port=None, path="", userinfo="")
    @example(host="[2002:a9fe:a9fe::]", scheme="http", port=None, path="", userinfo="")
    @example(host="[64:ff9b::a9fe:a9fe]", scheme="http", port=None, path="", userinfo="")
    @example(host="[fe80::1%25eth0]", scheme="http", port=None, path="", userinfo="")
    def test_whatever_the_allowlist_and_the_configured_origins_say(self, host, scheme, port, path, userinfo) -> None:
        netloc = f"{userinfo}{host}" + ("" if port is None else f":{port}")
        url = f"{scheme}://{netloc}{path}"
        bare = host.lower()
        # The operator listed this very host, with and without the port, and configured this very URL.
        allowlist = ",".join([bare, bare.strip("[]"), netloc.lower(), f"{bare}:{port or 80}", f"{bare}:{port or 443}"])
        reason = check_audit_url(url, "audit_api_url", allowlist=allowlist, configured=[url, url.lower()])
        self.assertIsNotNone(reason, url)

    @given(spelling=v4_spellings(), port=ports)
    def test_another_spelling_of_an_address_is_refused_exactly_when_it_is_link_local(self, spelling, port) -> None:
        value, host = spelling
        url = f"http://{host}" + ("" if port is None else f":{port}")
        reason = check_audit_url(url, "f", allowlist=host.lower(), configured=[])
        if ipaddress.IPv4Address(value).is_link_local:
            self.assertIsNotNone(reason, url)
        else:
            self.assertIsNone(reason, url)  # listed as written, and not link-local: allowed


class IpLiteralAgreesWithTheSocketLayer(unittest.TestCase):
    @given(spelling=v4_spellings(), dot=st.sampled_from(["", "."]))
    def test_every_generated_spelling_reads_as_its_address(self, spelling, dot) -> None:
        value, host = spelling
        self.assertEqual(_inet_aton(host), ipaddress.IPv4Address(value), host)  # the generator is right
        self.assertEqual(_ip_literal(host + dot), ipaddress.IPv4Address(value), host + dot)

    @given(host=st.one_of(
        st.text(st.sampled_from("0123456789abcdefxX. []:\t"), max_size=24),
        st.lists(st.sampled_from(["0", "1", "07", "08", "0x", "0xff", "255", "256", "169", "254", "65535",
                                  "4294967295", "4294967296", "", " ", "a"]), max_size=5).map(".".join),
        any_text,
    ))
    @example(host="169.254.169.254 trailing words")  # inet_aton stops reading at whitespace
    @example(host="1 .]")
    @example(host="0x7f.1")
    @example(host="1.2.3.4\x00")
    def test_wherever_inet_aton_reads_an_address_ip_literal_reads_the_same(self, host) -> None:
        want = _inet_aton(host)
        got = _ip_literal(host)  # never raises
        if want is not None:
            self.assertEqual(got, want, repr(host))

    @given(value=v4_ints)
    def test_embedded_v4_finds_the_address_every_carrier_holds(self, value) -> None:
        inner = ipaddress.IPv4Address(value)
        self.assertIsNone(_embedded_v4(inner))
        self.assertEqual(_address_is_link_local(inner), inner.is_link_local)
        for carrier in _v6_carriers(value):
            self.assertEqual(_embedded_v4(carrier), inner, carrier)
            self.assertEqual(_address_is_link_local(carrier), inner.is_link_local, carrier)
            self.assertEqual(_ip_literal(f"[{carrier}]"), carrier)

    @given(value=st.integers(min_value=0, max_value=2**128 - 1))
    def test_an_ipv6_address_is_link_local_only_as_fe80_or_through_what_it_carries(self, value) -> None:
        ip = ipaddress.IPv6Address(value)
        inner = _embedded_v4(ip)
        self.assertEqual(_address_is_link_local(ip), ip.is_link_local or bool(inner and inner.is_link_local))
        if ip.is_link_local:
            self.assertTrue(_address_is_link_local(ip))


class NothingRaises(unittest.TestCase):
    @given(url=any_text, allowlist=any_text, configured=st.lists(any_text, max_size=3))
    @example(url="http://[169.254.1.1]/", allowlist="", configured=[])
    @example(url="http://host:99999/", allowlist="host:99999", configured=["http://host:99999/"])
    @example(url="http://[::1", allowlist="[::1", configured=["http://[::1"])
    @example(url="http://\ud800/", allowlist="\ud800", configured=[])
    def test_check_audit_url_answers_any_text(self, url, allowlist, configured) -> None:
        reason = check_audit_url(url, "audit_api_url", allowlist=allowlist, configured=configured)
        self.assertTrue(reason is None or isinstance(reason, str))

    @given(raw=st.one_of(any_text, st.lists(st.text(st.sampled_from("ab.:*[]@/ 019,"), max_size=12), max_size=5)
                         .map(",".join)))
    def test_parse_allowlist_answers_any_text_with_host_port_pairs(self, raw) -> None:
        for host, port in parse_allowlist(raw):
            self.assertTrue(host)
            self.assertNotIn("*", host)
            self.assertTrue(port is None or 0 <= port <= 65535)

    @given(url=any_text, allowlist=st.sampled_from(["", "*", "*,*:443", " , ", "*.internal"]),
           configured=st.sampled_from([[], [""], ["", "ftp://audit"], ["audit:8765"]]))
    def test_with_nothing_listed_or_configured_no_url_is_allowed(self, url, allowlist, configured) -> None:
        """A wildcard lists nothing, and a configured value that is not an http(s) origin matches nothing."""
        self.assertIsNotNone(check_audit_url(url, "f", allowlist=allowlist, configured=configured))


if __name__ == "__main__":
    unittest.main()
