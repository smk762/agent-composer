"""docker-compose.yml fails closed on secrets and keeps Ollama on loopback. Stdlib only:

    python3 -m unittest discover -s scripts/tests

A missing secret must stop ``docker compose up`` (``${VAR:?…}``), never fall back to an
empty or well-known value, and the unauthenticated Ollama API must not follow BIND_ADDR
onto the LAN.
"""

import re
import unittest
from unittest import mock
from pathlib import Path

COMPOSE = (Path(__file__).resolve().parents[2] / "docker-compose.yml").read_text()


def _env_values(var: str) -> list[str]:
    """Every ``- VAR=<value>`` line's value in the compose file."""
    return re.findall(rf"^\s*-\s*{re.escape(var)}=(.*)$", COMPOSE, re.M)


def _port_entries(compose: str) -> list[tuple[str, str]]:
    """(service, entry) for every ``ports:`` entry, quoted or bare, short, long or flow form. A long-form entry is
    its keys joined."""
    entries: list[list[str]] = []
    service, ports_indent = "", None
    for line in compose.splitlines():
        text = re.sub(r"(^|\s)#.*$", "", line).rstrip()
        body = text.lstrip()
        if not body:
            continue
        indent = len(text) - len(body)
        if indent == 2 and body.endswith(":"):
            service = body[:-1]
        if ports_indent is not None:
            if body.startswith("- ") and indent >= ports_indent:
                entries.append([service, body[2:]])
                continue
            if indent > ports_indent and entries:
                entries[-1][1] += ", " + body
                continue
            ports_indent = None
        key = re.match(r"ports:\s*(.*)$", body)
        if key and key[1]:
            entries += [[service, entry] for entry in key[1].strip("[]").split(",")]
        elif key:
            ports_indent = indent
    return [(name, entry.strip().strip("\"'")) for name, entry in entries]


class ComposeGuardTests(unittest.TestCase):
    def _assert_required(self, var: str) -> None:
        values = _env_values(var)
        self.assertTrue(values, f"{var} is not set anywhere in docker-compose.yml")
        for value in values:
            with self.subTest(var=var, value=value):
                self.assertRegex(value.strip(), rf"^\$\{{{var}:\?[^}}]+\}}$")

    def test_ingest_secret_is_required(self) -> None:
        self._assert_required("INGEST_SHARED_SECRET")

    def test_s3_credentials_are_required(self) -> None:
        self._assert_required("S3_ACCESS_KEY_ID")
        self._assert_required("S3_SECRET_ACCESS_KEY")
        self.assertNotIn("minioadmin", COMPOSE)

    def test_rag_chat_trusts_forwarded_headers_only_from_cloudflared(self) -> None:
        # pack-agent-composer-985cf8e351 / 6ea036235d: rag-chat must trust only loopback and
        # cloudflared's pinned static IP on rag-internal, never the whole /24 subnet shared with
        # unauthenticated sidecars.
        import ipaddress

        subnets = re.findall(r"^\s*- subnet: (\S+)$", COMPOSE, re.M)
        self.assertEqual(len(subnets), 1, subnets)
        m_sub = re.fullmatch(r"\$\{RAG_INTERNAL_SUBNET:-([0-9.]+/\d+)\}", subnets[0])
        self.assertIsNotNone(m_sub, subnets[0])
        net = ipaddress.ip_network(m_sub.group(1), strict=True)

        cf_block = re.search(r"^  cloudflared:\n((?:    .*\n|\s*\n)+)", COMPOSE, re.M)
        self.assertIsNotNone(cf_block, "no cloudflared service in docker-compose.yml")
        cf_ips = re.findall(r"^\s*ipv4_address:\s*(\S+)$", cf_block.group(1), re.M)
        self.assertEqual(len(cf_ips), 1, cf_ips)
        m_ip = re.fullmatch(r"\$\{CLOUDFLARED_INTERNAL_IP:-([0-9.]+)\}", cf_ips[0])
        self.assertIsNotNone(m_ip, cf_ips[0])
        cf_addr = ipaddress.ip_address(m_ip.group(1))
        self.assertIn(cf_addr, net)
        self.assertNotEqual(cf_addr, net.network_address)
        self.assertNotEqual(cf_addr, net.broadcast_address)

        self.assertEqual(
            _env_values("FORWARDED_ALLOW_IPS"),
            [f"${{RAG_CHAT_FORWARDED_ALLOW_IPS:-127.0.0.1,{cf_ips[0]}}}"],
        )

    def test_log_level_defaults_to_info(self) -> None:
        # DEBUG can log prompts and upstream payloads: an explicit opt-in, never the default.
        values = _env_values("LOG_LEVEL")
        self.assertTrue(values, "LOG_LEVEL is not set anywhere in docker-compose.yml")
        for value in values:
            with self.subTest(value=value):
                self.assertEqual(value.strip(), "${LOG_LEVEL:-INFO}")

    def test_reload_is_off_by_default(self) -> None:
        # pack-agent-composer-6921d1f4d9: --reload is a development feature, never the default.
        values = _env_values("APP_RELOAD")
        self.assertEqual(len(values), 2, values)
        for value in values:
            self.assertEqual(value.strip(), "${APP_RELOAD:-0}")
        repo = Path(__file__).resolve().parents[2]
        for init in ("rag-chat/init.sh", "rag-ingest/init.sh"):
            self.assertIn('"${APP_RELOAD:-0}" = "1"', (repo / init).read_text(encoding="utf-8"), init)

    def test_minio_setup_makes_the_media_bucket_rag_chat_uses(self) -> None:
        # pack-agent-composer-07547f6a2a: minio-setup defaulted to "uploads", rag-chat to "".
        made = _env_values("MEDIA_BUCKET")
        used = _env_values("MEDIA_S3_BUCKET")
        self.assertEqual(made, ["${MEDIA_S3_BUCKET:-uploads}"])
        self.assertEqual(used, made)

    def test_env_example_has_no_inline_comments_on_values(self) -> None:
        # pack-agent-composer-17cdf0a5ad: "CF_ACCESS_AUD=   # e.g. ..." reads as a non-empty value to
        # dotenv parsers that keep inline comments, defeating "leave empty to refuse Access identity".
        env = (Path(__file__).resolve().parents[2] / ".env.example").read_text(encoding="utf-8")
        inline = [line for line in env.splitlines() if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=[^\n]*\s#", line)]
        self.assertEqual(inline, [])

    def test_plain_http_audit_host_is_listed_for_the_token(self) -> None:
        # pack-agent-composer-328f04ad4f: the default audit URL is plain HTTP, so the
        # compose default must list that host before the token may be sent.
        self.assertIn("AUDIT_API_URL=${AUDIT_API_URL:-http://host.docker.internal:8765}", COMPOSE)
        self.assertIn(
            "ARGUS_PLAIN_HTTP_KEY_HOSTS=${ARGUS_PLAIN_HTTP_KEY_HOSTS:-host.docker.internal}",
            COMPOSE,
        )


    def test_rag_chat_sees_its_published_bind(self) -> None:
        # pack-agent-composer-7cc2b4a4ac: the container must know the host bind so it can
        # refuse DEV_AUTH_BYPASS when that bind is not loopback.
        self.assertIn("RAG_CHAT_BIND_IP=${RAG_CHAT_BIND_IP:-${BIND_ADDR:-127.0.0.1}}", COMPOSE)

    def test_rag_chat_knows_a_tunnel_is_configured_but_not_its_token(self) -> None:
        # pack-agent-composer-d2777a2cd1: cloudflared reaches rag-chat past the published bind.
        self.assertEqual(_env_values("RAG_CHAT_TUNNEL_CONFIGURED"), ["${CF_TUNNEL_TOKEN:+1}"])
        # Every spelling that expands to the token ($VAR, ${VAR}, :-, -, :?, ?) counts; only the :+ / + probes don't.
        expanding = re.findall(r"(?<!\$)\$\{?CF_TUNNEL_TOKEN(?![A-Za-z0-9_])(?!:?\+)", COMPOSE)
        self.assertEqual(len(expanding), 1)
        self.assertEqual(_env_values("TUNNEL_TOKEN"), ["${CF_TUNNEL_TOKEN}"])  # cloudflared's own
        # A pass-through names the token without expanding it (bare, quoted, flow or null form) and hands the host's
        # value to the container, so the name may appear only in the probe and in cloudflared's line.
        code = re.sub(r"(?m)^\s*#.*$", "", COMPOSE)
        self.assertEqual(len(re.findall(r"(?<![A-Za-z0-9_])CF_TUNNEL_TOKEN(?![A-Za-z0-9_])", code)), 2)

    def test_env_example_configures_no_tunnel(self) -> None:
        # Any value counts as a tunnel, so a placeholder would stop a copied .env with DEV_AUTH_BYPASS=1.
        env = (Path(__file__).resolve().parents[2] / ".env.example").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"^CF_TUNNEL_TOKEN=(.*)$", env, re.M), [""])

    def test_ollama_port_ignores_bind_addr(self) -> None:
        # Every port the ollama service publishes, and any other entry naming 11434, in any YAML spelling.
        ports = [
            entry
            for service, entry in _port_entries(COMPOSE)
            if service == "ollama" or "11434" in entry or entry.startswith(("*", "&"))
        ]
        self.assertEqual(ports, ["${OLLAMA_BIND_IP:-127.0.0.1}:${OLLAMA_PORT:-11434}:11434"])
        # The parser can't follow an anchor, an alias or a flow list left open on its line, so none may follow ports:.
        self.assertNotRegex(COMPOSE, r"(?m)^\s*ports:\s*(?!\[[^\[\]*&\n]*\][ \t]*(?:#.*)?$)[\[*&]")

    def test_ollama_healthcheck_uses_the_images_own_client(self) -> None:
        # ollama/ollama ships neither wget nor curl: a probe through them always fails,
        # so the container reads unhealthy while it serves and service_healthy never holds.
        block = re.search(r"^  ollama:\n((?:    .*\n|\s*\n)+)", COMPOSE, re.M)
        self.assertIsNotNone(block, "no ollama service in docker-compose.yml")
        tests = re.findall(r"^\s*test:\s*(\[.*\])\s*$", block.group(1), re.M)
        self.assertEqual(len(tests), 1, "ollama needs exactly one healthcheck test")
        argv = re.findall(r'"([^"]*)"', tests[0])
        self.assertEqual(argv[:2], ["CMD", "ollama"])
        for tool in ("wget", "curl"):
            self.assertNotIn(tool, " ".join(argv))


class OllamaPortGuardTests(unittest.TestCase):
    """The guard fails on a second publish of Ollama however it is written."""

    def test_every_port_syntax_is_seen(self) -> None:
        good = '      - "${OLLAMA_BIND_IP:-127.0.0.1}:${OLLAMA_PORT:-11434}:11434"\n'
        self.assertIn(good, COMPOSE)
        for extra in (
            "      - 0.0.0.0:11434:11434\n",
            "      - '0.0.0.0:11434:11434'\n",
            "      - 11434\n",
            '      - "11434:11434"  # debugging\n',
            "      - target: 11434\n        published: 11434\n",
            "      - {target: 11434, published: 11434}\n",
        ):
            bad = COMPOSE.replace(good, good + extra)
            with self.subTest(extra=extra), mock.patch(f"{__name__}.COMPOSE", bad), self.assertRaises(AssertionError):
                ComposeGuardTests("test_ollama_port_ignores_bind_addr").test_ollama_port_ignores_bind_addr()

    def test_another_service_cannot_hide_a_publish(self) -> None:
        service = "\n  ollama:\n"
        self.assertIn(service, COMPOSE)
        entry = '"0.0.0.0:11434:11434"'
        for head, ports in (
            ("", f"ports: [\n      {entry},\n    ]"),
            ("", f"ports:\n      [\n        {entry},\n      ]"),
            (f"x-p: &p\n  - {entry}\n", "ports: *p"),
            (f"x-p: &p {entry}\n", "ports:\n      - *p"),
        ):
            bad = head + COMPOSE.replace(service, f"\n  proxy:\n    {ports}{service}")
            with self.subTest(ports=ports), mock.patch(f"{__name__}.COMPOSE", bad), self.assertRaises(AssertionError):
                ComposeGuardTests("test_ollama_port_ignores_bind_addr").test_ollama_port_ignores_bind_addr()

class TunnelTokenGuardTests(unittest.TestCase):
    """The guard fails on a second way of handing the token to a container."""

    def test_every_expanding_form_is_counted(self) -> None:
        probe = "      - RAG_CHAT_TUNNEL_CONFIGURED=${CF_TUNNEL_TOKEN:+1}\n"
        self.assertIn(probe, COMPOSE)
        values = (
            "${CF_TUNNEL_TOKEN:-none}", "${CF_TUNNEL_TOKEN-none}", "${CF_TUNNEL_TOKEN:?required}",
            "${CF_TUNNEL_TOKEN?required}", "$CF_TUNNEL_TOKEN", "${OTHER:-${CF_TUNNEL_TOKEN}}",
        )
        pass_throughs = ("CF_TUNNEL_TOKEN", '"CF_TUNNEL_TOKEN"', "'CF_TUNNEL_TOKEN'", "CF_TUNNEL_TOKEN  # note")
        for entry in (*(f"LEAK={value}" for value in values), *pass_throughs):
            extra = f"      - {entry}\n"
            bad = COMPOSE.replace(probe, probe + extra)
            with self.subTest(extra=extra), mock.patch(f"{__name__}.COMPOSE", bad), self.assertRaises(AssertionError):
                ComposeGuardTests(
                    "test_rag_chat_knows_a_tunnel_is_configured_but_not_its_token"
                ).test_rag_chat_knows_a_tunnel_is_configured_but_not_its_token()

if __name__ == "__main__":
    unittest.main()
