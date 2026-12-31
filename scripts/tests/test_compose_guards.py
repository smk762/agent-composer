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

REPO = Path(__file__).resolve().parents[2]
COMPOSE = (REPO / "docker-compose.yml").read_text(encoding="utf-8")
LAN_OVERRIDE = (REPO / "docker-compose.lan-ollama.yml").read_text(encoding="utf-8")


def _env_values(var: str) -> list[str]:
    """Every ``- VAR=<value>`` line's value in the compose file."""
    return re.findall(rf"^\s*-\s*{re.escape(var)}=(.*)$", COMPOSE, re.M)


def _code(compose: str) -> str:
    """The compose text without its comments: ``#`` at a line's start or after a space, outside a quoted scalar."""
    # A block scalar's "#" lines are content, which compose expands. None is used, so none is parsed here.
    if re.search(r"(?m)[:-]\s+[|>][-+0-9]*\s*(#.*)?$", compose):
        raise AssertionError("a block scalar (| or >) hides text from these guards: write a quoted string")
    lines = []
    quote = ""
    for line in compose.splitlines():
        i = 0
        while i < len(line):
            char = line[i]
            before = line[i - 1] if i else " "
            if quote == "'":
                if char == "'":
                    if i + 1 < len(line) and line[i + 1] == "'":
                        i += 2
                        continue
                    quote = ""
            elif quote == '"':
                if char == "\\":
                    i += 2
                    continue
                if char == '"':
                    quote = ""
            elif char in "\"'" and before in " \t[{,":  # elsewhere a quote is an ordinary character
                quote = char
            elif char == "#" and before in " \t":
                line = line[:i]
                break
            i += 1
        lines.append(line.rstrip())
    return "\n".join(lines) + "\n"


def _port_entries(compose: str) -> list[tuple[str, str]]:
    """(service, entry) for every published port.

    Only one spelling is read: ``    ports:`` followed by a block list of double-quoted strings. YAML has many others
    (flow lists, tags, anchors, the long form); any of them is an AssertionError, so none can hide a publish.
    """
    entries, service, in_ports = [], "", False
    for line in filter(None, _code(compose).splitlines()):
        if in_ports and (item := re.fullmatch(r' {6}- "([^"\\]+)"', line)):
            entries.append((service, item[1]))
            continue
        if in_ports and (line.startswith("     ") or line.lstrip().startswith("-") or not entries or entries[-1][0] != service):
            raise AssertionError(f'{service}: write each port as `      - "host:container"`, not {line!r}')
        in_ports = line == "    ports:"
        if not in_ports and re.search(r"""(?:^|[\s{,?])["']?ports["']?\s*(?::|$)""", line):
            raise AssertionError(f"{service}: write `    ports:` and a block list under it, not {line!r}")
        if name := re.fullmatch(r"  ([\w.-]+):", line):
            service = name[1]
    return entries


def _token_lines(compose: str) -> list[str]:
    """Every line that names the tunnel token outside a comment, expanded ($VAR, ${VAR…}) or passed through by name."""
    return [line.strip() for line in _code(compose).splitlines()
            if re.search(r"(?<![A-Za-z0-9_])CF_TUNNEL_TOKEN(?![A-Za-z0-9_])", line)]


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
        # A pass-through hands the host's value to the container by naming the token without expanding it, so any other
        # line that names it at all fails.
        self.assertEqual(_token_lines(COMPOSE), [
            "- RAG_CHAT_TUNNEL_CONFIGURED=${CF_TUNNEL_TOKEN:+1}",
            "- TUNNEL_TOKEN=${CF_TUNNEL_TOKEN}",  # cloudflared's own
        ])
        self.assertEqual(_token_lines(LAN_OVERRIDE), [])

    def test_no_service_takes_a_whole_env_file(self) -> None:
        # env_file hands a container every variable in the file, the tunnel token included, without naming one.
        for compose in (COMPOSE, LAN_OVERRIDE):
            self.assertNotIn("env_file", _code(compose))

    def test_env_example_configures_no_tunnel(self) -> None:
        # Any value counts as a tunnel, so a placeholder would stop a copied .env with DEV_AUTH_BYPASS=1.
        env = (Path(__file__).resolve().parents[2] / ".env.example").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"^CF_TUNNEL_TOKEN=(.*)$", env, re.M), [""])

    def test_ollama_port_ignores_bind_addr(self) -> None:
        # Every port the ollama service publishes, and any other entry naming 11434.
        for compose, expected in (
            (COMPOSE, "${OLLAMA_BIND_IP:-127.0.0.1}:${OLLAMA_PORT:-11434}:11434"),
            (LAN_OVERRIDE, "${OLLAMA_BIND_IP:?set OLLAMA_BIND_IP to the LAN IP Ollama should bind}:${OLLAMA_PORT:-11434}:11434"),
        ):
            ports = [entry for service, entry in _port_entries(compose) if service == "ollama" or "11434" in entry]
            self.assertEqual(ports, [expected])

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

    def _assert_caught(self, name: str, bad: str) -> None:
        with mock.patch(f"{__name__}.{name}", bad), self.assertRaises(AssertionError):
            ComposeGuardTests("test_ollama_port_ignores_bind_addr").test_ollama_port_ignores_bind_addr()

    def test_every_port_syntax_is_seen(self) -> None:
        good = '      - "${OLLAMA_BIND_IP:-127.0.0.1}:${OLLAMA_PORT:-11434}:11434"\n'
        self.assertIn(good, COMPOSE)
        for extra in (
            '      - "0.0.0.0:11434:11434"\n',
            "      - 0.0.0.0:11434:11434\n",
            "      - '0.0.0.0:11434:11434'\n",
            "      - 11434\n",
            '      - "11434:11434"  # debugging\n',
            "      - target: 11434\n        published: 11434\n",
            "      - {target: 11434, published: 11434}\n",
            "      -\n        11434\n",
        ):
            with self.subTest(extra=extra):
                self._assert_caught("COMPOSE", COMPOSE.replace(good, good + extra))

    def test_another_service_cannot_hide_a_publish(self) -> None:
        entry = '"0.0.0.0:11434:11434"'
        for name, compose in (("COMPOSE", COMPOSE), ("LAN_OVERRIDE", LAN_OVERRIDE)):
            service = "\n  ollama:\n"
            self.assertIn(service, compose)
            for head, ports in (
                ("", f"ports:\n      - {entry}"),
                ("", f"ports: [{entry}]"),
                ("", f"ports: [\n      {entry},\n    ]"),
                ("", f"ports:\n      [\n        {entry},\n      ]"),
                ("", f"ports:\n    - {entry}"),
                ("", f"ports:\n      -\n        {entry}"),
                ("", f"ports: !override\n      - {entry}"),
                ("", f"ports: !reset\n      - {entry}"),
                ("", f'"ports":\n      - {entry}'),
                ("", f"'ports':\n      - {entry}"),
                ("", f"ports :\n      - {entry}"),
                ("", f"? ports\n    : - {entry}"),
                (f"x-p: &p\n  - {entry}\n", "ports: *p"),
                (f"x-p: &p {entry}\n", "ports:\n      - *p"),
                (f"x-p: &p\n  ports: [{entry}]\n", "<<: *p"),
            ):
                with self.subTest(file=name, ports=ports):
                    self._assert_caught(name, head + compose.replace(service, f"\n  proxy:\n    {ports}{service}"))
            with self.subTest(file=name, ports="flow mapping"):
                self._assert_caught(name, compose.replace(service, f"\n  proxy: {{ports: [{entry}]}}{service}"))

    def test_a_comment_is_not_an_entry(self) -> None:
        noted = COMPOSE.replace("    ports:\n", "    ports:  # 11434 stays on loopback\n      # ports: [11434]\n\n")
        self.assertNotEqual(noted, COMPOSE)
        self.assertEqual(_port_entries(noted), _port_entries(COMPOSE))

    def test_multiline_quoted_string_keeps_hash_content(self) -> None:
        # pack-agent-composer-440b3a0374: quote state must persist across lines so continuation lines
        # inside a quoted scalar are not stripped as comments.
        for q in ('"', "'"):
            with self.subTest(quote=q):
                sample = f"    env:\n      - {q}X=first line\n      # ports: [11434]\n      still {q}  # real comment\n"
                out = _code(sample)
                self.assertIn("# ports: [11434]", out)
                self.assertNotIn("# real comment", out)

    def test_yaml_quote_escaping_for_doubled_single_and_escaped_backslash(self) -> None:
        # pack-agent-composer-fb6a5bd0d0: YAML single quotes escape '' (never \), and double quotes
        # escape pairs of backslashes so a trailing \\ closes the string.
        self.assertEqual(_code("      - 'it''s # value'  # comment\n"), "      - 'it''s # value'\n")
        self.assertEqual(_code("      - 'foo\\'  # comment\n"), "      - 'foo\\'\n")
        self.assertEqual(_code('      - "foo\\\\"  # comment\n'), '      - "foo\\\\"\n')
        self.assertEqual(_code('      - "foo\\" # inside"  # comment\n'), '      - "foo\\" # inside"\n')


class TunnelTokenGuardTests(unittest.TestCase):
    """The guard fails on a second way of handing the token to a container."""

    PROBE = "      - RAG_CHAT_TUNNEL_CONFIGURED=${CF_TUNNEL_TOKEN:+1}\n"

    def _run(self, extra: str, test: str = "test_rag_chat_knows_a_tunnel_is_configured_but_not_its_token") -> None:
        self.assertIn(self.PROBE, COMPOSE)
        with mock.patch(f"{__name__}.COMPOSE", COMPOSE.replace(self.PROBE, self.PROBE + extra)):
            getattr(ComposeGuardTests(test), test)()

    def test_every_form_is_caught(self) -> None:
        values = (
            "${CF_TUNNEL_TOKEN:-none}", "${CF_TUNNEL_TOKEN-none}", "${CF_TUNNEL_TOKEN:?required}",
            "${CF_TUNNEL_TOKEN?required}", "$CF_TUNNEL_TOKEN", "${OTHER:-${CF_TUNNEL_TOKEN}}",
        )
        pass_throughs = ("CF_TUNNEL_TOKEN", '"CF_TUNNEL_TOKEN"', "'CF_TUNNEL_TOKEN'", "CF_TUNNEL_TOKEN  # note")
        in_quotes = ('"LEAK=a #${CF_TUNNEL_TOKEN}"', '"LEAK=a # ${CF_TUNNEL_TOKEN}"', "|\n        # $CF_TUNNEL_TOKEN")
        for entry in (*(f"LEAK={value}" for value in values), *pass_throughs, *in_quotes):
            with self.subTest(entry=entry), self.assertRaises(AssertionError):
                self._run(f"      - {entry}\n")

    def test_a_comment_may_name_the_token(self) -> None:
        for comment in ("      # ${CF_TUNNEL_TOKEN} never goes here\n", "      - OTHER=1  # not $CF_TUNNEL_TOKEN\n"):
            with self.subTest(comment=comment):
                self._run(comment)

    def test_an_env_file_is_caught(self) -> None:
        for spelling in ("env_file: .env", "env_file:\n      - .env", '"env_file": [.env]'):
            with self.subTest(spelling=spelling), self.assertRaises(AssertionError):
                self._run(f"    {spelling}\n", "test_no_service_takes_a_whole_env_file")


if __name__ == "__main__":
    unittest.main()
