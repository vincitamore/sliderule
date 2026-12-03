"""Generic public-repository hygiene, secret, IP-range, and CLI integrity audit."""

from __future__ import annotations

import importlib
import ipaddress
import json
from pathlib import Path
import re
import sys
import tomllib
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_SKIP_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", "build", "dist", ".eggs"})
_TEXT_EXTS = frozenset({".py", ".md", ".json", ".toml", ".txt", ".yml", ".yaml", ".sh", ".cfg", ".ini", ""})

# Allowed non-routable / documentation IPv4 networks (RFC 5737 TEST-NET-1/2/3, loopback, unspecified)
_ALLOWED_IPV4_NETS = (
    ipaddress.ip_network("192.0.2.0/24"),
    ipaddress.ip_network("198.51.100.0/24"),
    ipaddress.ip_network("203.0.113.0/24"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("0.0.0.0/32"),
)

_IPV4_RE = re.compile(r"(?<![0-9.])((?:\d{1,3}\.){3}\d{1,3})(?![0-9.])")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Strictly generic public-repo hygiene rules (no private terms or encoded blobs)
_HYGIENE_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("pem_private_key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("api_key_token", re.compile(r"\b(?:sk|xai)-[A-Za-z0-9_-]{20,}\b")),
    ("co_authored_trailer", re.compile(r"(?i)Co-Authored-By\s*:")),
    ("os_home_path", re.compile(r"(?i)(?:[A-Z]:\\Users\\[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/|\\My\s+Drive\\|/work/[A-Za-z0-9._-]+)")),
)


def _iter_repo_files() -> list[Path]:
    files: list[Path] = []
    for path in sorted(REPO_ROOT.rglob("*")):
        if any(part in _SKIP_DIRS for part in path.relative_to(REPO_ROOT).parts):
            continue
        if not path.is_file():
            continue
        if path.suffix.lower() in _TEXT_EXTS or path.name in ("LICENSE", "NOTICE", ".gitignore"):
            files.append(path)
    return files


def _is_allowed_ipv4(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return True  # Not a valid IPv4 address (e.g., version tuple)
    if addr.version != 4:
        return True
    return any(addr in net for net in _ALLOWED_IPV4_NETS)


class TestPublicFirewall(unittest.TestCase):
    def test_repo_hygiene_secrets_ips_paths_and_line_endings(self) -> None:
        violations: list[str] = []
        files = _iter_repo_files()
        self.assertGreater(len(files), 20)

        for fp in files:
            rel = fp.relative_to(REPO_ROOT).as_posix()
            raw_bytes = fp.read_bytes()
            if b"\r\n" in raw_bytes:
                violations.append(f"{rel}: CRLF line endings detected (expected pure LF)")
            text = raw_bytes.decode("utf-8")
            if "\u2014" in text:
                violations.append(f"{rel}: Unicode em dash detected")
            if "\u2013" in text:
                violations.append(f"{rel}: Unicode en dash detected")

            for lineno, line in enumerate(text.splitlines(), 1):
                for rule_name, pat in _HYGIENE_RULES:
                    if pat.search(line):
                        violations.append(f"{rel}:{lineno}: matched `{rule_name}`")
                if _EMAIL_RE.search(line):
                    violations.append(f"{rel}:{lineno}: email address detected")
                for m in _IPV4_RE.finditer(line):
                    ip_str = m.group(1)
                    if not _is_allowed_ipv4(ip_str):
                        violations.append(f"{rel}:{lineno}: disallowed non-RFC5737 IP `{ip_str}`")

        self.assertEqual(violations, [], "Public hygiene violations:\n" + "\n".join(violations))

    def test_legal_files_benchmarks_and_cli_entrypoints(self) -> None:
        lic = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("Apache License", lic)
        self.assertIn("Version 2.0", lic)

        notice = (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")
        self.assertIn("PocketRL", notice)
        self.assertIn("Apache License, Version 2.0", notice)
        self.assertIn("EpistemicEvolution", notice)
        self.assertIn("MIT", notice)

        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(
            "our companion gradient-free discrete sequence engine ([`abacus`](https://github.com/vincitamore/abacus))",
            readme,
        )

        # Every saved benchmark JSON must parse cleanly as a JSON object
        bench_dir = REPO_ROOT / "benchmarks" / "results"
        json_files = sorted(bench_dir.glob("*.json"))
        self.assertGreaterEqual(len(json_files), 5)
        for jf in json_files:
            obj = json.loads(jf.read_text(encoding="utf-8"))
            self.assertIsInstance(obj, dict, f"{jf.name} root must be a JSON object")

        # Every console script declared in pyproject.toml must resolve cleanly
        cfg = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        scripts = cfg.get("project", {}).get("scripts", {})
        self.assertGreaterEqual(len(scripts), 3)
        for script_name, target in scripts.items():
            mod_name, attr_name = target.split(":", 1)
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, attr_name, None)
            self.assertTrue(callable(fn), f"Console script {script_name} -> {target} is not callable")


if __name__ == "__main__":
    unittest.main()
