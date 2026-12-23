import base64
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from github import BadCredentialsException

from app.core.github_client import (
    _is_valid_file_path,
    fetch_repository_files,
    parse_github_url,
)
from app.core.prioritizer import score_filepath


class TestGitHubClient(unittest.TestCase):
    def test_parse_github_url(self):
        owner, repo = parse_github_url("https://github.com/facebook/react")
        self.assertEqual(owner, "facebook")
        self.assertEqual(repo, "react")

        owner, repo = parse_github_url("https://github.com/facebook/react.git")
        self.assertEqual(owner, "facebook")
        self.assertEqual(repo, "react")

    def test_score_filepath(self):
        self.assertEqual(score_filepath("README.md"), 0)
        self.assertEqual(score_filepath("package.json"), 0)
        self.assertEqual(score_filepath("src/components/Button.tsx"), 1)
        self.assertEqual(score_filepath("src/main.ts"), 1)
        self.assertEqual(score_filepath("tsconfig.json"), 3)

    def test_sensitive_files_excluded_and_templates_allowed(self):
        blocked = [
            ".env",
            "backend/.env",
            ".env.local",
            ".env.production",
            "certs/server.pem",
            "certs/private.key",
            "keystore.p12",
            "cert.pfx",
            "truststore.jks",
            "id_rsa",
            ".ssh/id_ed25519",
            "credentials.json",
            "gcp/service-account-prod.json",
            "config/client_secret.json",
        ]
        for path in blocked:
            self.assertFalse(_is_valid_file_path(path, 100, 100), f"Expected blocked: {path}")

        allowed = [
            ".env.example",
            ".env.sample",
            ".env.template",
            "src/app.py",
            "package.json",
        ]
        for path in allowed:
            self.assertTrue(_is_valid_file_path(path, 100, 100), f"Expected allowed: {path}")


def _make_mock_repo(num_files: int):
    mock_repo = MagicMock()
    mock_repo.default_branch = "main"
    mock_repo.full_name = "owner/repo"
    tree_items = [
        SimpleNamespace(type="blob", path=f"src/mod_{i}.py", size=100, sha=f"sha_{i}")
        for i in range(num_files)
    ]
    mock_repo.get_git_tree.return_value = SimpleNamespace(tree=tree_items, truncated=False)
    encoded = base64.b64encode(b"print('ok')").decode("ascii")
    mock_repo.get_git_blob.return_value = SimpleNamespace(encoding="base64", content=encoded)
    return mock_repo


def test_demo_ephemeral_token_uses_fallback_token(monkeypatch):
    monkeypatch.setenv("GITHUB_FALLBACK_TOKEN", "ghp_server_fallback_real")
    mock_repo = _make_mock_repo(2)
    mock_client = MagicMock()
    mock_client.get_repo.return_value = mock_repo

    with patch("app.core.github_client.Auth.Token") as mock_auth_token, patch(
        "app.core.github_client.Github", return_value=mock_client
    ):
        result = fetch_repository_files("https://github.com/owner/repo", "demo_ephemeral_token")

    mock_auth_token.assert_called_once_with("ghp_server_fallback_real")
    assert result.files_analyzed == 2


def test_bad_credentials_401_falls_back_cleanly(monkeypatch):
    monkeypatch.delenv("GITHUB_FALLBACK_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    mock_repo = _make_mock_repo(1)

    bad_client = MagicMock()
    bad_client.get_repo.side_effect = BadCredentialsException(401, {"message": "Bad credentials"}, None)
    anon_client = MagicMock()
    anon_client.get_repo.return_value = mock_repo

    with patch("app.core.github_client.Github", side_effect=[bad_client, anon_client]):
        result = fetch_repository_files("https://github.com/owner/repo", "ghp_invalid_token_abc")

    assert result.files_analyzed == 1


def test_fetch_uses_max_files_per_repo_40_and_builds_file_tree_before_truncation(monkeypatch):
    from app.config import get_settings

    monkeypatch.setenv("MAX_SOURCE_FILES", "20")
    monkeypatch.setenv("MAX_FILES_PER_REPO", "40")
    get_settings.cache_clear()

    mock_repo = _make_mock_repo(50)
    mock_client = MagicMock()
    mock_client.get_repo.return_value = mock_repo

    with patch("app.core.github_client.Github", return_value=mock_client):
        result = fetch_repository_files("https://github.com/owner/repo", "")

    assert result.files_analyzed == 40
    assert result.files_total == 50
    assert result.truncated is True
    assert len(result.file_tree) == 50


if __name__ == "__main__":
    unittest.main()
