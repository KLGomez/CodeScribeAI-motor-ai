import base64
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from github import Auth, BadCredentialsException, Github, GithubException

from app.config import get_settings
from app.core.exceptions import (
    GitHubRateLimitException,
    RepoEmptyException,
    RepoNotFoundException,
)
from app.core.prioritizer import score_filepath
from app.services.usage import current_usage

logger = logging.getLogger(__name__)

STRICT_GITHUB_URL_REGEX = re.compile(
    r"^https://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?/?$"
)

SKIP_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico", ".webp",
    ".pdf", ".zip", ".tar", ".gz", ".lock", ".map", ".woff",
    ".woff2", ".ttf", ".eot", ".mp4", ".mp3", ".tsbuildinfo",
    ".min.js", ".min.css", ".exe", ".bin", ".pyc", ".iso",
}

SENSITIVE_EXTENSIONS = {".pem", ".key", ".p12", ".pfx", ".jks"}

ALLOWED_ENV_TEMPLATES = {".env.example", ".env.sample", ".env.template"}

SENSITIVE_FILENAMES = {"id_rsa", "id_ed25519", "credentials.json"}

SKIP_FILENAMES = {
    "pnpm-lock.yaml", "package-lock.json", "yarn.lock", "bun.lockb",
    "cargo.lock", "poetry.lock", "composer.lock", "gemfile.lock",
    "license", "license.md", "license.txt", ".ds_store",
}

SKIP_DIRS = {
    "node_modules", ".git", "dist", "build", ".next", ".nuxt",
    "__pycache__", ".venv", "venv", ".idea", ".vscode",
    "coverage", ".nyc_output", ".cache", "public",
}

MAX_FILE_TREE_PATHS = 200


@dataclass
class RepositoryFilesResult:
    files: Dict[str, str]
    files_analyzed: int
    files_total: int
    truncated: bool
    file_tree: List[str] = field(default_factory=list)


def parse_github_url(url: str) -> tuple[str, str]:
    if not url or not isinstance(url, str):
        raise ValueError("Invalid GitHub URL: URL is empty or not a string")

    # Disallow forbidden characters: credentials, backslashes, colons after scheme, whitespace, non-ascii
    clean_url = url.strip()
    if not clean_url.isascii():
        raise ValueError(f"Invalid GitHub URL: contains non-ASCII characters: {url}")

    if any(ch in clean_url for ch in (" ", "\t", "\n", "\r", "@", "\\")):
        raise ValueError(f"Invalid GitHub URL: contains invalid characters: {url}")

    match = STRICT_GITHUB_URL_REGEX.match(clean_url)
    if not match:
        raise ValueError(f"Invalid GitHub URL: {url}")

    owner = match.group(1)
    repo = match.group(2)

    # Disallow directory traversal or dot names
    if owner in (".", "..") or repo in (".", "..") or ".." in owner or ".." in repo:
        raise ValueError(f"Invalid GitHub URL: path traversal detected: {url}")

    return owner, repo


def _is_sensitive_file(filename_lower: str) -> bool:
    if (filename_lower == ".env" or filename_lower.startswith(".env.")) and filename_lower not in ALLOWED_ENV_TEMPLATES:
        return True
    if filename_lower in SENSITIVE_FILENAMES:
        return True
    if filename_lower.startswith("service-account") and filename_lower.endswith(".json"):
        return True
    if "secret" in filename_lower and filename_lower.endswith(".json"):
        return True
    ext = "." + filename_lower.rsplit(".", 1)[-1] if "." in filename_lower else ""
    return ext in SENSITIVE_EXTENSIONS


def _is_valid_file_path(path: str, size: int | None, max_kb: int) -> bool:
    parts = path.split("/")
    if any(part.lower() in SKIP_DIRS for part in parts[:-1]):
        return False
    filename = parts[-1].lower()
    if filename in SKIP_FILENAMES or _is_sensitive_file(filename):
        return False
    ext = "." + filename.rsplit(".", 1)[-1] if "." in filename else ""
    if ext in SKIP_EXTENSIONS or filename.endswith(".min.js") or filename.endswith(".min.css"):
        return False
    if size is not None and size > max_kb * 1024:
        return False
    return True


def _normalize_github_token(token: Optional[str]) -> Optional[str]:
    if not token or token == "demo_ephemeral_token" or token.startswith("ghp_demo"):
        return None
    return token


def _create_github_client(token: Optional[str]) -> Github:
    return Github(auth=Auth.Token(token)) if token else Github()


def _resolve_repository_with_fallback(owner: str, repo_name: str, candidate_tokens: List[Optional[str]]):
    last_exc: Optional[Exception] = None
    for idx, token in enumerate(candidate_tokens):
        client = _create_github_client(token)
        try:
            return client.get_repo(f"{owner}/{repo_name}")
        except BadCredentialsException as exc:
            last_exc = exc
            logger.warning("GitHub credentials rejected (401) for candidate #%d, trying next fallback", idx)
            continue
        except GithubException as exc:
            last_exc = exc
            status_code = getattr(exc, "status", None)
            msg = str(exc).lower()
            if status_code == 401:
                logger.warning("GitHub credentials rejected (401) for candidate #%d, trying next fallback", idx)
                continue
            if status_code == 404:
                raise RepoNotFoundException()
            if status_code in (403, 429) or "rate limit" in msg:
                raise GitHubRateLimitException()
            if idx < len(candidate_tokens) - 1:
                logger.warning("GitHub access failed for candidate #%d (%s), trying next fallback", idx, status_code)
                continue
            err_msg = exc.data.get("message", str(exc)) if isinstance(getattr(exc, "data", None), dict) else str(exc)
            raise ValueError(f"Cannot access repository {owner}/{repo_name}: {err_msg}")

    err_detail = str(last_exc) if last_exc else "authentication failed"
    raise ValueError(f"Cannot access repository {owner}/{repo_name}: {err_detail}")


def public_revision(repo_url: str) -> str | None:
    owner, name = parse_github_url(repo_url)
    repo = _resolve_repository_with_fallback(owner, name, [None])
    if repo.private is not False:
        return None
    return repo.get_branch(repo.default_branch).commit.sha


def fetch_repository_files(repo_url: str, github_token: str) -> RepositoryFilesResult:
    """
    Fetches file contents from a GitHub repository.
    Prefers the Git Trees API (recursive) to retrieve the entire repo tree in 1 single request.
    Falls back to recursive folder traversal if needed.
    """
    settings = get_settings()

    user_token = _normalize_github_token(github_token)
    fallback_token = _normalize_github_token(settings.github_fallback_token or os.getenv("GITHUB_TOKEN"))

    candidate_tokens: List[Optional[str]] = []
    if user_token:
        candidate_tokens.append(user_token)
    if fallback_token and fallback_token not in candidate_tokens:
        candidate_tokens.append(fallback_token)
    candidate_tokens.append(None)

    owner, repo_name = parse_github_url(repo_url)
    repo = _resolve_repository_with_fallback(owner, repo_name, candidate_tokens)

    usage = current_usage.get()
    revision = None
    if usage is not None:
        if repo.private is not False:
            raise RepoNotFoundException()
        revision = repo.get_branch(repo.default_branch).commit.sha
        usage.commit = revision

    # Try Git Trees API first (drastically reduces requests from N to ~1 + blob downloads)
    try:
        return _fetch_via_git_tree(
            repo,
            revision=revision,
            max_files=settings.max_files_per_repo,
            max_kb=settings.max_file_size_kb,
            max_chars=settings.max_chars_per_file,
        )
    except (RepoNotFoundException, GitHubRateLimitException, RepoEmptyException):
        raise
    except Exception as e:
        logger.warning(f"Git Trees API failed for {owner}/{repo_name} ({type(e).__name__}), falling back to standard traversal")
        files: Dict[str, str] = {}
        _traverse(repo, "", files, settings.max_files_per_repo, settings.max_file_size_kb, settings.max_chars_per_file, revision)
        if not files:
            raise RepoEmptyException()
        return RepositoryFilesResult(
            files=files,
            files_analyzed=len(files),
            files_total=len(files),
            truncated=False,
            file_tree=list(files.keys())[:MAX_FILE_TREE_PATHS],
        )


def _fetch_via_git_tree(repo, max_files: int, max_kb: int, max_chars: int, revision: str | None = None) -> RepositoryFilesResult:
    branch = revision or repo.default_branch or "main"
    try:
        git_tree = repo.get_git_tree(branch, recursive=True)
    except GithubException as e:
        if getattr(e, "status", None) == 404:
            raise RepoNotFoundException()
        if getattr(e, "status", None) in (403, 429) or "rate limit" in str(e).lower():
            raise GitHubRateLimitException()
        raise

    if not git_tree or not git_tree.tree:
        raise RepoEmptyException()

    is_truncated = bool(getattr(git_tree, "truncated", False))
    if is_truncated:
        logger.warning(f"Git tree for repository {repo.full_name} is truncated by GitHub (exceeded 100,000 entries)")

    all_blobs = [item for item in git_tree.tree if item.type == "blob"]
    files_total = len(all_blobs)

    candidate_elements = [
        item for item in all_blobs
        if _is_valid_file_path(item.path, getattr(item, "size", None), max_kb)
    ]

    if not candidate_elements:
        raise RepoEmptyException()

    # Build file_tree from filtered Git Tree paths before truncating blobs to max_files_per_repo
    file_tree_paths = [item.path for item in candidate_elements[:MAX_FILE_TREE_PATHS]]

    # Prioritize candidate files using domain heuristics
    candidate_elements.sort(key=lambda item: (score_filepath(item.path), len(item.path)))
    selected_elements = candidate_elements[:max_files]

    files: Dict[str, str] = {}
    for item in selected_elements:
        try:
            blob = repo.get_git_blob(item.sha)
            if blob.encoding == "base64":
                raw_bytes = base64.b64decode(blob.content)
            else:
                raw_bytes = blob.content.encode("utf-8")
            decoded_text = raw_bytes.decode("utf-8", errors="replace")
            files[item.path] = decoded_text[:max_chars]
        except Exception as err:
            logger.debug(f"Failed to fetch blob for {item.path}: {err}")
            try:
                content_file = repo.get_contents(item.path, ref=revision) if revision else repo.get_contents(item.path)
                decoded_text = content_file.decoded_content.decode("utf-8", errors="replace")
                files[item.path] = decoded_text[:max_chars]
            except Exception:
                pass

    if not files:
        raise RepoEmptyException()

    return RepositoryFilesResult(
        files=files,
        files_analyzed=len(files),
        files_total=files_total,
        truncated=is_truncated or (files_total > max_files),
        file_tree=file_tree_paths,
    )


def _traverse(
    repo, path: str, files: Dict[str, str], max_files: int, max_kb: int, max_chars: int, revision: str | None = None
) -> None:
    if len(files) >= max_files:
        return
    try:
        contents = repo.get_contents(path, ref=revision) if revision else repo.get_contents(path)
    except GithubException:
        return

    if not isinstance(contents, list):
        contents = [contents]

    for item in contents:
        if len(files) >= max_files:
            break
        if item.type == "dir":
            dirname = item.path.split("/")[-1]
            if dirname not in SKIP_DIRS:
                _traverse(repo, item.path, files, max_files, max_kb, max_chars, revision)
        elif item.type == "file":
            if _is_valid_file_path(item.path, item.size, max_kb):
                try:
                    decoded = item.decoded_content.decode("utf-8", errors="replace")
                    files[item.path] = decoded[:max_chars]
                except Exception:
                    pass
