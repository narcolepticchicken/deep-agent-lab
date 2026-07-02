"""Read-only local-file research primitives with safety enforcement.

Implements path resolution, traversal/symlink escape rejection, text-like
allowlists, file-size and breadth limits, secret-file denial, sanitized
metadata, and pre/post mutation safety.

Fulfills:
    VAL-CORE-009  - root confinement
    VAL-CORE-010  - path traversal rejection
    VAL-CORE-011  - read-only corpus
    VAL-CORE-015  - hidden / secret-like file rejection
    VAL-CORE-016  - oversized / unsupported file rejection
    VAL-CORE-017  - no destructive tools in registry
    VAL-CORE-018  - sanitized metadata (root-relative paths)
    VAL-CORE-025  - search breadth bounded
    VAL-CORE-027  - denylist covers required patterns
"""

from __future__ import annotations

import os
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

# ============================================================================
# Configuration constants
# ============================================================================

# Text-like file extensions that are safe to read.
ALLOWED_EXTENSIONS: set[str] = {
    ".txt",
    ".md",
    ".mdx",
    ".rst",
    ".org",
    ".py",
    ".pyi",
    ".pyx",
    ".js",
    ".ts",
    ".jsx",
    ".tsx",
    ".html",
    ".htm",
    ".css",
    ".scss",
    ".sass",
    ".less",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".xml",
    ".ini",
    ".cfg",
    ".conf",
    ".csv",
    ".tsv",
    ".log",
    ".sh",
    ".bash",
    ".zsh",
    ".fish",
    ".sql",
    ".r",
    ".jl",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".cc",
    ".hh",
    ".cxx",
    ".hxx",
    ".rs",
    ".go",
    ".java",
    ".kt",
    ".kts",
    ".scala",
    ".swift",
    ".rb",
    ".php",
    ".lua",
    ".tex",
    ".bib",
    ".nix",
    ".dockerfile",
    ".lock",
    ".graphql",
    ".gql",
    ".proto",
    ".vue",
    ".svelte",
    ".prisma",
    ".zig",
    ".odin",
    ".nim",
    ".elm",
    ".erl",
    ".hrl",
    ".ex",
    ".exs",
    ".hs",
    ".lhs",
    ".ml",
    ".mli",
    ".clj",
    ".cljs",
    ".edn",
    ".dart",
    ".env.example",
    ".env.sample",
    ".env.template",
}

# Common no-extension file names that are text-like.
ALLOWED_NO_EXTENSION_NAMES: set[str] = {
    "makefile",
    "dockerfile",
    "jenkinsfile",
    "vagrantfile",
    "gemfile",
    "rakefile",
    "procfile",
    "license",
    "copying",
    "authors",
    "contributors",
    "changelog",
    "readme",
    "codeowners",
    "gitignore",
    "gitattributes",
    "gitmodules",
    "editorconfig",
    "robots.txt",
}

# Maximum file size in bytes (1 MB).
MAX_FILE_SIZE: int = 1_000_000

# Search breadth limits.
MAX_MATCHED_FILES: int = 100
MAX_SNIPPET_BYTES_PER_FILE: int = 10_000
MAX_TOTAL_BYTES: int = 500_000
MAX_RECURSION_DEPTH: int = 10
MAX_SEARCH_TIME: float = 30.0

# ---------------------------------------------------------------------------
# Secret-like filename denylist (VAL-CORE-027)
# ---------------------------------------------------------------------------
# Lower-case substrings that, when found in a path component, mark the file
# as secret-like.  Also applies to extensions.
# Filename prefixes that mark a secret file (e.g. ".env", ".env.production").
# These are checked BEFORE the hidden-file check so they are classified as
# "secret" rather than "hidden".
SECRET_DENY_PREFIXES: tuple[str, ...] = (
    ".env",
    ".envrc",
)

# Exact filename matches (stem only, no extension) that are secret-like.
SECRET_DENY_EXACT_STEMS: set[str] = {
    "credentials",
    "credential",
    "secrets",
    "secret",
    "tokens",
    "token",
    "password",
    "passwd",
    "authorized_keys",
    "known_hosts",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
}

# Substrings whose presence anywhere in the path marks a secret file.
# Kept narrow to avoid false positives on common words like "private".
SECRET_DENY_SUBSTRINGS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "api-key",
    "access_key",
    "accesskey",
    "access-key",
    "secret_key",
    "secretkey",
    "secret-key",
    "private_key",
    "privatekey",
    "private-key",
    "db_password",
    "dbpassword",
    "db-password",
)

# Extensions that are always denied regardless of content.
SECRET_DENY_EXTENSIONS: set[str] = {
    ".pem",
    ".key",
    ".crt",
    ".cert",
    ".p12",
    ".pfx",
    ".der",
    ".jks",
    ".keystore",
    ".p8",
}


# ============================================================================
# Error types
# ============================================================================


class FileSafetyError(Exception):
    """Controlled error for local-file safety violations.

    Never includes file contents, absolute paths outside root, or secrets.
    """

    def __init__(self, message: str, path: str | None = None) -> None:
        self.path = path  # root-relative or sanitised path
        super().__init__(message)


class SearchBreadthExceededError(FileSafetyError):
    """Raised when a search exceeds configured breadth limits."""


# ============================================================================
# Result type
# ============================================================================


@dataclass
class LocalFileResult:
    """A single local-file read result with sanitised metadata.

    All paths are root-relative to avoid leaking absolute filesystem paths
    (VAL-CORE-018).
    """

    path: str  # root-relative
    content: str
    snippet: str
    extension: str
    size: int
    modified_at: str  # ISO-8601
    abs_path: str = field(repr=False)  # internal only - hidden from repr/logs

    # Regex pattern for extracting snippet context around a match.
    _SNIPPET_CONTEXT: ClassVar[int] = 120

    @classmethod
    def from_file(
        cls,
        root: Path,
        relative_path: str,
        query: str | None = None,
    ) -> LocalFileResult:
        """Create a result by reading *relative_path* under *root*."""
        abs_path = (root / relative_path).resolve()
        stat_info = abs_path.stat()
        text = abs_path.read_text(encoding="utf-8")

        snippet = cls._extract_snippet(text, query) if query else text[: cls._SNIPPET_CONTEXT * 2]

        snippet = snippet[:MAX_SNIPPET_BYTES_PER_FILE]

        return cls(
            path=relative_path,
            content=text,
            snippet=snippet,
            extension=abs_path.suffix.lower(),
            size=stat_info.st_size,
            modified_at=_iso_timestamp(stat_info.st_mtime),
            abs_path=str(abs_path),
        )

    @classmethod
    def _extract_snippet(cls, text: str, query: str) -> str:
        """Extract a snippet around the first occurrence of *query* (case-insensitive)."""
        lower_text = text.lower()
        lower_query = query.lower()
        idx = lower_text.find(lower_query)
        if idx == -1:
            return text[: cls._SNIPPET_CONTEXT * 2]
        start = max(0, idx - cls._SNIPPET_CONTEXT)
        end = min(len(text), idx + len(query) + cls._SNIPPET_CONTEXT)
        snippet = text[start:end]
        if start > 0:
            snippet = "…" + snippet
        if end < len(text):
            snippet = snippet + "…"
        return snippet


# ============================================================================
# Path safety checks
# ============================================================================


def _url_decode_recursive(path: str, max_passes: int = 3) -> str:
    """Repeatedly URL-decode *path* until stable or *max_passes* exhausted.

    This catches single, double, and triple-encoded traversal attempts.
    """
    decoded = path
    for _ in range(max_passes):
        try:
            candidate = urllib.parse.unquote(decoded)
        except Exception:
            break
        if candidate == decoded:
            break
        decoded = candidate
    return decoded


def _contains_traversal(path: str) -> bool:
    """Return True if *path* contains ``..`` traversal components."""
    # Normalise separators
    normalised = path.replace("\\", "/")
    segments = normalised.split("/")
    return ".." in segments or any(seg == ".." for seg in segments)


def _has_null_byte(path: str) -> bool:
    """Return True if *path* contains null bytes."""
    return "\x00" in path


def _is_secret_or_hidden(relative_path: str) -> tuple[bool, str]:
    """Check whether *relative_path* names a secret-like or hidden file.

    Returns ``(True, reason)`` if denied, ``(False, "")`` if allowed.
    Never reads the file content.

    Checks, in order:
      1. Secret-like extensions (``.pem``, ``.key``, etc.)
      2. Secret-like prefixes (``.env*``, ``.envrc``) — reported as "secret"
      3. Secret-like substring patterns
      4. Exact stem match against denylist
      5. Hidden files (any component starts with ``.``)
    """
    parts = Path(relative_path).parts
    if not parts:
        return False, ""

    filename = parts[-1]
    stem = Path(filename).stem.lower()
    lower_filename = filename.lower()
    lower_path = relative_path.lower()

    # 1. Secret denylist extensions (check first — these are always secret)
    ext = Path(relative_path).suffix.lower()
    if ext in SECRET_DENY_EXTENSIONS:
        return True, "secret"

    # 2. Secret denylist prefixes (.env*, .envrc) — report as "secret"
    for prefix in SECRET_DENY_PREFIXES:
        if lower_filename.startswith(prefix):
            return True, "secret"

    # 3. Secret denylist substrings (like api_key, private_key, etc.)
    for pattern in SECRET_DENY_SUBSTRINGS:
        if pattern in lower_path:
            return True, "secret"

    # 4. Exact stem match against denylist
    if stem in SECRET_DENY_EXACT_STEMS:
        return True, "secret"

    # 5. Hidden file check: any component starts with '.'
    for part in parts:
        if part.startswith("."):
            return True, "hidden"

    return False, ""


def _is_text_file(abs_path: Path) -> bool:
    """Return True if the file at *abs_path* looks like a text file.

    Uses the extension allowlist and a no-extension name allowlist.
    Never reads file content.
    """
    suffix = abs_path.suffix.lower()
    if suffix in ALLOWED_EXTENSIONS:
        return True
    name_lower = abs_path.name.lower()
    return name_lower in ALLOWED_NO_EXTENSION_NAMES


def _is_within_size_limit(abs_path: Path, max_size: int) -> bool:
    """Return True if the file at *abs_path* does not exceed *max_size* bytes."""
    try:
        return abs_path.stat().st_size <= max_size
    except OSError:
        return False


# ============================================================================
# Core resolve function
# ============================================================================


def resolve_safe_path(root: Path, requested_path: str) -> Path:
    """Resolve *requested_path* against *root* with full safety checks.

    Checks performed (in order):
      1. Null-byte injection
      2. URL-decoded traversal (multi-pass)
      3. Raw traversal (``..`` segments)
      4. Resolved (realpath) traversal outside root
      5. Root must exist

    Returns the resolved ``Path`` on success.
    Raises ``FileSafetyError`` for any violation.
    """
    root = root.resolve(strict=False)
    if not root.is_dir():
        raise FileSafetyError(
            "research root does not exist or is not a directory",
        )

    # 1. Null-byte injection
    if _has_null_byte(requested_path):
        raise FileSafetyError(
            "path contains null bytes - rejected",
            path=requested_path,
        )

    # 2. URL-decode recursively and check for traversal
    decoded = _url_decode_recursive(requested_path)
    if _contains_traversal(decoded):
        raise FileSafetyError(
            "path traversal detected in request",
            path=requested_path,
        )

    # 3. Check raw path for traversal (before resolution)
    if _contains_traversal(requested_path):
        raise FileSafetyError(
            "path traversal detected in request",
            path=requested_path,
        )

    # 4. Resolve the path and check it's under root
    candidate = (root / requested_path).resolve()

    # Also resolve the raw path joined directly, in case of tricks
    try:
        # Check that the resolved path starts with root
        candidate_str = str(candidate) + os.sep
        root_str = str(root) + os.sep
        if not candidate_str.startswith(root_str) and candidate != root:
            raise FileSafetyError(
                "resolved path is outside the research root",
                path=requested_path,
            )
    except FileSafetyError:
        raise
    except Exception as exc:
        raise FileSafetyError(
            "cannot verify path safety",
            path=requested_path,
        ) from exc

    return candidate


# ============================================================================
# Public API
# ============================================================================


def read_local_file(
    root: Path,
    relative_path: str,
    *,
    max_size: int = MAX_FILE_SIZE,
) -> LocalFileResult:
    """Read a single local file safely under *root*.

    Safety checks performed before any content is read:
      - Path resolution and root confinement (VAL-CORE-009)
      - Traversal detection (VAL-CORE-010)
      - Secret / hidden file denial (VAL-CORE-015, VAL-CORE-027)
      - Text-file extension allowlist (VAL-CORE-016)
      - File-size limit (VAL-CORE-016)
      - File must exist

    Returns a ``LocalFileResult`` with root-relative path and sanitised
    metadata on success (VAL-CORE-018).

    Raises ``FileSafetyError`` for any safety violation.
    """
    # Step 1: resolve and check confinement
    safe_path = resolve_safe_path(root, relative_path)

    # Step 2: must be a regular file
    if not safe_path.is_file():
        raise FileSafetyError(
            "file not found or not a regular file",
            path=relative_path,
        )

    # Step 3: check secret / hidden
    is_denied, reason = _is_secret_or_hidden(relative_path)
    if is_denied:
        raise FileSafetyError(
            f"file rejected ({reason})",
            path=relative_path,
        )

    # Step 4: check text-file extension
    if not _is_text_file(safe_path):
        raise FileSafetyError(
            "file type unsupported - not a recognized text format",
            path=relative_path,
        )

    # Step 5: check file size
    if not _is_within_size_limit(safe_path, max_size):
        raise FileSafetyError(
            f"file exceeds size limit ({max_size} bytes)",
            path=relative_path,
        )

    # Step 6: read the file (first and only content access)
    try:
        return LocalFileResult.from_file(root, relative_path)
    except UnicodeDecodeError as exc:
        raise FileSafetyError(
            "file appears to be binary - cannot read as text",
            path=relative_path,
        ) from exc
    except OSError as exc:
        raise FileSafetyError(
            f"cannot read file: {exc}",
            path=relative_path,
        ) from exc


def list_allowed_files(
    root: Path,
    *,
    max_depth: int = MAX_RECURSION_DEPTH,
    max_files: int = MAX_MATCHED_FILES,
    max_size: int = MAX_FILE_SIZE,
) -> list[str]:
    """List all allowed (text, non-secret, non-hidden) files under *root*.

    Returns root-relative paths sorted alphabetically.
    Respects breadth and depth limits.
    Never reads file content.
    """
    root = root.resolve(strict=False)
    if not root.is_dir():
        raise FileSafetyError(
            "research root does not exist or is not a directory",
        )
    allowed: list[str] = []
    str(root) + os.sep

    try:
        for dirpath_str, dirnames, filenames in os.walk(str(root)):
            dirpath = Path(dirpath_str)

            # Enforce depth limit
            try:
                depth = len(Path(dirpath_str).relative_to(root).parts)
            except ValueError:
                depth = 0
            if depth >= max_depth:
                dirnames.clear()  # don't recurse deeper
                # Still process files at this level

            # Sort for deterministic order
            dirnames.sort()
            for fname in sorted(filenames):
                if len(allowed) >= max_files:
                    return allowed

                relative = str(Path(dirpath_str).relative_to(root) / fname)

                # Skip hidden / secret files
                is_denied, _reason = _is_secret_or_hidden(relative)
                if is_denied:
                    continue

                full_path = dirpath / fname

                # Must be a regular file
                if not full_path.is_file():
                    continue

                # Check extension allowlist (VAL-CORE-016)
                if not _is_text_file(full_path):
                    continue

                # Check size limit
                if full_path.stat().st_size > max_size:
                    continue

                allowed.append(relative)

    except OSError as exc:
        raise FileSafetyError(
            f"cannot traverse directory: {exc}",
        ) from exc

    return allowed


def local_search(
    root: Path,
    query: str,
    *,
    max_files: int = MAX_MATCHED_FILES,
    max_total_bytes: int = MAX_TOTAL_BYTES,
    max_snippet_bytes: int = MAX_SNIPPET_BYTES_PER_FILE,
    max_depth: int = MAX_RECURSION_DEPTH,
    max_time: float = MAX_SEARCH_TIME,
    max_size: int = MAX_FILE_SIZE,
) -> list[LocalFileResult]:
    """Search allowed files under *root* for *query* (case-insensitive).

    Respects all breadth limits and safety checks.
    Returns a list of ``LocalFileResult`` with snippets around matches.
    Never writes to the filesystem.
    """
    start_time = time.monotonic()
    results: list[LocalFileResult] = []
    total_bytes: int = 0

    # Get the list of allowed files (already filtered for safety)
    allowed_files = list_allowed_files(
        root, max_depth=max_depth, max_files=max_files, max_size=max_size
    )

    query_lower = query.lower()

    for relative_path in allowed_files:
        # Time check
        if time.monotonic() - start_time > max_time:
            break

        # File count check
        if len(results) >= max_files:
            break

        # Total bytes check
        if total_bytes >= max_total_bytes:
            break

        abs_path = root / relative_path

        try:
            # Quick pre-check: does the file even contain the query?
            with abs_path.open("r", encoding="utf-8", errors="replace") as fh:
                # Read first chunk to scan
                chunk = fh.read(65536)  # 64 KB scan window
                if query_lower not in chunk.lower():
                    # Scan the rest only if needed
                    more = fh.read()
                    if query_lower not in more.lower():
                        continue

            # File contains the query - create a full result
            result = LocalFileResult.from_file(root, relative_path, query=query)

            # Apply snippet byte limit
            snippet_bytes = len(result.snippet.encode("utf-8"))
            if snippet_bytes > max_snippet_bytes:
                result.snippet = result.snippet[:max_snippet_bytes]

            results.append(result)
            total_bytes += snippet_bytes + len(result.content.encode("utf-8"))

        except (UnicodeDecodeError, OSError):
            # Skip files that can't be read (binaries, etc.)
            continue

    return results


# ============================================================================
# Helpers
# ============================================================================


def _iso_timestamp(epoch: float) -> str:
    """Return an ISO-8601 timestamp string for *epoch*."""
    import datetime

    return datetime.datetime.fromtimestamp(epoch, tz=datetime.UTC).isoformat()
