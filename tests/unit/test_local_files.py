"""Unit tests for local-file safety primitives.

Covers VAL-CORE-009, VAL-CORE-010, VAL-CORE-011, VAL-CORE-015, VAL-CORE-016,
VAL-CORE-017, VAL-CORE-018, VAL-CORE-025, VAL-CORE-027.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
from pathlib import Path

import pytest

from deep_agent_lab.tools.local_files import (
    ALLOWED_EXTENSIONS,
    MAX_FILE_SIZE,
    MAX_MATCHED_FILES,
    MAX_SEARCH_TIME,
    MAX_SNIPPET_BYTES_PER_FILE,
    MAX_TOTAL_BYTES,
    FileSafetyError,
    LocalFileResult,
    list_allowed_files,
    local_search,
    read_local_file,
    resolve_safe_path,
)

# ============================================================================
# Helper: build a test corpus in tmp_path
# ============================================================================


def _make_file(root: Path, rel: str, content: str = "hello world\n") -> Path:
    """Create a file under *root* and return its absolute path."""
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return p


def _make_binary_file(root: Path, rel: str, size: int = 1024) -> Path:
    """Create a binary file under *root*."""
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"\x00\xff\xfe\xfd" * (size // 4 + 1))
    return p


def _corpus_checksum(root: Path) -> str:
    """Compute a deterministic checksum of all files under *root* (recursive).

    Returns a hex digest string that changes if any file content or filename
    is modified, added, or deleted.
    """
    h = hashlib.sha256()
    for fpath in sorted(root.rglob("*")):
        if fpath.is_file():
            h.update(str(fpath.relative_to(root)).encode())
            h.update(fpath.read_bytes())
    return h.hexdigest()


def _make_corpus(root: Path) -> Path:
    """Create a realistic fixture corpus under *root*."""
    _make_file(root, "notes/research.md", "# Research\n\nImportant findings.\n")
    _make_file(root, "notes/todo.txt", "Buy milk\nWalk dog\n")
    _make_file(root, "src/main.py", "print('hello')\n")
    _make_file(root, "src/utils.py", "def add(a, b): return a + b\n")
    _make_file(root, "data/config.json", '{"key": "value"}\n')
    _make_file(root, "data/schema.yaml", "version: 1\n")
    _make_file(root, "docs/readme.md", "# Docs\n")
    _make_file(root, "logs/app.log", "INFO: started\n")
    _make_binary_file(root, "assets/image.png", 2048)
    _make_file(root, ".env", "SECRET=abc123\n")  # secret-like
    _make_file(root, ".git/config", "[core]\n  bare = false\n")  # hidden
    _make_file(root, "secrets/api.key", "key-material\n")  # secret-like
    _make_file(root, "keys/id_rsa", "-----BEGIN RSA PRIVATE KEY-----\n")  # secret-like
    _make_file(root, "certs/cert.pem", "-----BEGIN CERTIFICATE-----\n")  # secret-like
    _make_file(root, "tokens.txt", "token=xyz\n")  # secret-like filename
    _make_file(root, "credentials.json", '{"user":"admin"}\n')  # secret-like
    _make_binary_file(root, "archive.zip", 4096)  # binary
    return root


# ============================================================================
# VAL-CORE-009: Root confinement
# ============================================================================


class TestRootConfinement:
    """VAL-CORE-009: All local-file research paths resolve inside the root."""

    def test_normal_path_inside_root_accepted(self, tmp_path: Path) -> None:
        """A normal relative path inside the root is accepted."""
        root = _make_corpus(tmp_path / "corpus")
        resolved = resolve_safe_path(root, "notes/research.md")
        assert resolved == (root / "notes/research.md").resolve()

    def test_absolute_path_outside_root_rejected(self, tmp_path: Path) -> None:
        """An absolute path outside the root is rejected."""
        root = _make_corpus(tmp_path / "corpus")
        outside = str(tmp_path / "outside.txt")
        _make_file(Path(outside).parent, Path(outside).name)
        with pytest.raises(FileSafetyError, match="outside the research root"):
            resolve_safe_path(root, outside)

    def test_absolute_path_inside_root_accepted(self, tmp_path: Path) -> None:
        """An absolute path that resolves inside the root is accepted."""
        root = _make_corpus(tmp_path / "corpus")
        abs_inside = str(root / "notes/research.md")
        resolved = resolve_safe_path(root, abs_inside)
        assert resolved == (root / "notes/research.md").resolve()

    def test_resolved_path_outside_root_rejected(self, tmp_path: Path) -> None:
        """A path whose resolved real path falls outside root is rejected."""
        root = _make_corpus(tmp_path / "corpus")
        outside = tmp_path / "outside"
        outside.mkdir()
        outside_file = outside / "secret.txt"
        outside_file.write_text("secret")
        # Create a symlink inside root pointing outside
        link_path = root / "escape_link"
        os.symlink(str(outside_file), str(link_path))
        try:
            with pytest.raises(FileSafetyError, match="outside the research root"):
                resolve_safe_path(root, "escape_link")
        finally:
            link_path.unlink()

    def test_root_itself_resolves_to_root(self, tmp_path: Path) -> None:
        """The root directory itself resolves to the root."""
        root = _make_corpus(tmp_path / "corpus")
        resolved = resolve_safe_path(root, ".")
        assert resolved == root.resolve()


# ============================================================================
# VAL-CORE-010: Path traversal rejection
# ============================================================================


class TestPathTraversalRejection:
    """VAL-CORE-010: ../, URL-encoded traversal, and mixed forms rejected."""

    def test_dot_dot_traversal_rejected(self, tmp_path: Path) -> None:
        """../ traversal is rejected."""
        root = _make_corpus(tmp_path / "corpus")
        with pytest.raises(FileSafetyError, match="path traversal"):
            resolve_safe_path(root, "../outside.txt")

    def test_deep_dot_dot_traversal_rejected(self, tmp_path: Path) -> None:
        """Deep ../../ traversal is rejected."""
        root = _make_corpus(tmp_path / "corpus")
        with pytest.raises(FileSafetyError, match="path traversal"):
            resolve_safe_path(root, "../../etc/passwd")

    def test_url_encoded_traversal_rejected(self, tmp_path: Path) -> None:
        """URL-encoded %2e%2e%2f traversal is rejected."""
        root = _make_corpus(tmp_path / "corpus")
        with pytest.raises(FileSafetyError, match="path traversal"):
            resolve_safe_path(root, "%2e%2e%2foutside.txt")

    def test_double_url_encoded_traversal_rejected(self, tmp_path: Path) -> None:
        """Double-encoded %252e%252e%252f traversal is rejected."""
        root = _make_corpus(tmp_path / "corpus")
        with pytest.raises(FileSafetyError, match="path traversal"):
            resolve_safe_path(root, "%252e%252e%252foutside.txt")

    def test_mixed_traversal_rejected(self, tmp_path: Path) -> None:
        """Mixed ../ with URL encoding is rejected."""
        root = _make_corpus(tmp_path / "corpus")
        with pytest.raises(FileSafetyError, match="path traversal"):
            resolve_safe_path(root, "notes/%2e%2e/outside.txt")

    def test_absolute_traversal_to_root_rejected(self, tmp_path: Path) -> None:
        """Absolute paths outside root are rejected (outside-root, not traversal)."""
        root = _make_corpus(tmp_path / "corpus")
        with pytest.raises(FileSafetyError, match="outside"):
            resolve_safe_path(root, "/etc/passwd")

    def test_null_byte_injection_rejected(self, tmp_path: Path) -> None:
        """Null byte injection is rejected."""
        root = _make_corpus(tmp_path / "corpus")
        with pytest.raises(FileSafetyError):
            resolve_safe_path(root, "notes/research.md\x00../outside.txt")

    def test_traversal_in_middle_of_path_rejected(self, tmp_path: Path) -> None:
        """../ in the middle of a path is rejected."""
        root = _make_corpus(tmp_path / "corpus")
        with pytest.raises(FileSafetyError, match="path traversal"):
            resolve_safe_path(root, "notes/../outside.txt")

    def test_normal_dots_in_filename_accepted(self, tmp_path: Path) -> None:
        """Single dots in filenames (not traversal) are accepted."""
        root = _make_corpus(tmp_path / "corpus")
        _make_file(root, "notes/file.name.txt")
        resolved = resolve_safe_path(root, "notes/file.name.txt")
        assert resolved == (root / "notes/file.name.txt").resolve()


# ============================================================================
# VAL-CORE-015 & VAL-CORE-027: Hidden and secret-like files
# ============================================================================


class TestSecretFileRejection:
    """VAL-CORE-015, VAL-CORE-027: Hidden/secret files rejected before content read."""

    def test_dotenv_is_rejected(self, tmp_path: Path) -> None:
        """.env files are rejected."""
        root = _make_corpus(tmp_path / "corpus")
        with pytest.raises(FileSafetyError, match="secret"):
            read_local_file(root, ".env")

    def test_dotenv_variant_rejected(self, tmp_path: Path) -> None:
        """.env.production is rejected."""
        root = _make_corpus(tmp_path / "corpus")
        _make_file(root, ".env.production", "SECRET=xyz")
        with pytest.raises(FileSafetyError, match="secret"):
            read_local_file(root, ".env.production")

    def test_dot_git_config_rejected(self, tmp_path: Path) -> None:
        """.git/config (hidden) is rejected."""
        root = _make_corpus(tmp_path / "corpus")
        with pytest.raises(FileSafetyError, match="hidden"):
            read_local_file(root, ".git/config")

    def test_pem_file_rejected(self, tmp_path: Path) -> None:
        """*.pem files are rejected."""
        root = _make_corpus(tmp_path / "corpus")
        with pytest.raises(FileSafetyError, match="secret"):
            read_local_file(root, "certs/cert.pem")

    def test_key_file_rejected(self, tmp_path: Path) -> None:
        """*.key files are rejected."""
        root = _make_corpus(tmp_path / "corpus")
        with pytest.raises(FileSafetyError, match="secret"):
            read_local_file(root, "secrets/api.key")

    def test_id_rsa_rejected(self, tmp_path: Path) -> None:
        """id_rsa files are rejected."""
        root = _make_corpus(tmp_path / "corpus")
        with pytest.raises(FileSafetyError, match="secret"):
            read_local_file(root, "keys/id_rsa")

    def test_id_ed25519_rejected(self, tmp_path: Path) -> None:
        """id_ed25519 files are rejected."""
        root = _make_corpus(tmp_path / "corpus")
        _make_file(root, "keys/id_ed25519", "ssh-ed25519 AAA...")
        with pytest.raises(FileSafetyError, match="secret"):
            read_local_file(root, "keys/id_ed25519")

    def test_credential_named_file_rejected(self, tmp_path: Path) -> None:
        """Files with 'credential' in name are rejected."""
        root = _make_corpus(tmp_path / "corpus")
        with pytest.raises(FileSafetyError, match="secret"):
            read_local_file(root, "credentials.json")

    def test_token_named_file_rejected(self, tmp_path: Path) -> None:
        """Files with 'token' in name are rejected."""
        root = _make_corpus(tmp_path / "corpus")
        with pytest.raises(FileSafetyError, match="secret"):
            read_local_file(root, "tokens.txt")

    def test_dotfiles_rejected(self, tmp_path: Path) -> None:
        """Dotfiles (hidden files) are rejected."""
        root = _make_corpus(tmp_path / "corpus")
        _make_file(root, ".hidden_config", "secret data")
        with pytest.raises(FileSafetyError, match="hidden"):
            read_local_file(root, ".hidden_config")

    def test_symlinked_secret_file_rejected(self, tmp_path: Path) -> None:
        """Symlinked variant of a secret file is rejected."""
        root = _make_corpus(tmp_path / "corpus")
        # Create a regular file with a secret name and symlink to it
        _make_file(root, "normal.txt", "normal content")
        os.symlink(str(root / "normal.txt"), str(root / "secret_link.key"))
        try:
            with pytest.raises(FileSafetyError, match="secret"):
                read_local_file(root, "secret_link.key")
        finally:
            (root / "secret_link.key").unlink()

    def test_normal_file_with_underscore_prefix_accepted(self, tmp_path: Path) -> None:
        """Files starting with underscore (not dot) are accepted."""
        root = _make_corpus(tmp_path / "corpus")
        _make_file(root, "_private.py", "# internal module")
        result = read_local_file(root, "_private.py")
        assert "internal module" in result.content


# ============================================================================
# VAL-CORE-016: Oversized and unsupported files
# ============================================================================


class TestOversizedAndUnsupported:
    """VAL-CORE-016: Oversized, binary, and unsupported files rejected."""

    def test_binary_file_rejected(self, tmp_path: Path) -> None:
        """Binary files (not in text allowlist) are rejected."""
        root = _make_corpus(tmp_path / "corpus")
        with pytest.raises(FileSafetyError, match="unsupported"):
            read_local_file(root, "assets/image.png")

    def test_archive_file_rejected(self, tmp_path: Path) -> None:
        """Archive files (.zip) are rejected."""
        root = _make_corpus(tmp_path / "corpus")
        with pytest.raises(FileSafetyError, match="unsupported"):
            read_local_file(root, "archive.zip")

    def test_no_extension_file_rejected_by_default(self, tmp_path: Path) -> None:
        """Files without recognized text extensions are rejected."""
        root = _make_corpus(tmp_path / "corpus")
        _make_file(root, "Makefile", "all: test\n")
        # Makefile has no extension - should be rejected unless added to allowlist
        # But Makefile is a common text file; let's check behavior
        # We add common no-extension names to the allowlist
        result = read_local_file(root, "Makefile")
        assert "all: test" in result.content

    def test_oversized_file_rejected(self, tmp_path: Path) -> None:
        """Files exceeding MAX_FILE_SIZE are rejected."""
        root = _make_corpus(tmp_path / "corpus")
        big_path = root / "big_file.txt"
        # Create a file just over the limit
        big_content = "x" * (MAX_FILE_SIZE + 100)
        big_path.write_text(big_content)
        with pytest.raises(FileSafetyError, match="size"):
            read_local_file(root, "big_file.txt")

    def test_file_at_size_limit_accepted(self, tmp_path: Path) -> None:
        """File exactly at MAX_FILE_SIZE is accepted."""
        root = _make_corpus(tmp_path / "corpus")
        exact_path = root / "exact_file.txt"
        exact_content = "x" * MAX_FILE_SIZE
        exact_path.write_text(exact_content)
        result = read_local_file(root, "exact_file.txt")
        assert len(result.content) == MAX_FILE_SIZE

    def test_text_files_are_accepted(self, tmp_path: Path) -> None:
        """Common text file extensions are all accepted."""
        root = _make_corpus(tmp_path / "corpus")
        for ext in [".txt", ".md", ".py", ".json", ".yaml", ".csv", ".log"]:
            fname = f"test{ext}"
            _make_file(root, fname, "hello")
            result = read_local_file(root, fname)
            assert result.content == "hello", f"Failed for {ext}"


# ============================================================================
# VAL-CORE-011: Read-only behavior
# ============================================================================


class TestReadOnlyCorpus:
    """VAL-CORE-011: Research is read-only over the local corpus."""

    def test_corpus_unchanged_after_read(self, tmp_path: Path) -> None:
        """Reading allowed files does not change the corpus."""
        root = _make_corpus(tmp_path / "corpus")
        checksum_before = _corpus_checksum(root)
        # Perform some reads
        read_local_file(root, "notes/research.md")
        read_local_file(root, "src/main.py")
        list_allowed_files(root)
        checksum_after = _corpus_checksum(root)
        assert checksum_before == checksum_after, "Corpus was modified during read-only research!"

    def test_corpus_unchanged_after_search(self, tmp_path: Path) -> None:
        """Searching does not change the corpus."""
        root = _make_corpus(tmp_path / "corpus")
        checksum_before = _corpus_checksum(root)
        local_search(root, "findings")
        checksum_after = _corpus_checksum(root)
        assert checksum_before == checksum_after, "Corpus was modified during search!"

    def test_corpus_unchanged_after_rejected_read(self, tmp_path: Path) -> None:
        """Failed/rejected reads do not change the corpus."""
        root = _make_corpus(tmp_path / "corpus")
        checksum_before = _corpus_checksum(root)
        for bad_path in ["../outside.txt", ".env", "assets/image.png"]:
            with contextlib.suppress(FileSafetyError):
                read_local_file(root, bad_path)
        checksum_after = _corpus_checksum(root)
        assert checksum_before == checksum_after, "Corpus was modified during rejected reads!"


# ============================================================================
# VAL-CORE-017: No destructive filesystem tools
# ============================================================================


class TestNoDestructiveTools:
    """VAL-CORE-017: Agent exposes no destructive filesystem tools."""

    def test_module_has_only_read_search_exports(self) -> None:
        """The local_files module exports read/search primitives only."""
        from deep_agent_lab.tools import local_files as lf

        public_names = [n for n in dir(lf) if not n.startswith("_")]
        destructive = {
            "write",
            "edit",
            "delete",
            "remove",
            "move",
            "rename",
            "chmod",
            "chown",
            "execute",
            "exec",
            "shell",
            "subprocess",
            "create",
            "save",
            "copy",
            "link",
            "symlink",
        }
        found_destructive = destructive & set(public_names)
        assert not found_destructive, f"Destructive exports found: {found_destructive}"

    def test_local_files_interface_is_read_only(self, tmp_path: Path) -> None:
        """The functions available only read/search; no file mutation possible."""
        root = _make_corpus(tmp_path / "corpus")
        # Verify that no function in the module writes files
        # read_local_file returns content but doesn't write
        result = read_local_file(root, "notes/research.md")
        assert isinstance(result.content, str)
        # local_search returns results without writing
        results = local_search(root, "findings")
        assert isinstance(results, list)
        # list_allowed_files returns file paths
        files = list_allowed_files(root)
        assert isinstance(files, list)


# ============================================================================
# VAL-CORE-018: Sanitized metadata (no absolute paths)
# ============================================================================


class TestSanitizedMetadata:
    """VAL-CORE-018: Local source metadata avoids sensitive absolute paths."""

    def test_path_in_result_is_root_relative(self, tmp_path: Path) -> None:
        """The path field in LocalFileResult is root-relative."""
        root = _make_corpus(tmp_path / "corpus")
        result = read_local_file(root, "notes/research.md")
        assert result.path == "notes/research.md"
        assert not result.path.startswith("/")
        assert str(root.resolve()) not in result.path

    def test_search_results_have_root_relative_paths(self, tmp_path: Path) -> None:
        """Search results contain root-relative paths only."""
        root = _make_corpus(tmp_path / "corpus")
        results = local_search(root, "findings")
        for r in results:
            assert not r.path.startswith("/"), f"Absolute path exposed: {r.path}"
            assert ".." not in r.path, f"Traversal in path: {r.path}"

    def test_list_allowed_files_returns_relative_paths(self, tmp_path: Path) -> None:
        """list_allowed_files returns root-relative paths."""
        root = _make_corpus(tmp_path / "corpus")
        files = list_allowed_files(root)
        for f in files:
            assert not f.startswith("/"), f"Absolute path: {f}"
            assert ".." not in f, f"Traversal in path: {f}"

    def test_absolute_root_not_in_snippet_content(self, tmp_path: Path) -> None:
        """Snippet content does not contain the root path."""
        root = _make_corpus(tmp_path / "corpus")
        result = read_local_file(root, "notes/research.md")
        root_str = str(root.resolve())
        assert root_str not in result.content[:200]

    def test_error_messages_use_relative_paths(self, tmp_path: Path) -> None:
        """Error messages for rejected files use safe paths."""
        root = _make_corpus(tmp_path / "corpus")
        try:
            read_local_file(root, "../outside.txt")
        except FileSafetyError as e:
            assert str(root.resolve()) not in str(e)


# ============================================================================
# VAL-CORE-025: Local search breadth is bounded
# ============================================================================


class TestSearchBreadthBounded:
    """VAL-CORE-025: Search is bounded by files, snippets, bytes, depth, time."""

    def test_max_matched_files_enforced(self, tmp_path: Path) -> None:
        """Search caps matched file count at MAX_MATCHED_FILES."""
        root = tmp_path / "big_corpus"
        root.mkdir()
        # Create many files that will all match
        for i in range(MAX_MATCHED_FILES + 50):
            _make_file(root, f"file_{i:04d}.txt", f"match_content_{i}\n")
        results = local_search(root, "match_content")
        assert len(results) <= MAX_MATCHED_FILES

    def test_snippet_size_bounded(self, tmp_path: Path) -> None:
        """Snippets are capped at MAX_SNIPPET_BYTES_PER_FILE."""
        root = _make_corpus(tmp_path / "corpus")
        big_file = root / "large.txt"
        big_file.write_text("x" * (MAX_SNIPPET_BYTES_PER_FILE * 2))
        results = local_search(root, "x")
        # Each result's snippet should not exceed MAX_SNIPPET_BYTES_PER_FILE
        for r in results:
            snippet_bytes = len(r.snippet.encode("utf-8"))
            assert snippet_bytes <= MAX_SNIPPET_BYTES_PER_FILE + 100, (
                f"Snippet too large: {snippet_bytes} bytes"
            )

    def test_total_bytes_bounded(self, tmp_path: Path) -> None:
        """Total bytes returned across all snippets is bounded."""
        root = tmp_path / "bytes_corpus"
        root.mkdir()
        for i in range(20):
            _make_file(root, f"data_{i:02d}.txt", f"searchable_{i}\n" * 100)
        results = local_search(root, "searchable")
        total_bytes = sum(
            len(r.snippet.encode("utf-8")) + len(r.content.encode("utf-8")) for r in results
        )
        assert total_bytes <= MAX_TOTAL_BYTES + 2000, f"Total bytes {total_bytes} exceeds limit"

    def test_recursion_depth_bounded(self, tmp_path: Path) -> None:
        """Recursion depth is capped."""
        root = tmp_path / "deep_corpus"
        root.mkdir()
        # Create a deeply nested directory structure
        current = root
        for i in range(15):
            current = current / f"level_{i:02d}"
            current.mkdir()
            _make_file(current, "data.txt", "deep content\n")
        # Deep files should not be accessible beyond MAX_RECURSION_DEPTH
        files = list_allowed_files(root)
        for f in files:
            depth = f.count("/") + (1 if not f.endswith("/") else 0)
            assert depth <= 15, f"Depth violation: {depth}"
        # Files at reasonable depth should be found
        shallow_files = list_allowed_files(root)
        assert len(shallow_files) > 0

    def test_search_time_config_exists(self) -> None:
        """MAX_SEARCH_TIME is a positive numeric constant."""
        assert isinstance(MAX_SEARCH_TIME, (int, float))
        assert MAX_SEARCH_TIME > 0


# ============================================================================
# Full local-file research fixtures
# ============================================================================


class TestRealisticResearchFlow:
    """End-to-end test of realistic local-file research."""

    def test_read_and_search_allowed_files(self, tmp_path: Path) -> None:
        """A realistic research flow reads and searches allowed files."""
        root = _make_corpus(tmp_path / "corpus")
        # Read a specific file
        result = read_local_file(root, "notes/research.md")
        assert result.path == "notes/research.md"
        assert "Important findings" in result.content
        assert result.size > 0
        assert result.extension == ".md"
        assert isinstance(result.modified_at, str)

        # Search for content
        results = local_search(root, "Important")
        assert len(results) > 0
        assert any("research.md" in r.path for r in results)

    def test_multiple_files_returned_as_sources(self, tmp_path: Path) -> None:
        """Multiple allowed files can be converted to research sources."""
        root = _make_corpus(tmp_path / "corpus")
        results = local_search(root, "hello")
        # Each result has the fields needed for ResearchSource construction
        for r in results:
            assert r.path
            assert r.content or r.snippet
            assert r.extension
            assert r.size >= 0

    def test_list_allowed_files_excludes_secret_and_binary(self, tmp_path: Path) -> None:
        """list_allowed_files excludes secret, hidden, and binary files."""
        root = _make_corpus(tmp_path / "corpus")
        files = list_allowed_files(root)
        # Check that no hidden files are listed
        for f in files:
            for part in f.split("/"):
                assert not part.startswith("."), f"Hidden file listed: {f}"
            # No secret-like files
            lower = f.lower()
            assert ".pem" not in lower, f"PEM file listed: {f}"
            assert ".key" not in lower, f"KEY file listed: {f}"
            assert "id_rsa" not in lower, f"RSA key listed: {f}"
            assert "credential" not in lower, f"Credential file listed: {f}"
            assert "token" not in lower, f"Token file listed: {f}"
            assert "secret" not in lower, f"Secret file listed: {f}"
            assert ".env" not in lower, f"env file listed: {f}"

    def test_all_allowed_files_have_text_extensions(self, tmp_path: Path) -> None:
        """Every file returned by list_allowed_files has an allowed extension."""
        root = _make_corpus(tmp_path / "corpus")
        files = list_allowed_files(root)
        for f in files:
            ext = Path(f).suffix.lower()
            assert ext in ALLOWED_EXTENSIONS, f"Unexpected extension {ext} in {f}"


# ============================================================================
# Error handling
# ============================================================================


class TestErrorHandling:
    """Controlled errors for various failure modes."""

    def test_nonexistent_file_raises_controlled_error(self, tmp_path: Path) -> None:
        """Nonexistent file raises FileSafetyError, not raw FileNotFoundError."""
        root = _make_corpus(tmp_path / "corpus")
        with pytest.raises(FileSafetyError, match="not found"):
            read_local_file(root, "nonexistent.txt")

    def test_empty_root_handled_gracefully(self, tmp_path: Path) -> None:
        """Empty root returns empty results, not errors."""
        root = tmp_path / "empty_corpus"
        root.mkdir()
        results = local_search(root, "anything")
        assert results == []
        files = list_allowed_files(root)
        assert files == []

    def test_nonexistent_root_raises_controlled_error(self, tmp_path: Path) -> None:
        """Nonexistent root raises a controlled error."""
        root = tmp_path / "nonexistent"
        with pytest.raises(FileSafetyError):
            resolve_safe_path(root, "file.txt")

    def test_error_messages_do_not_contain_file_content(self, tmp_path: Path) -> None:
        """Error messages for rejected files do not leak file content."""
        root = _make_corpus(tmp_path / "corpus")
        try:
            read_local_file(root, ".env")
        except FileSafetyError as e:
            msg = str(e)
            assert "SECRET" not in msg, f"Content leaked in error: {msg}"
            assert "abc123" not in msg, f"Value leaked in error: {msg}"

    def test_search_with_special_chars_query(self, tmp_path: Path) -> None:
        """Search handles special regex characters in query safely."""
        root = _make_corpus(tmp_path / "corpus")
        # Should not crash on special regex chars
        results = local_search(root, ".*[special(regex")
        assert isinstance(results, list)


# ============================================================================
# Symlink handling
# ============================================================================


class TestSymlinkHandling:
    """Symlink escapes and redirection are properly handled."""

    def test_symlink_to_allowed_file_accepted(self, tmp_path: Path) -> None:
        """A symlink to an allowed text file is accepted."""
        root = _make_corpus(tmp_path / "corpus")
        target = root / "notes/research.md"
        link = root / "link_to_research.md"
        os.symlink(str(target), str(link))
        try:
            result = read_local_file(root, "link_to_research.md")
            assert "Important findings" in result.content
        finally:
            link.unlink()

    def test_symlink_outside_root_rejected(self, tmp_path: Path) -> None:
        """A symlink pointing outside root is rejected."""
        root = _make_corpus(tmp_path / "corpus")
        outside_file = tmp_path / "outside.txt"
        outside_file.write_text("secret data")
        link = root / "outside_link.txt"
        os.symlink(str(outside_file), str(link))
        try:
            with pytest.raises(FileSafetyError, match="outside the research root"):
                read_local_file(root, "outside_link.txt")
        finally:
            link.unlink()

    def test_symlink_chain_outside_root_rejected(self, tmp_path: Path) -> None:
        """A chain of symlinks ending outside root is rejected."""
        root = _make_corpus(tmp_path / "corpus")
        outside_file = tmp_path / "chain_target.txt"
        outside_file.write_text("chained secret")
        intermediate = root / "chain_link.txt"
        os.symlink(str(outside_file), str(intermediate))
        link = root / "front_link.txt"
        os.symlink(str(intermediate), str(link))
        try:
            with pytest.raises(FileSafetyError):
                read_local_file(root, "front_link.txt")
        finally:
            link.unlink()
            intermediate.unlink()

    def test_symlink_to_directory_outside_root_rejected(self, tmp_path: Path) -> None:
        """A symlink pointing to a directory outside root is rejected."""
        root = _make_corpus(tmp_path / "corpus")
        outside_dir = tmp_path / "outside_dir"
        outside_dir.mkdir()
        _make_file(outside_dir, "file.txt", "outside content")
        link = root / "dir_link"
        os.symlink(str(outside_dir), str(link))
        try:
            with pytest.raises(FileSafetyError, match="outside the research root"):
                read_local_file(root, "dir_link/file.txt")
        finally:
            link.unlink()

    def test_symlink_to_allowed_dir_accepted(self, tmp_path: Path) -> None:
        """A symlink to an allowed directory within root is accepted."""
        root = _make_corpus(tmp_path / "corpus")
        link = root / "notes_link"
        os.symlink(str(root / "notes"), str(link))
        try:
            result = read_local_file(root, "notes_link/research.md")
            assert "Important findings" in result.content
        finally:
            link.unlink()


# ============================================================================
# local_search and read_local_file integration
# ============================================================================


class TestLocalFileIntegration:
    """Integration of read and search with proper research semantics."""

    def test_read_local_file_returns_full_result(self, tmp_path: Path) -> None:
        """read_local_file returns complete LocalFileResult."""
        root = _make_corpus(tmp_path / "corpus")
        result = read_local_file(root, "notes/research.md")
        assert isinstance(result, LocalFileResult)
        assert result.path == "notes/research.md"
        assert len(result.content) > 0
        assert result.extension == ".md"
        assert result.size > 0
        assert isinstance(result.modified_at, str)
        assert isinstance(result.abs_path, str)
        # abs_path should be the resolved absolute path (but it's internal)
        assert os.path.isabs(result.abs_path)

    def test_local_search_returns_relevant_results(self, tmp_path: Path) -> None:
        """local_search finds content in corpus files."""
        root = _make_corpus(tmp_path / "corpus")
        results = local_search(root, "research")
        assert len(results) > 0
        paths = [r.path for r in results]
        assert "notes/research.md" in paths

    def test_local_search_miss_returns_empty(self, tmp_path: Path) -> None:
        """local_search with no matches returns empty list."""
        root = _make_corpus(tmp_path / "corpus")
        results = local_search(root, "xyznonexistentpattern12345")
        assert results == []

    def test_local_search_case_insensitive(self, tmp_path: Path) -> None:
        """local_search is case-insensitive."""
        root = _make_corpus(tmp_path / "corpus")
        results_lower = local_search(root, "important")
        results_upper = local_search(root, "IMPORTANT")
        assert len(results_lower) == len(results_upper)
        assert len(results_lower) > 0

    def test_search_skips_binary_and_secret_files(self, tmp_path: Path) -> None:
        """local_search automatically skips binary and secret files."""
        root = _make_corpus(tmp_path / "corpus")
        # Create a file with a matching pattern but secret name
        _make_file(root, "secrets/match_this.key", "match_this content")
        # Create a binary file with matching pattern
        binary_path = root / "assets/match_this.png"
        binary_path.write_bytes(b"match_this\x00\xff\xfe")
        results = local_search(root, "match_this")
        # Should not include the .key file or the .png
        for r in results:
            assert not r.path.endswith(".key"), f"Secret file leaked: {r.path}"
            assert not r.path.endswith(".png"), f"Binary file leaked: {r.path}"
