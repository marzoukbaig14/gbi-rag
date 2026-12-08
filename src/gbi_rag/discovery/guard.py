"""Refuse to run if the repo or any data folder resolves into cloud-synced storage.

On the team's Macs ~/Desktop and ~/Documents are symlinked into OneDrive. NDA files
must never be read from or written there, so every path is checked after resolving
symlinks, not just by its spelling.
"""

from pathlib import Path

FORBIDDEN = ("onedrive", "cloudstorage")


class UnsafePathError(RuntimeError):
    """A path resolves into cloud-synced storage or outside the repo."""


def check_paths(root: Path, dirs: dict[str, Path]) -> Path:
    """Abort unless the repo and every folder resolve to safe local paths inside the repo.

    Args:
        root: The repo root.
        dirs: Named input/output folders. They need not exist yet.

    Returns:
        The resolved repo root.

    Raises:
        UnsafePathError: if any resolved path contains a FORBIDDEN marker, or a folder
            resolves outside the repo.
    """
    real_root = root.resolve()
    for name, path in {"repo": root, **dirs}.items():
        real = path.resolve()
        bad = [m for m in FORBIDDEN if m in str(real).lower()]
        if bad:
            raise UnsafePathError(
                f"Refusing to run: {name} path {path} resolves to {real}, which is in "
                f"cloud-synced storage ({bad[0]}). Move the repo to a local folder such as ~/code."
            )
        if name != "repo" and not real.is_relative_to(real_root):
            raise UnsafePathError(
                f"Refusing to run: {name} path {path} resolves to {real}, outside the repo {real_root}."
            )
    return real_root


def assert_inside(path: Path, parent: Path) -> None:
    """Raise unless path resolves inside parent. Used before deleting or overwriting."""
    if not path.resolve().is_relative_to(parent.resolve()):
        raise UnsafePathError(f"Refusing to touch {path}: it is outside {parent}.")
