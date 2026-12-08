"""Unzip everything in data/incoming/ into data/extracted/, including nested zips.

Each top-level zip X.zip is extracted to extracted/X/. A nested zip a/Y.zip inside it
is extracted in place to extracted/X/a/Y/ (the inner .zip itself is not kept). Loose
non-zip files in incoming/ are copied to extracted/_loose/.

Every extracted file belongs to a "bundle": the innermost zip it came from, as a path
relative to extracted/. Dedup uses bundle size to prefer copies from the combined zip.
"""

import hashlib
import io
import json
import logging
import os
import shutil
import time
import zipfile
from pathlib import Path, PurePosixPath

from gbi_rag.discovery.guard import assert_inside

log = logging.getLogger(__name__)

JUNK_DIRS = {"__MACOSX"}
JUNK_NAMES = {".DS_Store", "Thumbs.db", "desktop.ini"}
MAX_DEPTH = 5
MAX_TOTAL_BYTES = 2 * 1024**3  # stop zip bombs: 2 GB uncompressed per top-level zip
STATE_FILE = ".unpack-state.json"
LOOSE_DIR = "_loose"


def is_junk(member: str) -> bool:
    """True for OS clutter: __MACOSX/, .DS_Store, Thumbs.db, and AppleDouble ._ files."""
    parts = PurePosixPath(member).parts
    name = parts[-1] if parts else ""
    return any(p in JUNK_DIRS for p in parts) or name in JUNK_NAMES or name.startswith("._")


def safe_member_path(member: str) -> PurePosixPath:
    """Member name as a relative path, refusing absolute paths and '..' (zip slip)."""
    p = PurePosixPath(member.replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts or (p.parts and ":" in p.parts[0]):
        raise ValueError(f"unsafe path in zip: {member!r}")
    return p


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _extract_zip(zf: zipfile.ZipFile, dest: Path, root: Path, files: dict, depth: int, budget: list) -> None:
    bundle = dest.relative_to(root).as_posix()
    for info in zf.infolist():
        if info.is_dir() or is_junk(info.filename):
            continue
        try:
            rel = safe_member_path(info.filename)
        except ValueError as e:
            log.warning("skipped %s in %s: %s", info.filename, bundle, e)
            continue
        budget[0] -= info.file_size
        if budget[0] < 0:
            raise RuntimeError(f"{bundle}: uncompressed size exceeds {MAX_TOTAL_BYTES} bytes, aborting")
        data = zf.read(info)
        if rel.suffix.lower() == ".zip" and depth < MAX_DEPTH:
            inner_dest = dest.joinpath(*rel.parent.parts, rel.stem)
            try:
                with zipfile.ZipFile(io.BytesIO(data)) as inner:
                    _extract_zip(inner, inner_dest, root, files, depth + 1, budget)
                continue
            except zipfile.BadZipFile:
                log.warning("%s/%s looks like a zip but isn't; kept as a file", bundle, rel)
        out = dest.joinpath(*rel.parts)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        mtime = time.mktime(info.date_time + (0, 0, -1))
        os.utime(out, (mtime, mtime))
        files[out.relative_to(root).as_posix()] = bundle


def extract_all(incoming: Path, extracted: Path) -> dict[str, str]:
    """Extract every zip in incoming into extracted, skipping zips already extracted.

    Args:
        incoming: Folder with the zips (and possibly loose files). Never modified.
        extracted: Output folder.

    Returns:
        {path relative to extracted: bundle} for every extracted file.
    """
    extracted.mkdir(parents=True, exist_ok=True)
    state_path = extracted / STATE_FILE
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    new_state = {}
    for src in sorted(p for p in incoming.iterdir() if p.is_file() and not is_junk(p.name)):
        digest = sha256_file(src)
        if src.suffix.lower() != ".zip":
            dest = extracted / LOOSE_DIR / src.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            new_state[src.name] = {"sha256": digest, "files": {dest.relative_to(extracted).as_posix(): LOOSE_DIR}}
            continue
        dest = extracted / src.stem
        prev = state.get(src.name)
        if prev and prev["sha256"] == digest and dest.exists():
            log.info("unchanged, not re-extracted: %s", src.name)
            new_state[src.name] = prev
            continue
        if dest.exists():
            assert_inside(dest, extracted)
            shutil.rmtree(dest)
        files: dict[str, str] = {}
        with zipfile.ZipFile(src) as zf:
            _extract_zip(zf, dest, extracted, files, 0, [MAX_TOTAL_BYTES])
        log.info("extracted %s: %d files", src.name, len(files))
        new_state[src.name] = {"sha256": digest, "files": files}
    state_path.write_text(json.dumps(new_state, indent=1))
    return {path: bundle for entry in new_state.values() for path, bundle in entry["files"].items()}
