"""OMNI-0478. Real inotify watches track absent paths, nested receipts and replacement."""

import asyncio
import errno
from pathlib import Path
from types import SimpleNamespace

import pytest

from omnitensor.file_events import StorageFileEvents


@pytest.mark.asyncio
async def test_filesystem_events_follow_only_grants_and_the_artifact_tree(tmp_path):
    grant = tmp_path / "policy" / "grants.json"
    artifacts = tmp_path / "models"
    source = StorageFileEvents(grant, artifacts)
    source.arm()

    async def observe(change):
        pending = asyncio.create_task(source.wait_for_change())
        await asyncio.sleep(0)
        change()
        await asyncio.wait_for(pending, 2)

    try:
        pending = asyncio.create_task(source.wait_for_change())
        (tmp_path / "unrelated").touch()
        await asyncio.sleep(0.01)
        assert not pending.done()
        grant.parent.mkdir()
        await asyncio.wait_for(pending, 2)
        await observe(lambda: grant.write_text("granted"))
        await observe(lambda: (artifacts / "model" / "v1").mkdir(parents=True))
        receipt = artifacts / "model" / "v1" / "receipt"
        await observe(lambda: receipt.write_text("ready"))
        await observe(receipt.unlink)
        await observe(lambda: artifacts.rename(tmp_path / "withdrawn"))
        await observe(grant.unlink)
    finally:
        source.close()
        source.close()


@pytest.mark.asyncio
async def test_cancel_detaches_the_old_descriptor_before_rearm(tmp_path):
    source = StorageFileEvents(tmp_path / "grants", None)
    source.arm()
    try:
        pending = asyncio.create_task(source.wait_for_change())
        await asyncio.sleep(0)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        source.arm()
        (tmp_path / "grants").touch()
        await asyncio.wait_for(source.wait_for_change(), 1)
    finally:
        source.close()


def test_tree_watches_are_bound_to_open_directory_identities(tmp_path, monkeypatch):
    from inotify_simple import INotify

    tree = tmp_path / "artifacts"
    nested = tree / "model"
    nested.mkdir(parents=True)
    (tree / "external").symlink_to(tmp_path, target_is_directory=True)
    expected = {tree.stat().st_ino, nested.stat().st_ino}
    pinned = set()
    original = INotify.add_watch

    def observe(handle, path, mask):
        path = Path(path)
        if path.parent == Path("/proc/self/fd"):
            pinned.add(path.stat().st_ino)
        return original(handle, str(path), mask)

    monkeypatch.setattr(INotify, "add_watch", observe)
    source = StorageFileEvents(tmp_path / "grants", tree)
    try:
        source.arm()
        assert pinned == expected
    finally:
        source.close()


def test_failed_rearm_retains_previous_fd_and_closes_partial_handle(tmp_path):
    source = StorageFileEvents(tmp_path / "grants", tmp_path / "models")
    source.arm()
    try:
        prior_fd = source._handle.fileno()
        fd_dir = Path("/proc/self/fd")
        before = len(list(fd_dir.iterdir()))
        (tmp_path / "models").symlink_to(tmp_path, target_is_directory=True)
        with pytest.raises(OSError, match="symbolic link"):
            source.arm()
        assert len(list(fd_dir.iterdir())) == before
        assert source._handle.fileno() == prior_fd
    finally:
        source.close()


def test_directory_permission_errors_require_periodic_fallback(tmp_path, monkeypatch):
    from omnitensor import file_events

    def inaccessible(directory, *, onerror):
        onerror(FileNotFoundError())
        onerror(PermissionError(errno.EACCES, "inaccessible"))
        return ()

    monkeypatch.setattr(file_events.os, "fwalk", inaccessible)
    source = StorageFileEvents(tmp_path / "grants", tmp_path)
    with pytest.raises(PermissionError):
        source.arm()
    assert source._handle is None


def test_overflow_reconciles_every_watch_even_without_a_path(tmp_path):
    from inotify_simple import flags

    source = StorageFileEvents(tmp_path / "grants", None)
    source._handle = SimpleNamespace(
        read=lambda timeout: [SimpleNamespace(wd=-1, mask=flags.Q_OVERFLOW)]
    )
    assert source._changed()


def test_only_configured_files_ancestors_and_descendants_wake():
    from hypothesis import given
    from hypothesis import strategies as st

    source = StorageFileEvents(Path("/local/policy/grants"), Path("/local/models"))

    @given(st.lists(st.sampled_from(["local", "policy", "grants", "models", "other"]), max_size=6))
    def check(parts):
        path = Path("/").joinpath(*parts)
        tree = tuple(parts[:2]) == ("local", "models")
        expected = tree or tuple(parts) in {
            (),
            ("local",),
            ("local", "policy"),
            ("local", "policy", "grants"),
        }
        assert source._relevant(path) is expected

    check()
