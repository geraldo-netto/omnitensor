"""Linux change notifications for the grant file and installed artifact tree."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path


def _nearest_directory(path: Path) -> Path:
    while not path.is_dir() and path != path.parent:
        path = path.parent
    return path


def _raise_walk_error(error):
    if not isinstance(error, FileNotFoundError):
        raise error


class StorageFileEvents:
    """One event-loop-owned inotify descriptor, released when the subscriber stops."""

    def __init__(self, grant_file: Path, artifact_root: Path | None):
        self._file = Path(grant_file).expanduser().absolute()
        self._tree = Path(artifact_root).expanduser().absolute() if artifact_root else None
        self._handle = None
        self._directories: dict[int, Path] = {}

    def arm(self) -> None:
        from inotify_simple import INotify, flags  # noqa: PLC0415 - Linux adapter

        mask = (
            flags.CLOSE_WRITE
            | flags.ATTRIB
            | flags.CREATE
            | flags.DELETE
            | flags.MOVED_FROM
            | flags.MOVED_TO
            | flags.DELETE_SELF
            | flags.MOVE_SELF
            | flags.ONLYDIR
        )
        handle = INotify(nonblocking=True)
        watches = {}
        try:

            def watch(directory, descriptor_path=None):
                watches[handle.add_watch(descriptor_path or directory, mask)] = directory

            watch(_nearest_directory(self._file.parent))
            if self._tree is not None:
                watch(_nearest_directory(self._tree.parent))
                self._watch_tree(watch)
        except BaseException:
            handle.close()
            raise
        self.close()
        self._handle, self._directories = handle, watches

    def _watch_tree(self, watch):
        if not self._tree.is_dir():
            return
        if self._tree.is_symlink():
            raise OSError("the artifact root is a symbolic link")
        # fwalk opens children relative to their parent and rejects symlinks.
        # Pin inotify to that open inode even if its pathname changes mid-walk.
        for directory, _, _, fd in os.fwalk(self._tree, onerror=_raise_walk_error):
            watch(Path(directory), f"/proc/self/fd/{fd}")

    def close(self):
        if self._handle is not None:
            self._handle.close()
        self._handle = None
        self._directories.clear()

    def _relevant(self, path):
        if path == self._file or path in self._file.parents:
            return True
        tree = self._tree
        return tree is not None and (path.is_relative_to(tree) or path in tree.parents)

    def _changed(self):
        from inotify_simple import flags  # noqa: PLC0415

        for event in self._handle.read(timeout=0):
            if event.mask & flags.Q_OVERFLOW:
                return True
            directory = self._directories.get(event.wd)
            if directory is not None and self._relevant(directory / event.name):
                return True
        return False

    async def wait_for_change(self):
        """Re-arm before reconciliation so changes during re-enumeration are retained."""
        loop = asyncio.get_running_loop()
        while True:
            ready = asyncio.Event()
            fd = self._handle.fileno()
            loop.add_reader(fd, ready.set)
            try:
                await ready.wait()
            finally:
                loop.remove_reader(fd)
            if self._changed():
                self.arm()
                return
