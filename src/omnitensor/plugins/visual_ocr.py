"""Request-scoped OCR search over caller-selected bytes already in the visual index."""

from __future__ import annotations

import hashlib
from collections.abc import Awaitable, Callable, Iterable
from contextlib import asynccontextmanager

from .extraction import LayoutBlock, PageContent
from .search import SearchError

VISUAL_OCR_PERMISSION = "read:visual-library-ocr"
ImageReader = Callable[[bytes], Awaitable[PageContent]]


class VisualTextIndex:
    """Hold only extracted line records until the caller leaves its query context."""

    def __init__(self, store, authorize: Callable[[], None]) -> None:
        self._store = store
        self._authorize = authorize
        self._lines: dict[str, tuple[LayoutBlock, ...]] = {}
        state = self._current()
        self._revision = state.revision
        self._admitted = {entry.digest: entry.entry_id for entry in state.entries}

    def _current(self):
        if self._store is None:
            raise SearchError("index-closed", "OCR search is closed")
        self._authorize()
        state = self._store.load()
        if state.stale:
            raise SearchError("index-stale", "the visual index needs rebuilding")
        return state

    def _verify(self) -> None:
        try:
            state = self._current()
            if state.revision != self._revision or not self._lines.keys() <= state.by_id().keys():
                raise SearchError("index-stale", "the visual index changed during OCR search")
        except Exception:  # noqa: BLE001 - discard private text on any failed authorization or read
            self.close()
            raise

    async def _add(self, encoded: bytes, read: ImageReader) -> None:
        self._authorize()
        if not isinstance(encoded, bytes) or not encoded:
            raise SearchError("image-invalid", "OCR requires non-empty selected image bytes")
        identity = self._admitted.get(hashlib.sha256(encoded).hexdigest())
        if identity is None:
            raise SearchError("entry-unknown", "selected image is absent from the visual index")
        if identity not in self._lines:
            page = await read(encoded)
            self._lines[identity] = tuple(page.blocks)

    async def _load_selected(self, images: Iterable[bytes], read: ImageReader) -> None:
        for encoded in images:
            await self._add(encoded, read)
        self._admitted.clear()
        self._verify()

    def find(self, phrase: str) -> tuple[tuple[str, LayoutBlock], ...]:
        """Match a case-sensitive substring within one recognized line."""
        self._verify()
        if not isinstance(phrase, str) or not phrase:
            raise SearchError("query-invalid", "OCR search requires a non-empty phrase")
        return tuple(
            (identity, block)
            for identity, lines in self._lines.items()
            for block in lines
            if phrase in block.text
        )

    def close(self) -> None:
        self._store = None
        self._authorize = None
        self._lines.clear()
        self._admitted.clear()


@asynccontextmanager
async def open_text_index(
    store, authorize: Callable[[], None], images: Iterable[bytes], read: ImageReader
):
    session = VisualTextIndex(store, authorize)
    try:
        await session._load_selected(images, read)
        del images, read
        yield session
    finally:
        session.close()
