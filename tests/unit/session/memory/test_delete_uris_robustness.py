# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Unit tests for robust delete_uris handling in ExtractLoop.resolve_operations.

No RAGFS, server, or LLM initialisation required.
"""

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import List, Optional
from unittest.mock import AsyncMock, Mock

import pytest

from openviking.session.memory.dataclass import MemoryFile
from openviking.session.memory.extract_loop import ExtractLoop


@dataclass
class _FakeOps:
    """Minimal serializable operations object (PydanticEncoder handles dataclasses via asdict)."""

    delete_uris: List[str] = field(default_factory=list)
    links: Optional[list] = None


def _make_loop(read_file_contents: dict, read_file_side_effect=None) -> ExtractLoop:
    """Build a minimal ExtractLoop suitable for resolve_operations delete_uris tests."""
    context_provider = Mock()
    context_provider.get_memory_schemas.return_value = []
    context_provider.read_file_contents = read_file_contents

    if read_file_side_effect is not None:
        context_provider.read_file = AsyncMock(side_effect=read_file_side_effect)
    else:
        context_provider.read_file = AsyncMock(return_value=None)

    isolation_handler = Mock()
    isolation_handler.get_read_scope.return_value = None

    loop = ExtractLoop(
        vlm=Mock(model="test-model"),
        viking_fs=Mock(),
        context_provider=context_provider,
        isolation_handler=isolation_handler,
    )
    loop._extract_context = SimpleNamespace(page_id_map=SimpleNamespace(resolve=lambda _: None))
    return loop


def _ops(delete_uris):
    return _FakeOps(delete_uris=delete_uris)


class TestDeleteUrisRobustness:
    @pytest.mark.asyncio
    async def test_already_read_target_is_appended(self):
        """A URI already in read_file_contents is appended without calling read_file."""
        uri = "viking://user/alice/memories/prefs/old.md"
        existing = MemoryFile(uri=uri, content="data", memory_type="prefs")
        loop = _make_loop(read_file_contents={uri: existing})

        resolved, _ = await loop.resolve_operations(_ops([uri]))

        assert resolved.delete_file_contents == [existing]
        loop.context_provider.read_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_missing_target_is_read_and_appended(self):
        """A URI absent from read_file_contents triggers read_file, which populates it."""
        uri = "viking://user/alice/memories/prefs/missing.md"
        fetched = MemoryFile(uri=uri, content="fetched data", memory_type="prefs")
        read_file_contents: dict = {}

        def _side_effect(u):
            # Simulate read_file populating read_file_contents as the real provider does.
            read_file_contents[u] = fetched

        loop = _make_loop(
            read_file_contents=read_file_contents,
            read_file_side_effect=_side_effect,
        )

        resolved, _ = await loop.resolve_operations(_ops([uri]))

        loop.context_provider.read_file.assert_awaited_once_with(uri)
        assert resolved.delete_file_contents == [fetched]

    @pytest.mark.asyncio
    async def test_read_file_raises_skips_without_crash(self):
        """If read_file raises, the URI is skipped and no exception propagates."""
        uri = "viking://user/alice/memories/prefs/gone.md"

        loop = _make_loop(
            read_file_contents={},
            read_file_side_effect=RuntimeError("storage error"),
        )

        resolved, _ = await loop.resolve_operations(_ops([uri]))

        loop.context_provider.read_file.assert_awaited_once_with(uri)
        assert resolved.delete_file_contents == []

    @pytest.mark.asyncio
    async def test_read_file_returns_none_skips_without_crash(self):
        """If read_file returns None and read_file_contents stays empty, URI is skipped."""
        uri = "viking://user/alice/memories/prefs/notfound.md"
        loop = _make_loop(read_file_contents={}, read_file_side_effect=None)

        resolved, _ = await loop.resolve_operations(_ops([uri]))

        loop.context_provider.read_file.assert_awaited_once_with(uri)
        assert resolved.delete_file_contents == []

    @pytest.mark.asyncio
    async def test_empty_string_uri_skipped(self):
        """Blank / whitespace-only URIs are skipped without touching read_file."""
        loop = _make_loop(read_file_contents={})

        resolved, _ = await loop.resolve_operations(_ops(["", "   "]))

        loop.context_provider.read_file.assert_not_called()
        assert resolved.delete_file_contents == []

    @pytest.mark.asyncio
    async def test_mixed_known_and_unknown_uris(self):
        """Already-read URIs are included; unknown URIs that fail read are skipped."""
        known_uri = "viking://user/alice/memories/prefs/known.md"
        unknown_uri = "viking://user/alice/memories/prefs/unknown.md"
        known_file = MemoryFile(uri=known_uri, content="known", memory_type="prefs")
        read_file_contents = {known_uri: known_file}

        loop = _make_loop(
            read_file_contents=read_file_contents,
            read_file_side_effect=None,  # read_file returns None, nothing added
        )

        resolved, _ = await loop.resolve_operations(_ops([known_uri, unknown_uri]))

        assert resolved.delete_file_contents == [known_file]
        loop.context_provider.read_file.assert_awaited_once_with(unknown_uri)
