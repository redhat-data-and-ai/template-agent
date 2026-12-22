"""Unit tests for the in-process Temporal Worker."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import deep_agent.temporal.worker as worker_mod


@pytest.fixture(autouse=True)
def _reset_worker():
    worker_mod._worker_task = None
    yield
    worker_mod._worker_task = None


class TestStartWorker:
    def test_disabled_when_no_host(self, monkeypatch):
        monkeypatch.delenv("TEMPORAL_HOST", raising=False)
        monkeypatch.delenv("TEMPORAL_ADDRESS", raising=False)
        with patch.object(worker_mod, "asyncio") as mock_asyncio:
            worker_mod.start_worker()
            mock_asyncio.create_task.assert_not_called()

    def test_creates_task_when_host_set(self, monkeypatch):
        monkeypatch.setenv("TEMPORAL_HOST", "localhost:7233")
        monkeypatch.setenv("FEATURE_ENABLE_TEMPORAL_SUPPORT", "true")
        mock_task = MagicMock()
        mock_task.done.return_value = False
        with patch.object(worker_mod, "asyncio") as mock_asyncio:
            mock_asyncio.create_task.return_value = mock_task
            worker_mod.start_worker()
            mock_asyncio.create_task.assert_called_once()

    def test_does_not_duplicate(self, monkeypatch):
        monkeypatch.setenv("TEMPORAL_HOST", "localhost:7233")
        monkeypatch.setenv("FEATURE_ENABLE_TEMPORAL_SUPPORT", "true")
        mock_task = MagicMock()
        mock_task.done.return_value = False
        monkeypatch.setattr(worker_mod, "_worker_task", mock_task)
        with patch.object(worker_mod, "asyncio") as mock_asyncio:
            worker_mod.start_worker()
            mock_asyncio.create_task.assert_not_called()

    def test_restarts_if_done(self, monkeypatch):
        monkeypatch.setenv("TEMPORAL_HOST", "localhost:7233")
        monkeypatch.setenv("FEATURE_ENABLE_TEMPORAL_SUPPORT", "true")
        old_task = MagicMock()
        old_task.done.return_value = True
        monkeypatch.setattr(worker_mod, "_worker_task", old_task)
        new_task = MagicMock()
        new_task.done.return_value = False
        with patch.object(worker_mod, "asyncio") as mock_asyncio:
            mock_asyncio.create_task.return_value = new_task
            worker_mod.start_worker()
            mock_asyncio.create_task.assert_called_once()


class TestStopWorker:
    async def test_cancels_running_task(self, monkeypatch):
        async def fake_work():
            await asyncio.sleep(3600)

        task = asyncio.get_event_loop().create_task(fake_work())
        monkeypatch.setattr(worker_mod, "_worker_task", task)

        await worker_mod.stop_worker()
        assert worker_mod._worker_task is None
        assert task.cancelled()

    async def test_noop_when_no_task(self):
        await worker_mod.stop_worker()
        assert worker_mod._worker_task is None

    async def test_noop_when_task_done(self, monkeypatch):
        mock_task = MagicMock()
        mock_task.done.return_value = True
        monkeypatch.setattr(worker_mod, "_worker_task", mock_task)

        await worker_mod.stop_worker()
        assert worker_mod._worker_task is None


class TestRunWorker:
    async def test_gives_up_after_max_retries(self, monkeypatch):
        monkeypatch.setenv("TEMPORAL_HOST", "localhost:7233")
        monkeypatch.setenv("FEATURE_ENABLE_TEMPORAL_SUPPORT", "true")
        monkeypatch.setattr(worker_mod, "_MAX_RETRIES", 2)
        monkeypatch.setattr(worker_mod, "_INITIAL_BACKOFF_S", 0)

        mock_client = AsyncMock(side_effect=ConnectionError("refused"))
        with (
            patch(
                "deep_agent.temporal.worker.get_temporal_client",
                mock_client,
            ),
            patch("deep_agent.temporal.worker.asyncio.sleep", new_callable=AsyncMock),
        ):
            await worker_mod._run_worker()

        assert mock_client.await_count == 2

    async def test_cancelled_error_exits_cleanly(self, monkeypatch):
        monkeypatch.setenv("TEMPORAL_HOST", "localhost:7233")
        monkeypatch.setenv("FEATURE_ENABLE_TEMPORAL_SUPPORT", "true")

        with patch(
            "deep_agent.temporal.worker.get_temporal_client",
            new_callable=AsyncMock,
            side_effect=asyncio.CancelledError,
        ):
            with pytest.raises(asyncio.CancelledError):
                await worker_mod._run_worker()

    async def test_token_refresh_failure_keeps_worker_running(self, monkeypatch):
        monkeypatch.setenv("TEMPORAL_HOST", "localhost:7233")
        # Initial connect works, the refresh fails once, then shutdown.
        worker = MagicMock()
        worker.__aenter__ = AsyncMock(return_value=worker)
        worker.__aexit__ = AsyncMock(return_value=False)
        exited_before_call: list[bool] = []
        results = iter([MagicMock(), ConnectionError("dns"), None])

        async def get_client():
            exited_before_call.append(worker.__aexit__.await_count > 0)
            result = next(results)
            if isinstance(result, Exception):
                raise result
            return result

        client = AsyncMock(side_effect=get_client)
        sleep = AsyncMock(side_effect=[None, None, asyncio.CancelledError])
        worker_cls = MagicMock(return_value=worker)
        with (
            patch.object(worker_mod, "agent_task_queue", return_value="q"),
            patch.object(worker_mod, "get_temporal_client", client),
            patch.object(worker_mod, "Worker", worker_cls),
            patch("deep_agent.temporal.worker.asyncio.sleep", sleep),
        ):
            with pytest.raises(asyncio.CancelledError):
                await worker_mod._run_worker()
        # One Worker for the whole time: the failed refresh did not restart it.
        assert worker_cls.call_count == 1
        assert client.await_count == 3
        # The refresh after the failure ran inside the same live Worker.
        assert exited_before_call == [False, False, False]
        # After the failure it retried after 15s, not the full 240s.
        assert [c.args[0] for c in sleep.await_args_list] == [240, 15, 240]

    async def test_polls_only_this_agents_task_queue(self, monkeypatch):
        monkeypatch.setenv("TEMPORAL_HOST", "localhost:7233")
        worker_cls = MagicMock(side_effect=asyncio.CancelledError)
        with (
            patch.object(worker_mod, "agent_task_queue", return_value="q:acme:sales"),
            patch.object(worker_mod, "get_temporal_client", AsyncMock()),
            patch.object(worker_mod, "Worker", worker_cls),
        ):
            with pytest.raises(asyncio.CancelledError):
                await worker_mod._run_worker()
        assert worker_cls.call_args.kwargs["task_queue"] == "q:acme:sales"

    async def test_does_not_start_when_scheduling_disabled(self, monkeypatch):
        from deep_agent.temporal.identity.errors import SchedulingDisabled

        monkeypatch.setenv("TEMPORAL_HOST", "localhost:7233")
        client = AsyncMock()
        with (
            patch.object(
                worker_mod, "agent_task_queue", side_effect=SchedulingDisabled("bad")
            ),
            patch.object(worker_mod, "get_temporal_client", client),
        ):
            await worker_mod._run_worker()
        client.assert_not_awaited()


class TestLocalVaultWarning:
    @pytest.mark.parametrize(
        ("backend", "warned"), [("local", True), ("hashicorp", False)]
    )
    def test_warns_only_for_local_vault(self, backend, warned):
        container = MagicMock()
        container.settings.vault_backend = backend
        with (
            patch.object(worker_mod, "identity", container),
            patch.object(worker_mod, "logger") as log,
        ):
            worker_mod._warn_if_local_vault()
        assert log.warning.called is warned
