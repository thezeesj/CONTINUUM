import subprocess
from unittest.mock import MagicMock, patch

import pytest

from continuum.adapters.container import ContainerAdapter
from tests.test_environment_adapters import _storage


def test_container_adapter_init():
    storage = _storage()
    adapter = ContainerAdapter(storage, "alpine:latest")
    assert adapter.storage == storage
    assert adapter.image == "alpine:latest"


def test_container_adapter_forwards_engine() -> None:
    storage = _storage()
    engine = object()

    adapter = ContainerAdapter(storage, "alpine:latest", engine=engine)

    assert adapter.engine is engine


def test_available_when_docker_present():
    with patch("continuum.adapters.container.shutil.which", return_value="/usr/bin/docker"):
        assert ContainerAdapter.available() is True


def test_available_when_docker_missing():
    with patch("continuum.adapters.container.shutil.which", return_value=None):
        assert ContainerAdapter.available() is False


def test_run_in_container_refuses_when_docker_is_missing() -> None:
    adapter = ContainerAdapter(_storage(), "alpine:latest")

    with (
        patch("continuum.adapters.container.shutil.which", return_value=None),
        patch("continuum.adapters.container.run_action") as run_action,
        pytest.raises(RuntimeError, match="docker is not available on PATH"),
    ):
        adapter.run_in_container("run_1", "echo hi")

    run_action.assert_not_called()


def test_run_in_container_happy_path():
    storage = _storage()
    adapter = ContainerAdapter(storage, "alpine:latest")

    mock_completed = MagicMock()
    mock_completed.returncode = 0
    mock_completed.stdout = "hello"
    mock_completed.stderr = ""

    with (
        patch("continuum.adapters.container.shutil.which", return_value="/usr/bin/docker"),
        patch("continuum.adapters.container.subprocess.run", return_value=mock_completed),
    ):
        result = adapter.run_in_container("run_1", "echo hi")
        assert result.status == "completed"
        assert result.output == "hello"
        assert result.error is None


def test_run_in_container_forwards_command_and_dependency_scope() -> None:
    adapter = ContainerAdapter(_storage(), "alpine:latest")
    completed = MagicMock(stdout="hello")

    with (
        patch("continuum.adapters.container.shutil.which", return_value="/usr/bin/docker"),
        patch("continuum.adapters.container.subprocess.run", return_value=completed) as run,
        patch(
            "continuum.adapters.container.run_action",
            side_effect=lambda _adapter, _run_id, _action, fn: fn(),
        ) as run_action,
    ):
        output = adapter.run_in_container("run_1", "echo hi", dep_scope="ext:docker-daemon")

    assert output == "hello"
    run.assert_called_once_with(
        ["docker", "run", "--rm", "alpine:latest", "sh", "-c", "echo hi"],
        capture_output=True,
        text=True,
        check=True,
    )
    action = run_action.call_args.args[2]
    assert action.dep_scope == "ext:docker-daemon"


def test_run_in_container_called_process_error():
    storage = _storage()
    adapter = ContainerAdapter(storage, "alpine:latest")

    cpe = subprocess.CalledProcessError(
        returncode=1,
        cmd="docker run ...",
        output="output",
        stderr="container failed",
    )

    with (
        patch("continuum.adapters.container.shutil.which", return_value="/usr/bin/docker"),
        patch("continuum.adapters.container.subprocess.run", side_effect=cpe),
    ):
        result = adapter.run_in_container("run_1", "exit 1")
        assert result.status == "failed"
        assert result.error is not None
