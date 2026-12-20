"""Model selection must not consume values belonging to server options."""

import sys
from types import ModuleType
from unittest.mock import Mock

import pytest

from whisperlivekit import cli


@pytest.fixture
def run_mocks(monkeypatch):
    server = ModuleType("whisperlivekit.basic_server")
    server.main = Mock()
    monkeypatch.setitem(sys.modules, server.__name__, server)
    monkeypatch.setattr(sys, "argv", ["wlk"])
    scan = Mock(return_value={})
    pull = Mock(return_value=0)
    monkeypatch.setattr(cli, "_scan_downloaded_models", scan)
    monkeypatch.setattr(cli, "cmd_pull", pull)
    return server.main, scan, pull


@pytest.mark.parametrize("args", [["--lan", "fr"], ["--port", "9000"], []])
def test_run_without_model_preserves_server_args(args, run_mocks):
    serve, scan, pull = run_mocks

    cli.cmd_run(args)

    assert sys.argv == ["wlk", *args]
    serve.assert_called_once_with()
    scan.assert_not_called()
    pull.assert_not_called()


def test_run_model_first_resolves_model_and_preserves_server_args(run_mocks):
    serve, scan, pull = run_mocks

    cli.cmd_run(["voxtral", "--lan", "fr", "--port", "9000"])

    assert sys.argv == ["wlk", "--backend", "voxtral", "--lan", "fr", "--port", "9000"]
    serve.assert_called_once_with()
    scan.assert_called_once_with()
    pull.assert_called_once_with("voxtral")


def test_run_help_exits_without_starting_server(run_mocks, capsys):
    serve, scan, pull = run_mocks

    with pytest.raises(SystemExit) as exc_info:
        cli.cmd_run(["--help"])

    assert exc_info.value.code == 0
    assert "wlk run" in capsys.readouterr().out
    serve.assert_not_called()
    scan.assert_not_called()
    pull.assert_not_called()
