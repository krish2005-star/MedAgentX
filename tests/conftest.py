import socket
from collections.abc import Callable

import pytest

_ALLOW_NETWORK = pytest.StashKey[Callable[[bool], None]]()
_BLOCKED_NETWORK = pytest.StashKey[list[str]]()


def pytest_addoption(parser):
    parser.addoption("--run-live", action="store_true", help="Enable live Gemini smoke tests.")


def pytest_collection_modifyitems(config, items):
    for item in items:
        if item.get_closest_marker("live"):
            if not config.getoption("--run-live"):
                item.add_marker(pytest.mark.skip(reason="Live Gemini requires --run-live."))
        elif not item.get_closest_marker("integration"):
            item.add_marker(pytest.mark.unit)


def pytest_sessionstart(session):
    guard = pytest.MonkeyPatch()
    connect = socket.socket.connect
    connect_ex = socket.socket.connect_ex
    sendto = socket.socket.sendto
    getaddrinfo = socket.getaddrinfo
    network_allowed = False
    blocked = []
    session.config.stash[_BLOCKED_NETWORK] = blocked

    def deny_network(function):
        def guarded(sock, *args, **kwargs):
            if not network_allowed and sock.family in (socket.AF_INET, socket.AF_INET6):
                blocked.append(function.__name__)
                raise AssertionError("IP connections are disabled in offline tests.")
            return function(sock, *args, **kwargs)

        return guarded

    def guarded_getaddrinfo(*args, **kwargs):
        if not network_allowed:
            blocked.append("getaddrinfo")
            raise AssertionError("DNS is disabled in offline tests.")
        return getaddrinfo(*args, **kwargs)

    guard.setattr(socket.socket, "connect", deny_network(connect))
    guard.setattr(socket.socket, "connect_ex", deny_network(connect_ex))
    guard.setattr(socket.socket, "sendto", deny_network(sendto))
    guard.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
    session.config.add_cleanup(guard.undo)

    def permit_network(allowed):
        nonlocal network_allowed
        network_allowed = allowed

    session.config.stash[_ALLOW_NETWORK] = permit_network


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item):
    if item.get_closest_marker("live") and item.config.getoption("--run-live"):
        permit_network = item.config.stash[_ALLOW_NETWORK]
        permit_network(True)
        try:
            return (yield)
        finally:
            permit_network(False)
    return (yield)


def pytest_sessionfinish(session, exitstatus):
    blocked = session.config.stash.get(_BLOCKED_NETWORK, [])
    if blocked:
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter:
            reporter.write_line(f"Offline network guard blocked {len(blocked)} unexpected call(s).")
        if exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
