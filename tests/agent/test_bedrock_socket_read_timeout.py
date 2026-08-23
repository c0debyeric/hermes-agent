"""The Bedrock boto3 client must not carry botocore's 60s default read timeout.

Bedrock's ``bedrock-runtime`` client was constructed with no
``botocore.config.Config``, so it inherited botocore's implicit ``read_timeout``
of **60s** plus the ``legacy`` retry mode. A reasoning model (Claude Opus) often
spends more than 60s generating before the first byte arrives, so the socket tore
the request down with ``ReadTimeoutError`` mid-generation — and because the legacy
retrier retries a timed-out request 4 more times *inside one call*, a single
agent-level attempt burned ~5x60s = ~310s before surfacing. All three agent
retries then hit the same wall and the turn died with no output.

This is the boto3 counterpart of the httpx-path fix in
``test_stream_read_timeout_floor.py`` (#43570): the socket budget must always be
looser than the stale-stream detector, which is the component that owns declaring
a stream dead (it scales to 300s and drives retry + diagnostics).

Unlike that test, these assert against the REAL client factory in
``agent/bedrock_adapter.py`` — the config is built in one place, so there is no
worker-thread indirection to mirror.
"""

import pytest

pytest.importorskip("botocore", reason="Bedrock provider requires boto3/botocore")

from agent import bedrock_adapter  # noqa: E402

# The stale-stream detector's documented ceiling for large contexts. The socket
# read timeout must never be tighter than this.
STALE_DETECTOR_CEILING = 300.0


def test_socket_read_timeout_clears_stale_detector_ceiling():
    """Default resolution must exceed the detector, not botocore's 60s."""
    resolved = bedrock_adapter._resolve_bedrock_socket_read_timeout()
    assert resolved >= STALE_DETECTOR_CEILING, (
        f"{resolved}s would let the socket fire before the stale detector"
    )
    # Guard the specific regression: botocore's implicit default.
    assert resolved != 60.0


def test_config_honors_provider_request_timeout(monkeypatch):
    """An explicit providers.bedrock timeout wins over the built-in default."""
    monkeypatch.setattr(
        "hermes_cli.timeouts.get_provider_request_timeout",
        lambda provider_id, model=None: 1234.0,
    )
    assert bedrock_adapter._resolve_bedrock_socket_read_timeout() == 1234.0


def test_unreadable_config_falls_back_instead_of_raising(monkeypatch):
    """A broken config must not make the Bedrock provider unusable."""
    def _boom(provider_id, model=None):
        raise RuntimeError("config.yaml is a smoking crater")

    monkeypatch.setattr("hermes_cli.timeouts.get_provider_request_timeout", _boom)
    assert bedrock_adapter._resolve_bedrock_socket_read_timeout() >= STALE_DETECTOR_CEILING


def test_client_config_pins_timeouts_and_disables_nested_retry():
    """The Config handed to boto3 carries the real values, normalized by botocore.

    ``total_max_attempts == 1`` is the load-bearing assertion: botocore rewrites
    ``retries={"max_attempts": N}`` into ``total_max_attempts = N + 1``, so
    asserting ``max_attempts`` would pass on a config that still permits a hidden
    retry and multiplies the timeout budget.
    """
    cfg = bedrock_adapter._bedrock_client_config()
    assert cfg.read_timeout >= STALE_DETECTOR_CEILING
    assert cfg.retries.get("total_max_attempts") == 1
    # Connect is a genuine network fault and stays fast — it is unrelated to how
    # long the model thinks.
    assert 0 < cfg.connect_timeout <= 30


def test_runtime_client_is_built_with_that_config(monkeypatch):
    """The factory must actually PASS the config — the original bug was omission."""
    captured = {}

    class _FakeBoto3:
        def client(self, service, **kwargs):
            captured["service"] = service
            captured["kwargs"] = kwargs
            return object()

    monkeypatch.setattr(bedrock_adapter, "_require_boto3", lambda: _FakeBoto3())
    bedrock_adapter.reset_client_cache()
    try:
        bedrock_adapter._get_bedrock_runtime_client("us-east-1")
    finally:
        bedrock_adapter.reset_client_cache()

    assert captured["service"] == "bedrock-runtime"
    cfg = captured["kwargs"].get("config")
    assert cfg is not None, "client built with no botocore Config — inherits the 60s default"
    assert cfg.read_timeout >= STALE_DETECTOR_CEILING
