"""The measurement of ``evals.perf.connection`` compares what it says it compares."""

from evals.perf import connection


def test_a_new_connection_per_call_is_measured_against_one_kept_open():
    r = connection.measure(100, 3)
    assert (r["new_connections_per_call"], r["kept_connections"]) == (1, 1)
    # One request is one round trip; a new connection adds the TLS handshake's. Wide, so that a busy machine passes.
    assert r["kept_ms"] >= 100 and r["new_ms"] - r["kept_ms"] >= 50, r
