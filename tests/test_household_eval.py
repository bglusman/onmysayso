"""Privacy boundaries for the local simulated-user model."""

import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from evals.household.run import model_wording


def test_model_does_not_follow_redirects(monkeypatch):
    class Redirect(BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1:1/elsewhere")
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Redirect)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("TEST_MODEL_KEY", "synthetic-test-key")
    try:
        with pytest.raises(urllib.error.HTTPError) as exc:
            model_wording(f"http://127.0.0.1:{server.server_port}/v1", "test", "ask the time", "TEST_MODEL_KEY")
        assert exc.value.code == 302
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.mark.parametrize("url", ["https://example.org/v1", "file://localhost/etc/passwd", "http://a@localhost/v1"])
def test_model_rejects_nonlocal_or_credentialed_urls(url):
    with pytest.raises(ValueError):
        model_wording(url, "test", "ask the time")
