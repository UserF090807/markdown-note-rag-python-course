from __future__ import annotations

import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from config import Settings
from errors import LLMServiceError, LLMTimeoutError
from llm_client import OllamaClient


class MockOllamaHandler(BaseHTTPRequestHandler):
    requests: list[dict] = []
    delay = 0.0

    def do_POST(self) -> None:
        length = int(self.headers["Content-Length"])
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        self.__class__.requests.append(payload)
        if self.__class__.delay:
            time.sleep(self.__class__.delay)
        if payload["messages"][-1]["content"] == "/http-error":
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"mock model failed")
            return
        reply = "模型调用成功"
        data = json.dumps({"message": {"content": reply}}, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionAbortedError):
            pass

    def log_message(self, format: str, *args: object) -> None:
        pass


class OllamaHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), MockOllamaHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self) -> None:
        MockOllamaHandler.delay = 0.0
        MockOllamaHandler.requests = []

    def test_request_uses_non_stream_chat_and_decodes_answer(self) -> None:
        client = OllamaClient(Settings(model="test-model", base_url=self.base_url))
        self.assertEqual(client.chat("system", "question"), "模型调用成功")
        request = MockOllamaHandler.requests[0]
        self.assertEqual(request["model"], "test-model")
        self.assertFalse(request["stream"])
        self.assertEqual(request["messages"][0]["role"], "system")

    def test_http_failure_is_readable_service_error(self) -> None:
        client = OllamaClient(Settings(base_url=self.base_url))
        with self.assertRaisesRegex(LLMServiceError, "HTTP 500"):
            client.chat("system", "/http-error")

    def test_slow_model_is_readable_timeout(self) -> None:
        MockOllamaHandler.delay = 0.25
        client = OllamaClient(Settings(base_url=self.base_url, timeout=0.05))
        with self.assertRaises(LLMTimeoutError):
            client.chat("system", "slow")


if __name__ == "__main__":
    unittest.main()
