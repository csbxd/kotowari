"""Exercise HTTP routing with a temporary credential and no GPU worker."""

import os
import secrets
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer

from kotowari import server
from kotowari.slot import CAP, MODELS


async def idle_worker(service, app):
    yield


class ServiceTests(unittest.IsolatedAsyncioTestCase):
    def test_defaults(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(sys, "argv", ["kotowari"]):
            args = server.parse_args()
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, 8081)
        self.assertIsInstance(args.api_key_file, Path)

    async def test_metadata_and_unknown_alias(self):
        with tempfile.TemporaryDirectory() as folder:
            key = secrets.token_hex(24)
            path = Path(folder) / "api.key"
            path.write_text(key + "\n")
            args = SimpleNamespace(api_key_file=path, chunk=8192, scale=1, width=8, spec="dflash")
            with (
                patch.object(server, "Renderer"),
                patch.object(server.Service, "lifecycle", idle_worker),
            ):
                app = server.create_app(args)
            async with TestClient(TestServer(app)) as client:
                self.assertEqual((await client.get("/health")).status, 200)
                self.assertEqual((await client.get("/v1/models")).status, 401)
                headers = {"Authorization": "Bearer " + key}
                data = await (await client.get("/v1/models", headers=headers)).json()
                self.assertEqual(data["object"], "list")
                self.assertEqual(tuple(m["id"] for m in data["data"]), MODELS)
                props = await (await client.get("/props", headers=headers)).json()
                self.assertEqual(props["default_generation_settings"]["n_ctx"], CAP)
                for url in ("/v1/completions", "/v1/chat/completions"):
                    result = await client.post(url, headers=headers, json={"model": "unknown"})
                    self.assertEqual(result.status, 404)
                    self.assertEqual((await result.json())["error"]["code"], "model_not_found")
