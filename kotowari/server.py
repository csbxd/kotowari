"""Authenticated, single-slot OpenAI API. Run from this directory."""

import argparse
import asyncio
import hmac
import logging
import os
import time
import uuid
from pathlib import Path

from aiohttp import web
from jinja2 import TemplateError

from .protocol import Channels, Renderer, serialize
from .slot import CAP, MODELS, Slot


def error(message, status=400, code="invalid_request_error"):
    return web.json_response(
        {"error": {"message": message, "type": code, "param": None, "code": code}}, status=status
    )


def alive(request):
    if not request.transport or request.transport.is_closing():
        raise ConnectionResetError


class Reply:
    def __init__(self, request, body, chat, tok):
        self.request = request
        self.chat = chat
        self.stream = body.get("stream", False)
        self.include = (body.get("stream_options") or {}).get("include_usage", False)
        self.head = {
            "id": ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex,
            "object": ("chat.completion.chunk" if self.stream else "chat.completion")
            if chat
            else "text_completion",
            "created": int(time.time()),
            "model": body["model"],
        }
        self.tok = tok
        self.logs = []
        self.resp = None

    async def send(self, choices, **more):
        data = dict(self.head, choices=choices, **more)
        if self.include:
            data.setdefault("usage", None)
        await asyncio.wait_for(self.resp.write(("data: " + serialize(data) + "\n\n").encode()), 30)

    async def open(self):
        if not self.stream:
            return
        self.resp = web.StreamResponse(
            headers={
                "Content-Type": "text/event-stream; charset=utf-8",
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            }
        )
        await self.resp.prepare(self.request)
        if self.chat:
            await self.delta({"role": "assistant", "content": ""})

    def logprobs(self, probs):
        def entry(pair):
            i, p = pair
            token = self.tok.decode([i], skip_special_tokens=False)
            return {"token": token, "logprob": p, "bytes": list(token.encode())}

        obj = entry(probs[0])
        obj["top_logprobs"] = [entry(p) for p in probs[1:]]
        self.logs.append(obj)

    async def delta(self, d):
        if self.stream:
            choice = {"index": 0, "finish_reason": None}
            if self.chat:
                choice["delta"] = d
            else:
                choice.update(d)
            if self.logs:
                choice["logprobs"] = {"content": self.logs[-1:]}
            await self.send([choice])

    async def end(self, channels, usage, timings):
        choice = {"index": 0, "finish_reason": channels.done}
        if self.stream:
            choice.update({"delta": {}} if self.chat else {"text": ""})
            await self.send([choice], timings=timings)
            if self.include:
                await self.send([], usage=usage, timings=timings)
            await self.resp.write(b"data: [DONE]\n\n")
            await self.resp.write_eof()
            return self.resp
        choice.update(channels.message())
        if self.logs:
            choice["logprobs"] = {"content": self.logs}
        return web.json_response(
            dict(self.head, choices=[choice], usage=usage, timings=timings), dumps=serialize
        )


class Service:
    def __init__(self, args):
        self.key = args.api_key_file.expanduser().read_bytes().strip()
        if not self.key:
            raise ValueError("empty API key file")
        self.renderer = Renderer()
        self.slot = Slot(args.chunk, args.scale, args.width)
        self.spec = args.spec

    @web.middleware
    async def auth(self, req, handler):
        if req.path != "/health" and not hmac.compare_digest(
            req.headers.get("Authorization", "").encode(), b"Bearer " + self.key
        ):
            return error("Invalid API key", 401, "invalid_api_key")
        return await handler(req)

    async def status(self, req):
        if req.path == "/health":
            return web.json_response({"status": "ok"})
        if req.path == "/slots":
            return web.json_response(
                [{"id": 0, "is_processing": self.slot.lock.locked(), "queued": self.slot.pending}]
            )
        if req.path == "/props":
            return web.json_response({"default_generation_settings": {"n_ctx": CAP}})
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {"id": m, "object": "model", "created": 0, "owned_by": "kotowari"} for m in MODELS
                ],
            }
        )

    async def handle(self, req):
        chat = req.path == "/v1/chat/completions"
        try:
            body = await req.json()
            if isinstance(body, dict) and "model" in body and body["model"] not in MODELS:
                return error("Unknown model", 404, "model_not_found")
        except (ValueError, TypeError, RecursionError, web.HTTPException):
            return error("Invalid JSON request")
        queued = time.monotonic()
        self.slot.pending += 1
        entered = False
        reply = None
        try:
            async with self.slot.lock:
                entered = True
                self.slot.pending -= 1
                queue_ms = 1000 * (time.monotonic() - queued)
                alive(req)
                prompt, schemas, names = await asyncio.to_thread(
                    self.renderer.prepare, body, chat, self.slot.scale, self.spec
                )
                reply = Reply(req, body, chat, self.renderer.tok)
                channels = Channels(self.renderer.tok, chat, schemas, body["stop"])

                def check():
                    alive(req)

                check()
                start = time.monotonic()
                timing = await self.slot.prefill(prompt, body, check)
                await reply.open()
                n = len(prompt.ids)

                async def tokens():
                    used = 0
                    if names:
                        async for token in self.renderer.constrain(self.slot, n, names, check):
                            used += 1
                            yield token, None
                            if used == body["max_tokens"]:
                                return
                    async for pair in self.slot.generate(
                        n + used, dict(body, max_tokens=body["max_tokens"] - used), check
                    ):
                        yield pair

                first = None
                count = 0
                async for token, probs in tokens():
                    if first is None:
                        first = time.monotonic()
                    count += 1
                    if probs:
                        reply.logprobs(probs)
                    for delta in channels.step(token):
                        await reply.delta(delta)
                    if channels.done:
                        break
                if not channels.done:
                    for delta in channels.finish():
                        await reply.delta(delta)
                elapsed = time.monotonic() - first
                timing.update(
                    predicted_n=count,
                    predicted_ms=1000 * elapsed,
                    predicted_per_second=(count - 1) / max(1e-9, elapsed),
                    ttft_ms=1000 * (first - start),
                    queue_ms=queue_ms,
                )
                usage = {
                    "prompt_tokens": n,
                    "completion_tokens": count,
                    "total_tokens": n + count,
                    "prompt_tokens_details": {"cached_tokens": timing["cache_n"]},
                }
                print(
                    "request",
                    body["model"],
                    "chat" if chat else "raw",
                    n,
                    timing["cache_n"],
                    count,
                    channels.done,
                    flush=True,
                )
                return await reply.end(channels, usage, timing)
        except (TimeoutError, ConnectionError):
            print("client disconnected", flush=True)
            return web.Response(status=499)
        except (
            AttributeError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            OverflowError,
            RecursionError,
            TemplateError,
        ):
            if reply and reply.resp:
                raise
            return error(
                "Invalid prompt, image, template arguments, sampling parameters or context length"
            )
        finally:
            if not entered:
                self.slot.pending -= 1

    async def lifecycle(self, app):
        await self.slot.start()
        try:
            await self.slot.self_test()
        except BaseException:
            await self.slot.close()
            raise

        async def supervise():
            rc = await self.slot.proc.wait()
            print("worker exited", rc, flush=True)
            os._exit(1)

        watchdog = asyncio.create_task(supervise())
        try:
            yield
        finally:
            watchdog.cancel()
            await self.slot.close()


def parse_args():
    ap = argparse.ArgumentParser(description="kotowari · Muse Glimmer OpenAI API")
    ap.add_argument("--host", default=os.getenv("KOTOWARI_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=os.getenv("KOTOWARI_PORT", "8081"))
    ap.add_argument(
        "--api-key-file",
        type=Path,
        default=os.getenv("KOTOWARI_API_KEY_FILE", "~/.config/kotowari/api.key"),
    )
    ap.add_argument(
        "--chunk", type=int, choices=(4096, 6144, 8192), default=os.getenv("KOTOWARI_CHUNK", "8192")
    )
    ap.add_argument("--scale", type=float, default=os.getenv("KOTOWARI_SP_SCALE", "1"))
    ap.add_argument("--spec", choices=("off", "dflash"), default="dflash")
    ap.add_argument("--width", type=int, choices=range(2, 17), default=8)
    args = ap.parse_args()
    if not 0 <= args.scale <= 2:
        ap.error("invalid projection strength")
    return args


def create_app(args):
    service = Service(args)
    app = web.Application(middlewares=[service.auth], client_max_size=64 * 1024 * 1024)
    app.cleanup_ctx.append(service.lifecycle)
    for path in ("/health", "/v1/models", "/slots", "/props"):
        app.router.add_get(path, service.status)
    for path in ("/v1/chat/completions", "/v1/completions"):
        app.router.add_post(path, service.handle)
    return app


def main():
    args = parse_args()
    app = create_app(args)
    # Do not persist headers, request bodies or raw HTTP parser errors.
    logging.getLogger("aiohttp.server").disabled = True
    web.run_app(
        app,
        host=args.host,
        port=args.port,
        access_log=None,
        handler_cancellation=False,
        shutdown_timeout=15,
    )


if __name__ == "__main__":
    main()
