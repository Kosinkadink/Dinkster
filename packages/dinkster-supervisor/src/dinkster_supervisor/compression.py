"""Gzip negotiation for the independently installed public frontend host."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from aiohttp import web
from aiohttp.web_response import ContentCoding


def install_response_compression(app: web.Application) -> None:
    @web.middleware
    async def compress(
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        response = await handler(request)
        if (
            response.prepared
            or not isinstance(response, (web.Response, web.FileResponse))
            or request.method not in {"GET", "HEAD"}
            or response.status != 200
            or "Range" in request.headers
            or "Content-Encoding" in response.headers
            or "no-transform" in response.headers.get("Cache-Control", "").lower()
            or response.content_type == "text/event-stream"
        ):
            return response
        media_type = response.content_type
        if not (
            media_type.startswith("text/")
            or media_type in {"application/json", "application/javascript", "application/xml"}
            or media_type.endswith(("+json", "+xml"))
        ):
            return response
        if isinstance(response, web.FileResponse):
            try:
                # aiohttp exposes no public path or size until FileResponse prepares.
                size = (await asyncio.to_thread(response._path.stat)).st_size  # pyright: ignore[reportPrivateUsage]
            except OSError:
                return response
            if size < 1024:
                return response
        elif not isinstance(response.body, bytes) or len(response.body) < 1024:
            return response
        if not any(
            item.strip().lower() in {"accept-encoding", "*"}
            for value in response.headers.getall("Vary", [])
            for item in value.split(",")
        ):
            response.headers.add("Vary", "Accept-Encoding")
        qualities: dict[str, float] = {}
        for value in request.headers.getall("Accept-Encoding", []):
            for item in value.split(","):
                coding, *parameters = item.lower().strip().split(";")
                quality = 1.0
                for parameter in parameters:
                    name, _, weight = parameter.strip().partition("=")
                    if name == "q":
                        try:
                            quality = float(weight)
                        except ValueError:
                            quality = 0.0
                qualities[coding.strip()] = quality if 0 <= quality <= 1 else 0.0
        gzip_quality = qualities.get("gzip", qualities.get("*", 0.0))
        if gzip_quality > 0 and gzip_quality >= qualities.get("identity", 0.0):
            if request.method == "HEAD":
                response.headers["Content-Encoding"] = "gzip"
            else:
                response.enable_compression(force=ContentCoding.gzip)
        return response

    async def weaken_etag(request: web.Request, response: web.StreamResponse) -> None:
        if response.headers.get("Content-Encoding") == "gzip":
            # HEAD advertises GET's encoding without flushing a gzip body or claiming
            # the uncompressed file length is its encoded length.
            if request.method == "HEAD":
                response.headers.popall("Content-Length", None)
            etag = response.headers.get("ETag")
            if etag and not etag.startswith("W/"):
                response.headers["ETag"] = "W/" + etag

    app.middlewares.append(compress)
    app.on_response_prepare.append(weaken_etag)
