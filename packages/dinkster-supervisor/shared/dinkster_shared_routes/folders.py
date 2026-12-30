"""Outside Home, the folder chooser accepts typed paths without browsing the host."""

from aiohttp import web
from dinkster_store.http_endpoints import Routes

standalone_folder_routes = Routes("standaloneFolders")
managed_folder_routes = Routes("standaloneFolders")


@standalone_folder_routes.get("/supervisor/folders/places", audience={"frontend"}, capability=None)
@managed_folder_routes.get(
    "/supervisor/folders/places", audience={"frontend"}, capability=None, allow_head=False
)
async def places(_request: web.Request) -> web.Response:
    return web.json_response({"places": []})
