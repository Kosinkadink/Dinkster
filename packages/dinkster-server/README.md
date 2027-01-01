# dinkster-server

Dinkster's aiohttp HTTP/WebSocket server, queue policy, event fanout and host
composition interfaces. The umbrella package supplies `dinkster-serve`.

## Run locally

From the repository root:

```sh
python scripts/develop.py setup --variant linux-nvidia --yes
python scripts/develop.py start --gpu 0 --yes
```

See [contributor setup](../../docs/install.md#develop-from-source),
[server options](../../docs/serve-cli.md), [engine state storage](../../docs/serve-cli.md#--engine-state-root)
and [testing](../../docs/testing.md). To install the app instead, use the
[product guide](../../README.md).

## Reference

- [Server exports](src/dinkster_server/__init__.py)
- [Host integration and result publications](../../docs/server-integration.md)
- [Authentication](../../docs/auth.md)
- [Library helper operations](../../docs/library-operations.md)
- [Native protocol architecture](../../DESIGN.md#35-server-and-native-protocol)
