# dinkster-workers

Worker implementations, pack provisioning, doctor and sandbox launchers for
Dinkster hosts, without a dependency on the scheduler.

## Develop locally

From the repository root:

```sh
python scripts/develop.py setup --variant linux-nvidia --yes
python scripts/develop.py run -- python -m pytest -q -n0 tests/test_doctor.py
```

See [contributor setup](../../docs/install.md#develop-from-source) and [testing](../../docs/testing.md).

## Reference

- [Worker exports](src/dinkster_workers/__init__.py)
- [Doctor, sandbox and memory-evidence operations](../../docs/worker-operations.md)
- [Remote workers](../../docs/remote-workers.md)
- [Pack dependency locks](PACK-LOCK.md)
- [Pack authoring](../../docs/pack-authoring.md)
- [Worker architecture](../../DESIGN.md#33-boundary-first-execution-engine)
