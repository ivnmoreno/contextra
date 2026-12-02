# Contributing

Use Python 3.11+ and reuse `.venv` if available:

```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

Run focused tests during development. At feature acceptance run:

```bash
.venv/bin/ruff format --check src tests examples/offline_demo.py examples/dense_offline_demo.py examples/hybrid_offline_demo.py examples/economics_offline_demo.py
.venv/bin/ruff check src tests examples/offline_demo.py examples/dense_offline_demo.py examples/hybrid_offline_demo.py examples/economics_offline_demo.py
.venv/bin/mypy --strict src tests examples/offline_demo.py examples/dense_offline_demo.py examples/hybrid_offline_demo.py examples/economics_offline_demo.py
.venv/bin/pytest --cov=contextra --cov-branch --cov-fail-under=85
```

Coverage is the standard coverage.py global branch-aware total of statements and
branch opportunities in production code. There are no per-module thresholds or
custom validators. Mutation testing is optional. Tests run offline; adapter tests
may use explicitly authorized, bounded loopback servers. Live model calls need
separate authorization and access. Public CI must work without private agent or
Spec-Kit files. Do not claim scientific validity from software tests.
