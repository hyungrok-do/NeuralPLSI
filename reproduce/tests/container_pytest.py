"""Run test modules where pytest is not installed (the cluster container).

A minimal stand-in for the pytest features the link tests use: mark.parametrize,
mark.skip, mark.skipif, raises, plain (non-yield) fixtures, and the built-in monkeypatch
and tmp_path fixtures. It is not pytest; the reference test runner remains
`python -m pytest -q reproduce/tests`.

    python reproduce/tests/container_pytest.py test_link_update test_link_basis ... [--skip TEST ...]
"""
import contextlib
import inspect
import itertools
import shutil
import sys
import tempfile
import traceback
import types
from pathlib import Path


class _Mark:
    def parametrize(self, names, values):
        names = [n.strip() for n in names.split(',')] if isinstance(names, str) else list(names)

        def wrap(fn):
            fn.__dict__.setdefault('_params', []).append((names, list(values)))
            return fn
        return wrap

    def skipif(self, condition, reason=''):
        def wrap(fn):
            if condition:
                fn._skip = reason
            return fn
        return wrap

    def skip(self, reason=''):
        def wrap(fn):
            fn._skip = reason
            return fn
        return wrap


@contextlib.contextmanager
def raises(kind):
    try:
        yield
    except kind:
        return
    raise AssertionError(f'did not raise {kind}')


def fixture(fn):
    fn._fixture = True
    return fn


class MonkeyPatch:
    def __init__(self):
        self._undo = []

    def setattr(self, target, name, value):
        self._undo.append((target, name, getattr(target, name)))
        setattr(target, name, value)

    @contextlib.contextmanager
    def context(self):
        inner = MonkeyPatch()
        try:
            yield inner
        finally:
            inner.undo()

    def undo(self):
        for target, name, value in reversed(self._undo):
            setattr(target, name, value)
        self._undo.clear()


def install():
    sys.modules['pytest'] = types.SimpleNamespace(mark=_Mark(), raises=raises, fixture=fixture)


def call(module, fn, params):
    monkeypatch, tmp = MonkeyPatch(), Path(tempfile.mkdtemp())
    cache = {}

    def resolve(name):
        if name in params:
            return params[name]
        if name == 'monkeypatch':
            return monkeypatch
        if name == 'tmp_path':
            return tmp
        if name not in cache:
            fix = getattr(module, name)
            cache[name] = fix(*[resolve(a) for a in inspect.signature(fix).parameters])
        return cache[name]
    try:
        fn(*[resolve(a) for a in inspect.signature(fn).parameters])
    finally:
        monkeypatch.undo()
        shutil.rmtree(tmp, ignore_errors=True)


def run(names, skip=()):
    install()
    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here), str(here.parent/'sandwich'), str(here.parents[1]/'python')]
    counts = dict(passed=0, failed=0, skipped=0)
    for name in names:
        module = __import__(name)
        for attr, fn in list(vars(module).items()):
            if not attr.startswith('test_') or not callable(fn):
                continue
            if attr in skip:
                counts['skipped'] += 1
                print(f'SKIP {name}::{attr} (excluded on the command line)', flush=True)
                continue
            if getattr(fn, '_skip', None) is not None:
                counts['skipped'] += 1
                print(f'SKIP {name}::{attr} ({fn._skip})', flush=True)
                continue
            groups = getattr(fn, '_params', [])
            combos = itertools.product(*[[dict(zip(n, v if len(n) > 1 else (v,))) for v in vals] for n, vals in groups])
            for combo in combos:
                params = {k: v for part in combo for k, v in part.items()}
                label = f'{name}::{attr}' + (f'[{",".join(map(str, params.values()))}]' if params else '')
                try:
                    call(module, fn, params)
                    counts['passed'] += 1
                    print(f'ok   {label}', flush=True)
                except Exception:
                    counts['failed'] += 1
                    print(f'FAIL {label}\n{traceback.format_exc(limit=6)}', flush=True)
    print(counts, flush=True)
    return counts['failed'] == 0


if __name__ == '__main__':
    args = sys.argv[1:]
    skip = [args[i+1] for i, a in enumerate(args) if a == '--skip']
    modules = [a for i, a in enumerate(args) if a != '--skip' and (i == 0 or args[i-1] != '--skip')]
    sys.exit(0 if run(modules, skip) else 1)
