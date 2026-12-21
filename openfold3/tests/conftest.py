from __future__ import annotations

import json
import logging
import os
import platform
import random
import warnings
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from unittest.mock import patch

import biotite.setup_ccd
import numpy as np
import pytest
import torch
from biotite.structure import AtomArray
from torch.random import fork_rng

from openfold3.core.data.primitives.structure.component import BiotiteCCDWrapper
from openfold3.setup_openfold import setup_biotite_ccd

# ---------------------------------------------------------------------------
# Device fixture: parametrize tests to run on both CPU and CUDA
# ---------------------------------------------------------------------------

_DEVICES = [
    pytest.param("cpu", id="cpu"),
    pytest.param(
        "cuda",
        id="cuda",
        marks=[
            pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA not available"
            ),
            pytest.mark.gpu,
        ],
    ),
]


@pytest.fixture(params=_DEVICES)
def device(request) -> str:
    """Yield 'cpu' or 'cuda'; CUDA tests are auto-skipped when no GPU."""
    return request.param


# ---------------------------------------------------------------------------
# Environment isolation: no test leaks os.environ changes into later tests
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True, scope="function")
def _restore_environ():
    """Undo any os.environ changes a test makes, including ones by code under test.

    ``setup_openfold.run_setup`` exports ``OPENFOLD_CACHE`` so the rest of a CLI run
    resolves parameters from the chosen cache. In a test session that outlives the
    test: later tests then resolve ``get_default_checkpoint_dir()`` to a deleted
    tmp_path, or to a dummy checkpoint seeded there, and fail far from the cause --
    under ``pytest -n auto`` only on whichever worker ran the leaking test.
    """
    with patch.dict(os.environ):
        yield


@pytest.fixture(autouse=True, scope="function")
def _restore_root_logger():
    """Undo changes a test makes to the root logger's level and handlers.

    The runners and ``run_openfold predict`` set the root logger's level from the
    config (``configure_logging``); without this, the level of one test's config
    would hold for every later test on the same worker.
    """
    root = logging.getLogger()
    level, handlers = root.level, list(root.handlers)
    yield
    for handler in root.handlers:
        if handler not in handlers:
            root.removeHandler(handler)
            handler.close()
    root.setLevel(level)


# ---------------------------------------------------------------------------
# CUDA determinism: ensure reproducible results on the same hardware
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _cuda_deterministic(request):
    """Enable deterministic CUDA ops for tests that use the ``device`` fixture."""
    if "device" not in request.fixturenames:
        yield
        return

    dev = request.getfixturevalue("device")
    if dev != "cuda":
        yield
        return

    orig_deterministic = torch.backends.cudnn.deterministic
    orig_benchmark = torch.backends.cudnn.benchmark
    orig_det_algos = torch.are_deterministic_algorithms_enabled()

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    yield

    torch.backends.cudnn.deterministic = orig_deterministic
    torch.backends.cudnn.benchmark = orig_benchmark
    torch.use_deterministic_algorithms(orig_det_algos)


_DEFAULT_MATMUL_PRECISION = "highest"


def _reset_matmul_precision_or_fail(changed: str) -> None:
    precision = torch.get_float32_matmul_precision()
    if precision == _DEFAULT_MATMUL_PRECISION:
        return
    torch.set_float32_matmul_precision(_DEFAULT_MATMUL_PRECISION)
    pytest.fail(
        f"fp32 matmul precision was {precision!r} instead of "
        f"{_DEFAULT_MATMUL_PRECISION!r}. It was changed {changed}. "
        f"Tests should not alter global state."
    )


@pytest.fixture(autouse=True)
def _check_matmul_precision():
    """Fail on changes to torch's fp32 matmul precision that outlive a test.

    The setting is process global, so such a change would change the behavior
    of every test that runs after it. A test that needs a different precision
    should set it in a function-scoped fixture or a context manager such as
    ``openfold3.core.utils.precision_utils.matmul_precision``.
    """
    _reset_matmul_precision_or_fail(
        "before this test started (e.g. at import time or by a module-scoped fixture)"
    )
    yield
    _reset_matmul_precision_or_fail("by this test")


# ---------------------------------------------------------------------------
# Snapshot environment metadata
# ---------------------------------------------------------------------------

_SNAPSHOT_ENV_FILE = "_snapshot_env.json"


@dataclass(frozen=True)
class SnapshotEnv:
    """Environment info relevant to snapshot reproducibility."""

    torch_version: str
    python_version: str
    cuda_version: str | None = None
    cudnn_version: str | None = None
    gpu_name: str | None = None

    @classmethod
    def current(cls) -> SnapshotEnv:
        cuda_kwargs = {}
        if torch.cuda.is_available():
            cuda_kwargs = dict(
                cuda_version=torch.version.cuda,
                cudnn_version=str(torch.backends.cudnn.version()),
                gpu_name=torch.cuda.get_device_name(0),
            )
        return cls(
            torch_version=torch.__version__,
            python_version=platform.python_version(),
            **cuda_kwargs,
        )

    @classmethod
    def from_json(cls, path: Path) -> SnapshotEnv:
        data = json.loads(path.read_text())
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")

    def mismatches(self, other: SnapshotEnv) -> list[str]:
        result = []
        for field in ("torch_version", "cuda_version", "cudnn_version", "gpu_name"):
            stored = getattr(self, field)
            current = getattr(other, field)
            if stored is not None and current is not None and stored != current:
                result.append(f"  {field}: stored={stored}, current={current}")
        return result


def _check_snapshot_env(snapshot_dir: Path) -> None:
    """Warn if the current environment differs from the one that generated snapshots."""
    env_file = snapshot_dir / _SNAPSHOT_ENV_FILE
    if not env_file.exists():
        return

    stored = SnapshotEnv.from_json(env_file)
    mismatches = stored.mismatches(SnapshotEnv.current())

    if mismatches:
        warnings.warn(
            f"Snapshot environment mismatch in {snapshot_dir.name}/:\n"
            + "\n".join(mismatches)
            + "\nSnapshot tests may fail. Regenerate with: pytest --force-regen",
            stacklevel=2,
        )


def _snapshot_platform() -> str:
    """Return 'rocm' when running on an AMD GPU, 'nvidia' otherwise."""
    return "rocm" if torch.version.hip is not None else "nvidia"


def _write_snapshot_env(snapshot_dir: Path) -> None:
    """Write current environment metadata alongside snapshots."""
    SnapshotEnv.current().to_json(snapshot_dir / _SNAPSHOT_ENV_FILE)


def pytest_sessionfinish(session, exitstatus):
    """After ``--force-regen``, write environment metadata to snapshot dirs."""
    if not session.config.getoption("force_regen", default=False):
        return
    snapshots_root = Path(__file__).parent / "test_data" / "snapshots"
    if snapshots_root.exists():
        for subdir in snapshots_root.iterdir():
            platform_dir = subdir / _snapshot_platform()
            if platform_dir.is_dir() and any(platform_dir.glob("*.npz")):
                _write_snapshot_env(platform_dir)


@pytest.fixture(scope="session", autouse=True)
def rocm_blas_setup():
    """On ROCm/HIP backends, prefer rocBLAS over hipBLASLt."""
    if torch.cuda.is_available() and torch.version.hip is not None:
        torch.backends.cuda.preferred_blas_library("cublas")


@pytest.fixture
def dummy_atom_array():
    # Create dummy atom array
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.2, 0.0, 0.0],
            [2.4, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.4, 0.0, 0.0],
        ],
        dtype=float,
    )
    atom_array = AtomArray(len(coords))
    atom_array.coord = coords
    return atom_array


@pytest.fixture
def mse_ala_atom_array():
    """AtomArray with one MSE residue and one ALA residue for testing MSE->MET conversion."""
    # MSE has a selenium atom (SE), ALA is a simple residue for comparison
    # MSE atoms: N, CA, C, O, CB, CG, SE, CE (8 atoms)
    # ALA atoms: N, CA, C, O, CB (5 atoms)
    n_atoms = 13
    atom_array = AtomArray(n_atoms)

    atom_array.coord = np.zeros((n_atoms, 3))

    # MSE residue (res_id=1)
    atom_array.chain_id[:8] = "A"
    atom_array.res_id[:8] = 1
    atom_array.res_name[:8] = "MSE"
    atom_array.atom_name[:8] = ["N", "CA", "C", "O", "CB", "CG", "SE", "CE"]
    atom_array.element[:8] = ["N", "C", "C", "O", "C", "C", "SE", "C"]
    atom_array.hetero[:8] = True

    # ALA residue (res_id=2)
    atom_array.chain_id[8:] = "A"
    atom_array.res_id[8:] = 2
    atom_array.res_name[8:] = "ALA"
    atom_array.atom_name[8:] = ["N", "CA", "C", "O", "CB"]
    atom_array.element[8:] = ["N", "C", "C", "O", "C"]
    atom_array.hetero[8:] = False

    return atom_array


def pytest_addoption(parser):
    parser.addoption(
        "--skip-ccd-update",
        action="store_true",
        default=False,
        help="Skip downloading/verifying the Biotite CCD file",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "platform_dependent_snapshot: snapshot values for this module depend "
        "on GPU backend (kernel numerics); store under "
        "test_data/snapshots/<stem>/<platform>/ instead of <stem>/.",
    )


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Pin every ``slow`` and ``gpu`` test to a single xdist worker.

    Under ``-n <N> --dist loadgroup`` all tests sharing a group name run on the
    same worker, so this serialises the accelerator tests against each other
    while the rest of the suite still fans out across the remaining workers.

    That combination is what lets one pytest invocation cover both tiers on a GPU
    runner: these tests share the one accelerator (the slow ones each load the
    model onto it), so running them concurrently would exhaust its memory, while
    the rest of the suite is CPU-bound and gains nothing from being serialised alongside them.

    ``tryfirst`` is load-bearing, not decoration. xdist implements grouping by
    appending ``@<group>`` to each item's nodeid from its *own*
    ``pytest_collection_modifyitems``; a marker added after that hook has run is
    never seen, and the tests silently scatter across workers exactly as if this
    function did not exist. Verified both ways -- without ``tryfirst`` the slow
    tests land on 4 of 4 workers, with it they land on 1.

    A no-op unless ``--dist loadgroup`` is in play: ``xdist_group`` is ignored by
    the other distribution modes and by a non-xdist run, so local ``pytest``
    behaviour is unchanged.
    """
    for item in items:
        if item.get_closest_marker("slow") or item.get_closest_marker("gpu"):
            item.add_marker(pytest.mark.xdist_group("accelerator-serial"))


@pytest.fixture(scope="session", autouse=True)
def ensure_biotite_ccd(request):
    """Download CCD file before any tests run (once per test session)."""
    if request.config.getoption("--skip-ccd-update"):
        return
    setup_biotite_ccd(ccd_path=biotite.setup_ccd.OUTPUT_CCD, force_download=False)


@pytest.fixture(scope="session")
def biotite_ccd_wrapper():
    """Cache CCD wrapper fixture for tests that need it."""
    return BiotiteCCDWrapper()


# ---------------------------------------------------------------------------
# Template pipeline: the CCD SQLite and the metadata index
# ---------------------------------------------------------------------------

TEST_CCD_EXCERPT = (
    Path(__file__).parent / "test_data" / "ccd" / "components.excerpt.cif"
)
#: Source date written to the test CCD SQLite (a fixed test value)
TEST_CCD_SOURCE_DATE = date(2026, 2, 24)


@pytest.fixture(scope="session")
def template_ccd_sqlite(tmp_path_factory) -> Path:
    """CCD SQLite built once per session from the committed CCD excerpt."""
    # compression.zstd is in the standard library from Python 3.14
    pytest.importorskip("compression.zstd")
    from openfold3.core.data.io.structure.ccd_sqlite import write_ccd_sqlite

    path = tmp_path_factory.mktemp("ccd") / "components.excerpt.sqlite"
    write_ccd_sqlite(TEST_CCD_EXCERPT, path, source_date=TEST_CCD_SOURCE_DATE)
    return path


#: Fixture entries of the session template metadata index: the 1fdl template
#: structures and a few mmCIFs of test_data/mmcifs
TEMPLATE_FIXTURE_MMCIFS = ("1ubq", "1kd8", "2q2k", "5kc1")
TEMPLATE_FIXTURE_1FDL_DIR = (
    Path(__file__).parent
    / "test_data"
    / "template_preprocessing"
    / "1fdl"
    / "template_structures"
)
#: Snapshot date of the session template metadata index (a fixed test value)
TEMPLATE_FIXTURE_SNAPSHOT_DATE = date(2026, 10, 15)


@dataclass(frozen=True)
class TemplateMetadataFixture:
    """The session template metadata index and the files it was built from."""

    mmcif_directory: Path
    structure_array_directory: Path
    metadata_path: Path
    ccd_path: Path


@pytest.fixture(scope="session")
def template_metadata_fixture(
    tmp_path_factory, template_ccd_sqlite
) -> TemplateMetadataFixture:
    """Structure arrays and a template metadata index, built once per session.

    The fixture mmCIFs are copied into a flat mirror and processed by the metadata
    builder (one process), with the session CCD SQLite.
    """
    import gzip
    import shutil

    from scripts.data_preprocessing.build_template_metadata import (
        build_template_metadata,
    )

    root = tmp_path_factory.mktemp("template_metadata")
    mirror = root / "mmcifs"
    mirror.mkdir()
    for pdb_id in TEMPLATE_FIXTURE_MMCIFS:
        shutil.copy(
            Path(__file__).parent / "test_data" / "mmcifs" / f"{pdb_id}.cif",
            mirror / f"{pdb_id}.cif",
        )
    for path in sorted(TEMPLATE_FIXTURE_1FDL_DIR.glob("*.cif.gz")):
        with gzip.open(path, "rb") as src:
            (mirror / path.name.removesuffix(".gz")).write_bytes(src.read())

    snapshot = TEMPLATE_FIXTURE_SNAPSHOT_DATE.isoformat()
    arrays = root / "template_structure_arrays" / snapshot
    metadata_path = root / f"template_metadata.v1.{snapshot}.sqlite"
    build_template_metadata(
        mmcif_directory=mirror,
        snapshot_date=TEMPLATE_FIXTURE_SNAPSHOT_DATE,
        ccd_file=template_ccd_sqlite,
        structure_array_directory=arrays,
        output_path=metadata_path,
        n_processes=1,
    )
    return TemplateMetadataFixture(mirror, arrays, metadata_path, template_ccd_sqlite)


@pytest.fixture(scope="module")
def original_datadir(request: pytest.FixtureRequest) -> Path:
    """Redirect pytest-regressions snapshot storage to test_data/snapshots/<stem>/.

    Modules whose snapshots depend on GPU backend (kernel numerics) opt in to a
    `<platform>/` subdir by setting ``pytestmark = pytest.mark.platform_dependent_snapshot``;
    everything else (the data pipeline, CPU-deterministic) stores under <stem>/ directly.
    """
    base = Path(__file__).parent / "test_data" / "snapshots" / Path(request.path).stem
    if request.node.get_closest_marker("platform_dependent_snapshot") is not None:
        base = base / _snapshot_platform()
        _check_snapshot_env(base)
    return base


@pytest.fixture()
def seeded_rng():
    """Isolate all RNG state (torch, numpy, python) for the duration of a test.

    Uses torch.random.fork_rng() to save/restore torch (+CUDA) state, and
    manually saves/restores numpy and python random state.
    """
    py_state = random.getstate()
    np_state = np.random.get_state()
    with fork_rng():
        torch.manual_seed(123)
        random.seed(123)
        np.random.seed(123)
        yield
    random.setstate(py_state)
    np.random.set_state(np_state)
