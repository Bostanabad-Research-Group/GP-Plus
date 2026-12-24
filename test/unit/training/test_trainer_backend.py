import threading

import pytest
import torch

from gpplus.models import GPR
from gpplus.training.trainer import GPTrainer
from gpplus.training.trainer_utils import run_parallel_initializations


def _thread_name(run_index, device):
    return {"run_index": run_index, "loss": 0.0, "thread": threading.current_thread().name, "state_dict": {}}


def test_threading_backend_runs_in_this_process():
    results = run_parallel_initializations(3, torch.device("cpu"), _thread_name, n_jobs=2, backend="threading")
    assert [r["run_index"] for r in results] == [0, 1, 2]
    assert all(r["thread"] != "MainThread" for r in results)


def test_serial_runs_in_main_thread():
    results = run_parallel_initializations(3, torch.device("cpu"), _thread_name, n_jobs=1, backend="loky")
    assert all(r["thread"] == "MainThread" for r in results)


def test_unknown_backend_is_refused():
    with pytest.raises(ValueError, match="backend"):
        run_parallel_initializations(2, torch.device("cpu"), _thread_name, backend="dask")


def test_trainer_passes_backend_and_float32():
    x = torch.rand(10, 2, dtype=torch.float64)
    y = torch.sin(3 * x).sum(dim=1)
    trainer = GPTrainer(
        GPR(x, y),
        num_inits=2,
        seed=0,
        num_epochs=3,
        n_jobs=2,
        backend="threading",
        dtype=torch.float32,
        optimizer_class=torch.optim.Adam,
        optimizer_kwargs={"lr": 0.01},
    )
    assert trainer.backend == "threading"
    results = trainer.train()
    assert len(results) == 2
    assert next(trainer.model.parameters()).dtype == torch.float32
