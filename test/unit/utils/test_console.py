import io
import time

import gpytorch
import pytest
import torch

from gpplus.models import GPR
from gpplus.training.trainer import GPTrainer
from gpplus.training.trainer_utils import run_parallel_initializations
from gpplus.utils import RestartProgress, Spinner


class FakeTerminal(io.StringIO):
    """A stream that claims to be an interactive terminal."""

    encoding = "utf-8"

    def isatty(self):
        return True


def _slow_run(run_index, device):
    # Later runs finish first, so finishing order differs from run order.
    time.sleep(0.05 * (4 - run_index))
    return {"run_index": run_index, "loss": float(run_index), "state_dict": {}}


def test_spinner_animates_and_clears_line_on_terminal():
    out = FakeTerminal()
    with Spinner("Fitting", stream=out, interval=0.01):
        time.sleep(0.1)
    text = out.getvalue()
    assert text.count("\r") > 3  # redrawn in place several times
    assert text.endswith("Fitting: done in 00:00\n")


def test_spinner_prints_plain_lines_when_not_a_terminal():
    out = io.StringIO()
    with Spinner("Fitting", stream=out, interval=0.01):
        time.sleep(0.05)
    assert out.getvalue() == "Fitting...\nFitting: done in 00:00\n"  # no frames, no carriage returns


def test_spinner_clears_and_reraises_on_error():
    out = FakeTerminal()
    with pytest.raises(RuntimeError):
        with Spinner("Fitting", stream=out, interval=0.01):
            raise RuntimeError("boom")
    assert "Fitting: failed after" in out.getvalue()


def test_disabled_spinner_writes_nothing():
    out = FakeTerminal()
    with RestartProgress(4, stream=out, enabled=False) as bar:
        bar.update({"loss": 1.0})
    assert out.getvalue() == ""


def test_restart_progress_counts_and_tracks_best_loss():
    out = io.StringIO()
    with RestartProgress(3, stream=out) as bar:
        bar.update({"loss": 2.5})
        bar.update({"loss": None, "error": "nan"})
        bar.update({"loss": -1.25})
    lines = out.getvalue().splitlines()
    assert lines[0] == "Training: 3 restarts started"
    assert lines[1] == "Training: restart 1/3 finished | best loss 2.5000"  # StringIO has no encoding: ASCII
    assert "2/3" in lines[2] and "1 failed" in lines[2]
    assert "3/3 restarts finished" in lines[-1] and "best loss -1.2500" in lines[-1]


def test_restart_progress_ascii_fallback():
    class AsciiTerminal(FakeTerminal):
        encoding = "ascii"

    out = AsciiTerminal()
    with RestartProgress(2, stream=out, interval=0.01) as bar:
        bar.update({"loss": 1.0})
        time.sleep(0.03)
    out.getvalue().encode("ascii")  # nothing a cp1252/ascii console can't print
    assert "[##########----------]" in out.getvalue()


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_parallel_runs_report_each_result_and_keep_run_order(n_jobs):
    seen = []
    results = run_parallel_initializations(4, torch.device("cpu"), _slow_run, n_jobs=n_jobs, on_result=seen.append)
    assert [r["run_index"] for r in results] == [0, 1, 2, 3]
    assert sorted(r["run_index"] for r in seen) == [0, 1, 2, 3]


def test_trainer_progress_with_parallel_restarts(capsys):
    torch.manual_seed(0)
    x = torch.linspace(0, 1, 12)
    y = torch.sin(6 * x) + 0.05 * torch.randn(12)
    model = GPR(x, y, gpytorch.likelihoods.GaussianLikelihood())
    trainer = GPTrainer(model, num_inits=4, n_jobs=2, seed=0, progress=True)
    results = trainer.train()
    err = capsys.readouterr().err
    assert [r["run_index"] for r in results] == [0, 1, 2, 3]
    assert "Training: 4 restarts started" in err
    assert "4/4 restarts finished" in err
