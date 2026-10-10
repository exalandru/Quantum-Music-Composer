import pytest

from qmc.engines import acestep_patches as patches
from qmc.engines.base import Cancelled, Run


def test_tracked_tqdm_reports_each_step_and_cancels_between_steps():
    steps = []
    run = Run(lambda _text: None, lambda i, total: steps.append((i, total)))
    patches.active_run = run
    got = []
    try:
        for item in patches.tracked_tqdm(range(5), disable=True):
            got.append(item)
            if item == 2:
                run.cancel()
    except Exception:
        pytest.fail("a cancellation must not be an Exception: the library would re-run the song on PyTorch")
    except Cancelled:
        pass
    finally:
        patches.active_run = None
    assert got == [0, 1, 2]
    assert steps == [(0, 5), (1, 5), (2, 5)]


def test_tracked_tqdm_without_a_run_is_just_tqdm():
    patches.active_run = None
    assert list(patches.tracked_tqdm(range(3), disable=True)) == [0, 1, 2]
