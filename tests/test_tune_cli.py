import pytest

from O2GPU_autotuner.tune import parse_time_budget, resolve_trials


@pytest.mark.parametrize("text, seconds", [
    ("30", 30 * 60),
    ("30m", 30 * 60),
    ("90m", 90 * 60),
    ("1h", 3600),
    ("2h30m", 2 * 3600 + 30 * 60),
    ("2h0m", 2 * 3600),
    ("1:30", 3600 + 30 * 60),
    ("0:05", 5 * 60),
    (" 2H30M ", 2 * 3600 + 30 * 60),
])
def test_parse_time_budget(text, seconds):
    assert parse_time_budget(text) == seconds


@pytest.mark.parametrize("text", ["", "h", "m", "abc", "1d", "30s", "1:30:00", "-5m", "1.5h"])
def test_parse_time_budget_rejects(text):
    with pytest.raises(ValueError):
        parse_time_budget(text)


def _no_estimate():
    raise AssertionError("estimate() must not run when --trials is given")


def test_resolve_trials_explicit_trials_default_startup():
    assert resolve_trials(100, None, _no_estimate) == (100, 15)


def test_resolve_trials_explicit_startup_kept():
    assert resolve_trials(100, 30, _no_estimate) == (100, 30)


def test_resolve_trials_estimates_when_trials_missing():
    assert resolve_trials(None, None, lambda: 40) == (40, 6)


def test_resolve_trials_clamps_startup(capsys):
    # Regression: the clamp used to be overwritten by the raw --startup value.
    assert resolve_trials(10, 50, _no_estimate) == (10, 2)
    assert "adjusting startup to 2" in capsys.readouterr().out


@pytest.mark.parametrize("trials", [1, 2, 4])
def test_resolve_trials_startup_at_least_one(trials):
    _, startup = resolve_trials(trials, None, _no_estimate)
    assert startup == 1
    _, startup = resolve_trials(trials, 99, _no_estimate)
    assert startup == 1
