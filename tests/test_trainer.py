from rlc4aircraft.training.callbacks import EarlyStop


def test_early_stop_window_semantics():
    stop = EarlyStop()
    assert not any(stop(value) for value in (-200, -200, -200, -200, -49))
    assert not any(stop(-49) for _ in range(3))
    assert stop(-49)
    stop = EarlyStop()
    assert [stop(-50) for _ in range(5)] == [False, False, False, False, True]
