import pytest

from common.traci_access import reset_traci, set_traci
from tests.fake_traci import FakeTraci


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "real_traci: drive an actual SUMO process over TraCI instead of the fake",
    )


@pytest.fixture(autouse=True)
def fake_traci(request):
    """Inject FakeTraci by default so unit tests need no SUMO install.

    Tests that must exercise the genuine TraCI/SUMO path opt out with
    ``@pytest.mark.real_traci``. Without this opt-out such a test would
    silently run against the fake and report a meaningless pass.
    """
    if request.node.get_closest_marker("real_traci"):
        yield None
        return

    fake = FakeTraci()
    set_traci(fake)
    yield fake
    reset_traci()
