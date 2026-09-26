import pytest

from common.traci_access import reset_traci, set_traci
from tests.fake_traci import FakeTraci


@pytest.fixture(autouse=True)
def fake_traci(monkeypatch):
    fake = FakeTraci()
    set_traci(fake)
    yield fake
    reset_traci()