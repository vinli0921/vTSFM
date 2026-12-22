import threading
import time

import pytest

from vtsfm.gpu_lease import LEASE_ENV, TARGET_ENV, LeaseClient, LeaseCoordinator, client_from_environment


@pytest.fixture
def coordinator(tmp_path):
    instance = LeaseCoordinator(str(tmp_path / 'gpu.sock')).start()
    yield instance
    instance.close()


def _wait_for(predicate, timeout=5.):
    stop = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < stop, 'timed out'
        time.sleep(.005)


def test_waiting_steps_get_the_gpu_in_deadline_order(coordinator):
    holder = LeaseClient(coordinator.path, 50, name='holder')
    holder.acquire(deadline=0.)
    granted = []
    clients = {name: LeaseClient(coordinator.path, 50, name=name) for name in ('late', 'early', 'middle')}
    threads = [threading.Thread(target=lambda n=n, d=d: (clients[n].acquire(deadline=d), granted.append(n),
                                                         clients[n].release()))
               for n, d in (('late', 30.), ('early', 10.), ('middle', 20.))]
    for thread in threads:
        thread.start()
    _wait_for(lambda: len(coordinator._waiting) == 3)
    assert granted == []  # One holder at a time.
    holder.release()
    for thread in threads:
        thread.join(5)
    assert granted == ['early', 'middle', 'late']
    assert [name for _, name in coordinator.grants] == ['holder', 'early', 'middle', 'late']


def test_a_closed_connection_gives_back_its_lease(coordinator):
    crashed = LeaseClient(coordinator.path, 50)
    crashed.acquire()
    crashed.close()
    survivor = LeaseClient(coordinator.path, 50)
    done = threading.Event()
    threading.Thread(target=lambda: (survivor.acquire(), done.set())).start()
    assert done.wait(5)


def test_a_closed_waiter_leaves_the_queue(coordinator):
    holder = LeaseClient(coordinator.path, 50)
    holder.acquire()
    waiter = LeaseClient(coordinator.path, 50)
    waiter._socket.sendall(b'ACQ 1.0\n')
    _wait_for(lambda: len(coordinator._waiting) == 1)
    waiter.close()
    _wait_for(lambda: not coordinator._waiting)
    holder.release()
    assert len(coordinator.grants) == 1


def test_the_default_deadline_adds_the_model_target(coordinator):
    client = LeaseClient(coordinator.path, 250)
    before = time.monotonic()
    client.acquire()
    deadline, _ = coordinator.grants[0]
    assert before + .25 <= deadline <= time.monotonic() + .25


def test_two_holders_share_the_gpu(tmp_path):
    coordinator = LeaseCoordinator(str(tmp_path / 'gpu.sock'), holders=2).start()
    try:
        first, second = LeaseClient(coordinator.path, 50), LeaseClient(coordinator.path, 50)
        first.acquire()
        second.acquire()  # Would block with one holder.
        assert len(coordinator.grants) == 2
    finally:
        coordinator.close()


def test_environment_selects_the_lease(coordinator):
    assert client_from_environment({}) is None
    with pytest.raises(ValueError, match=TARGET_ENV):
        client_from_environment({LEASE_ENV: coordinator.path})
    with pytest.raises(ValueError, match='positive'):
        client_from_environment({LEASE_ENV: coordinator.path, TARGET_ENV: '0'})
    assert client_from_environment({LEASE_ENV: coordinator.path, TARGET_ENV: '70'}).target == pytest.approx(.07)
    with pytest.raises(ValueError):
        LeaseCoordinator('unused', holders=0)
