"""ComputeManager tests against the compute API in front of a real state store.

They run at two layers:

- lifecycle tests (:class:`TestComputeManager`) drive the real ``start()``
  loop, on a :class:`LocalProcessBackend` whose jobs are real compute service
  processes that register and claim Tasks
- the other tests run on a
  :class:`~alchemiscale.compute.testing.FakeComputeBackend`, standing in for
  each job's compute service through the API; the cycle tests (the other
  classes) drive ``cycle()`` directly, and ``test_validate_failure_exits``
  drives ``start()``

"""

from concurrent.futures import ThreadPoolExecutor
import datetime
from datetime import timedelta
import logging
from multiprocessing import Process
import signal
import threading
import time
from unittest.mock import MagicMock

from gufe import AlchemicalNetwork
import pytest

from alchemiscale.compute.backend import (
    ComputeBackend,
    FailureKind,
    Job,
    JobState,
    PermanentBackendError,
    TransientBackendError,
    make_job_name,
)
from alchemiscale.compute.client import AlchemiscaleComputeClient
from alchemiscale.compute.manager import ComputeManager
from alchemiscale.compute.settings import ComputeManagerSettings, ComputeServiceSettings
from alchemiscale.compute.testing import FakeComputeBackend
from alchemiscale.storage.models import (
    ComputeManagerState,
    ComputeManagerStatus,
    ComputeServiceID,
    JobRecordKind,
)
from alchemiscale.storage.statestore import Neo4jStore

from alchemiscale.tests.integration.compute.utils import get_compute_settings_override


class ComputeSetup:
    """The fixtures the tests share: the state store, a client for the
    compute API in front of it, and Tasks for the managers to find.

    Managers and their jobs' compute services use the compute API; tests set
    up and inspect state directly through ``n4js``, as the compute service
    tests do.

    """

    def __init__(
        self,
        n4js: Neo4jStore,
        compute_client: AlchemiscaleComputeClient,
        taskhub,
        tasks,
    ):
        self.n4js = n4js
        self.compute_client = compute_client
        self.taskhub = taskhub
        self.tasks = tasks
        self.services: dict[str, list[ComputeServiceID]] = {}

    def set_tasks(self, count: int):
        """Leave ``count`` Tasks for the managers to find."""
        self.n4js.cancel_tasks(self.tasks, self.taskhub)
        self.n4js.action_tasks(self.tasks[:count], self.taskhub)

    def register_service(self, job_name: str) -> ComputeServiceID:
        """Register a compute service for ``job_name``, as the job would,
        under the ID of its manager's registration."""
        compute_service_id = self.compute_client.register(
            ComputeServiceID.new_from_name(job_name),
            self.n4js.get_compute_manager_id(job_name.rsplit(".", 1)[0]),
        )
        self.services.setdefault(job_name, []).append(compute_service_id)
        return compute_service_id

    def deregister_services(self, job_name: str):
        """Deregister the compute services of ``job_name``."""
        for compute_service_id in self.services.pop(job_name, []):
            self.compute_client.deregister(compute_service_id)

    def fail_service(self, job_name: str):
        """Register a compute service for ``job_name`` that has failed too
        often to claim Tasks, for which the server tells its manager to skip
        until it deregisters."""
        compute_service_id = self.register_service(job_name)
        max_failures = (
            get_compute_settings_override().ALCHEMISCALE_COMPUTE_API_MAX_FAILURES
        )
        # as the server does for each failed result the service returns
        for _ in range(max_failures + 1):
            self.n4js.log_failure_compute_service(
                compute_service_id, datetime.datetime.now(tz=datetime.UTC)
            )


@pytest.fixture
def compute_setup(
    n4js_fresh,
    uvicorn_server,
    compute_client,
    single_scoped_credentialed_compute,
    scope_test,
    transformation,
):
    n4js_fresh.create_credentialed_entity(single_scoped_credentialed_compute)
    _, taskhub, _ = n4js_fresh.assemble_network(
        AlchemicalNetwork(edges=[transformation]), scope_test
    )
    tasks = n4js_fresh.create_tasks(
        [n4js_fresh.get_scoped_key(transformation, scope_test)] * 10
    )
    compute_setup = ComputeSetup(n4js_fresh, compute_client, taskhub, tasks)
    compute_setup.set_tasks(10)
    return compute_setup


def make_service_settings(
    compute_setup: ComputeSetup, **settings
) -> ComputeServiceSettings:
    """Settings for compute services authenticating as ``compute_setup``'s client."""
    client = compute_setup.compute_client
    settings = {
        "api_url": client.api_url,
        "identifier": client.identifier,
        "key": client.key,
        "name": "unused",
        "shared_basedir": "./shared",
        "scratch_basedir": "./scratch",
    } | settings
    return ComputeServiceSettings(**settings)


def make_manager(
    compute_setup: ComputeSetup,
    backend: ComputeBackend,
    name: str = "testmanager",
    service_settings: ComputeServiceSettings | None = None,
    register: bool = True,
    **settings,
) -> ComputeManager:
    """A ComputeManager running on ``backend`` against ``compute_setup``, registered
    unless ``register`` is False."""
    settings = {
        "name": name,
        "logfile": None,
        "max_compute_services": 4,
        "max_submit_per_cycle": 2,
        "sleep_interval": 1,
        "loglevel": "INFO",
    } | settings
    manager = ComputeManager(
        ComputeManagerSettings(**settings),
        service_settings or make_service_settings(compute_setup),
        backend,
    )
    if register:
        manager._register()
    return manager


def get_state(manager: ComputeManager) -> ComputeManagerState:
    return manager.client.get_status(manager.settings.name)["state"]


class LocalProcessBackend(ComputeBackend):
    """Runs each job as a local process running a compute service."""

    service_processes = {}
    exception = None
    service_max_time = None
    service_max_tasks = None

    def __init__(self, service_settings: ComputeServiceSettings):
        self.service_settings = service_settings
        self.submitted_at = {}

    def validate(self):
        pass

    def list_jobs(self):
        jobs = []
        for name, proc in LocalProcessBackend.service_processes.items():
            submitted_at = self.submitted_at[name]
            if proc.is_alive():
                state, ended_at = JobState.RUNNING, None
            else:
                state = JobState.SUCCEEDED if proc.exitcode == 0 else JobState.FAILED
                ended_at = datetime.datetime.now(tz=datetime.UTC)
            jobs.append(
                Job(
                    name=name,
                    state=state,
                    submitted_at=submitted_at,
                    started_at=submitted_at,
                    ended_at=ended_at,
                )
            )
        return jobs

    def submit(self, name):
        if exception := LocalProcessBackend.exception:
            raise exception

        # service lifetime limits live on the ComputeServiceSettings each
        # job's compute service runs with
        settings = self.service_settings.model_copy(
            update={
                "name": name,
                "compute_manager_id": self.compute_manager_id,
                "max_time": self.service_max_time or 10,
                "max_tasks": self.service_max_tasks or 2,
            }
        )
        proc = Process(
            target=LocalProcessBackend._create_compute_service, args=(settings,)
        )
        proc.start()
        LocalProcessBackend.service_processes[name] = proc
        self.submitted_at[name] = datetime.datetime.now(tz=datetime.UTC)
        # give the service time to register and claim tasks
        time.sleep(2)

    def remove(self, job):
        proc = LocalProcessBackend.service_processes.get(job.name)
        if proc is not None and proc.is_alive():
            proc.terminate()

    @staticmethod
    def _create_compute_service(service_settings):

        from alchemiscale.compute.service import SynchronousComputeService

        service = SynchronousComputeService(service_settings)

        # add signal handling
        for signame in {"SIGHUP", "SIGINT", "SIGTERM"}:

            def stop(*args, **kwargs):
                service.stop()
                raise KeyboardInterrupt()

            signal.signal(getattr(signal, signame), stop)

        try:
            service.start()
        except KeyboardInterrupt:
            pass


def spy_deregister(manager: ComputeManager) -> MagicMock:
    """Record calls to the manager client's ``deregister``.

    Registrations are shared and expire rather than being deleted, so
    whether the manager deregistered can't be seen in the state store.
    """
    deregister = MagicMock(wraps=manager.client.deregister)
    manager.client.deregister = deregister
    return deregister


class TestComputeManager:
    """The real ``start()`` loop, its jobs running real compute services."""

    @pytest.fixture
    def manager(self, compute_setup):
        # unregistered, so start() registers it; each service claims 2 Tasks
        service_settings = make_service_settings(compute_setup, claim_limit=2)
        return make_manager(
            compute_setup,
            LocalProcessBackend(service_settings),
            service_settings=service_settings,
            register=False,
            max_compute_services=2,
            max_submit_per_cycle=1,
            sleep_interval=3,
        )

    def setup_method(self):
        LocalProcessBackend.service_processes = {}
        LocalProcessBackend.exception = None
        LocalProcessBackend.service_max_time = None
        LocalProcessBackend.service_max_tasks = None

    def teardown_method(self):
        for proc in LocalProcessBackend.service_processes.values():
            proc.terminate()

    def test_manager_implementation(self, compute_setup, manager: ComputeManager):
        compute_setup.set_tasks(3)
        get_num_unclaimed_tasks = lambda: len(
            compute_setup.n4js.get_taskhub_unclaimed_tasks(compute_setup.taskhub)
        )

        assert get_num_unclaimed_tasks() == 3

        # first cycle should pick up 2 tasks with one compute service
        manager.start(max_cycles=1)
        assert get_num_unclaimed_tasks() == 1
        assert len(LocalProcessBackend.service_processes) == 1

        # second cycle should pick up last task with an additional compute service
        manager.start(max_cycles=1)
        assert get_num_unclaimed_tasks() == 0
        assert len(LocalProcessBackend.service_processes) == 2

        # an additional cycle should not create another service
        manager.start(max_cycles=1)
        assert get_num_unclaimed_tasks() == 0
        assert len(LocalProcessBackend.service_processes) == 2

    def test_runtime_failure(self, compute_setup, manager: ComputeManager):
        LocalProcessBackend.exception = RuntimeError("Unexpected failure in manager")

        with pytest.raises(RuntimeError):
            manager.start(max_cycles=1)

        query = """MATCH (cmr:ComputeManagerRegistration) RETURN cmr"""
        record = compute_setup.n4js.execute_query(query).records[0]["cmr"]
        assert record["status"] == ComputeManagerStatus.ERROR
        assert record["detail"] == "RuntimeError('Unexpected failure in manager')"

    def test_clear_error(self, compute_setup, manager: ComputeManager):
        LocalProcessBackend.exception = RuntimeError("Unexpected failure in manager")

        with pytest.raises(RuntimeError):
            manager.start(max_cycles=1)

        query = """
        MATCH (cmr:ComputeManagerRegistration {status: "ERROR"})
        RETURN cmr
        """

        assert compute_setup.n4js.execute_query(query).records
        manager.clear_error()
        assert not compute_setup.n4js.execute_query(query).records

    def test_manager_keyboard_interrupt(self, manager: ComputeManager, caplog):
        caplog.set_level(logging.INFO, logger=manager.logger.name)
        LocalProcessBackend.exception = KeyboardInterrupt
        deregister = spy_deregister(manager)

        manager.start(max_cycles=1)
        deregister.assert_called_once_with(manager.compute_manager_id)

        assert "Caught SIGINT/Keyboard interrupt" in caplog.text

    def test_not_registered(self, compute_setup, manager: ComputeManager, caplog):
        caplog.set_level(logging.INFO, logger=manager.logger.name)
        manager._register()

        # the registration is gone, as after it expired and was swept
        compute_setup.n4js.execute_query(
            "MATCH (cmr:ComputeManagerRegistration) DETACH DELETE cmr"
        )

        # the manager registers again, and carries on
        assert manager.cycle() is True
        assert "registering again" in caplog.text
        state = compute_setup.n4js.get_compute_manager_state(manager.compute_manager_id)
        assert state.registration.uuid == manager.compute_manager_id.uuid
        assert manager.service_settings.compute_manager_id == manager.compute_manager_id
        assert manager.cycle() is True

    def test_manager_interruptible_sleep(
        self,
        manager: ComputeManager,
        caplog,
        monkeypatch,
    ):
        caplog.set_level(logging.INFO, logger=manager.logger.name)

        # suppress the subprocess spawn. LocalProcessBackend.submit
        # forks a multiprocessing.Process; combined with the background
        # thread below, that makes this test fork from a multi-threaded
        # parent. POSIX fork only carries the calling thread, so locks held
        # by other threads (logging, requests pools, ...) are inherited as
        # held-with-no-owner in the child, which then deadlocks. That hung
        # the xdist worker on 3.11/3.13 (3.12 happens to miss it). The test
        # is about stop() interrupting the sleep, not about spawning, so
        # we cut the spawn path here. See PR #503 discussion.
        monkeypatch.setattr(manager.backend, "submit", lambda name: None)

        # use a long sleep interval; if the sleep were *not* interruptible,
        # stop() would not take effect until this elapsed and this test would
        # time out waiting on the thread to join
        manager.settings.sleep_interval = 300
        deregister = spy_deregister(manager)

        thread = threading.Thread(target=manager.start)
        thread.start()

        try:
            # wait until the manager has entered its (interruptible) sleep
            deadline = time.monotonic() + 30
            while "Sleeping for" not in caplog.text:
                assert time.monotonic() < deadline, "manager never reached its sleep"
                time.sleep(0.05)

            # interrupting the sleep should let start() return promptly rather
            # than blocking for the full sleep_interval
            interrupt_time = time.monotonic()
            manager.stop()
            thread.join(timeout=30)

            assert not thread.is_alive()
            assert (time.monotonic() - interrupt_time) < 30
            assert "Compute manager stopping." in caplog.text
        finally:
            manager.stop()
            thread.join(timeout=30)

        # the manager should have deregistered itself on the way out
        deregister.assert_called_once_with(manager.compute_manager_id)

    def test_manager_start_deregisters_if_interrupted_during_startup_setup(
        self,
        manager: ComputeManager,
        monkeypatch,
    ):
        """start() should deregister even if interrupted after registration.

        This simulates a signal/KeyboardInterrupt landing after the manager has
        registered, but before start() reaches the try/finally that normally
        performs deregistration.
        """
        interrupted = False

        def interrupt_after_registration():
            nonlocal interrupted
            interrupted = True
            raise KeyboardInterrupt

        monkeypatch.setattr(manager.int_sleep, "clear", interrupt_after_registration)
        deregister = spy_deregister(manager)

        try:
            manager.start(max_cycles=1)
        except KeyboardInterrupt:
            pass

        assert interrupted

        # This should fail without the fix: the manager registered, then the
        # simulated interrupt skipped the finally block, so the manager never
        # deregistered.
        deregister.assert_called_once_with(manager.compute_manager_id)


class BarrierBackend(FakeComputeBackend):
    """Holds each ``list_jobs`` until all parties have listed."""

    def __init__(self, parties, **kwargs):
        super().__init__(**kwargs)
        self.barrier = threading.Barrier(parties)

    def list_jobs(self):
        jobs = super().list_jobs()
        if self.barrier is not None:
            self.barrier.wait(timeout=30)
        return jobs


def run_concurrently(*calls):
    """Run each of ``calls`` in its own thread, starting together, and return
    their results, or the exceptions they raised."""
    barrier = threading.Barrier(len(calls))

    def run(call):
        barrier.wait(timeout=30)
        try:
            return call()
        except Exception as e:
            return e

    with ThreadPoolExecutor(len(calls)) as pool:
        return list(pool.map(run, calls))


def ago(**kwargs):
    return datetime.datetime.now(tz=datetime.UTC) - timedelta(**kwargs)


@pytest.fixture
def backend():
    return FakeComputeBackend()


@pytest.fixture
def manager(compute_setup, backend):
    return make_manager(compute_setup, backend)


def run_job(compute_setup, backend, name):
    """Start a job and register its compute service."""
    backend.start(name)
    compute_setup.register_service(name)


def finish_job(compute_setup, backend, name, failed=False):
    compute_setup.deregister_services(name)
    if failed:
        backend.fail(name)
    else:
        backend.succeed(name)


class TestSubmission:
    def test_submits_up_to_capacity(self, compute_setup, manager, backend):
        manager.cycle()
        assert len(backend.names(JobState.PENDING)) == 2

        # nothing is submitted while jobs are pending
        manager.cycle()
        assert len(backend.jobs) == 2

        for name in backend.names():
            run_job(compute_setup, backend, name)
        manager.cycle()
        assert len(backend.jobs) == 4

        # at capacity: a running job and its registered service count once
        for name in backend.names(JobState.PENDING):
            run_job(compute_setup, backend, name)
        manager.cycle()
        assert len(backend.jobs) == 4
        assert get_state(manager).registration.saturation == 1

    def test_no_submission_without_work(self, compute_setup, manager, backend, caplog):
        compute_setup.set_tasks(0)
        manager.cycle()
        assert not backend.jobs

        compute_setup.set_tasks(10)
        compute_setup.fail_service(make_job_name("testmanager"))
        manager.cycle()
        assert not backend.jobs
        assert "Received skip instruction" in caplog.text

    def test_job_names(self, manager, backend):
        manager.cycle()
        for name in backend.names():
            prefix, uuid_hex = name.rsplit(".", 1)
            assert prefix == "testmanager" and len(uuid_hex) == 32
        assert set(get_state(manager).records_of(JobRecordKind.ACTIVE)) == set(
            backend.names()
        )

    def test_full_queue(self, manager, backend, caplog):
        caplog.set_level(logging.INFO)
        backend.submit_error = TransientBackendError("QOSMaxSubmitJobPerUserLimit")
        assert manager.cycle()
        assert not backend.jobs
        assert "trying next cycle" in caplog.text

        backend.submit_error = None
        manager.cycle()
        assert len(backend.jobs) == 2


class TestMaintenance:
    """Maintenance runs every cycle, whatever the instruction."""

    @pytest.mark.parametrize("condition", ["no tasks", "skip", "no capacity"])
    def test_runs_every_cycle(self, compute_setup, manager, backend, condition):
        manager.cycle()
        names = backend.names()
        for name in names:
            run_job(compute_setup, backend, name)
        manager.cycle()

        match condition:
            case "no tasks":
                compute_setup.set_tasks(0)
            case "skip":
                compute_setup.fail_service(make_job_name("testmanager"))
            case "no capacity":
                manager.settings.max_compute_services = 1

        finish_job(compute_setup, backend, names[0])
        finish_job(compute_setup, backend, names[1], failed=True)
        manager.cycle()

        state = get_state(manager)
        assert set(names) <= set(state.records_of(JobRecordKind.HANDLED))
        assert set(state.records_of(JobRecordKind.FAILURE)) == {names[1]}
        assert state.registration.last_healthy_at is not None
        # finished jobs were removed
        assert set(names) <= set(backend.removed)

    def test_terminal_job_handled_once(self, compute_setup, caplog):
        # a backend like SLURM keeps reporting finished jobs
        caplog.set_level(logging.INFO)
        backend = FakeComputeBackend(finished_job_lookback=timedelta(days=7))
        manager = make_manager(compute_setup, backend, max_submit_per_cycle=1)

        manager.cycle()
        compute_setup.set_tasks(0)
        (ok,) = backend.names()
        run_job(compute_setup, backend, ok)
        manager.cycle()
        finish_job(compute_setup, backend, ok)

        compute_setup.set_tasks(10)
        manager.cycle()
        compute_setup.set_tasks(0)
        (failed,) = set(backend.names()) - {ok}
        run_job(compute_setup, backend, failed)
        manager.cycle()
        finish_job(compute_setup, backend, failed, failed=True)

        for _ in range(4):
            manager.cycle()

        # both are still listed, and each was handled once
        assert {ok, failed} <= set(backend.names())
        assert caplog.text.count(f"Job '{ok}' succeeded") == 1
        assert caplog.text.count(f"Job '{failed}' failed") == 1

        state = get_state(manager)
        assert list(state.records_of(JobRecordKind.FAILURE)) == [failed]
        healthy_at = state.registration.last_healthy_at
        assert healthy_at == backend.jobs[ok].ended_at

    def test_handled_records_pruned(self, compute_setup):
        backend = FakeComputeBackend(finished_job_lookback=timedelta(hours=1))
        manager = make_manager(compute_setup, backend, max_submit_per_cycle=1)
        manager.cycle()
        (name,) = backend.names()
        run_job(compute_setup, backend, name)
        manager.cycle()
        finish_job(compute_setup, backend, name)
        compute_setup.set_tasks(0)
        manager.cycle()
        assert name in get_state(manager).records_of(JobRecordKind.HANDLED)

        # once the job ended longer ago than the lookback, the backend no
        # longer reports it, and its record is dropped
        compute_setup.n4js.execute_query(
            """
            MATCH (r:ComputeManagerJobRecord {kind: "handled"})
            SET r.ended_at = datetime($ended_at)
            """,
            ended_at=ago(hours=2).isoformat(),
        )
        backend.vanish(name)
        manager.cycle()
        assert not get_state(manager).records_of(JobRecordKind.HANDLED)

    def test_removed_job_record_dropped(self, compute_setup, manager, backend):
        manager.cycle()
        name = backend.names()[0]
        run_job(compute_setup, backend, name)
        manager.cycle()
        finish_job(compute_setup, backend, name)
        compute_setup.set_tasks(0)
        manager.cycle()
        assert name not in backend.jobs
        assert name in get_state(manager).records_of(JobRecordKind.HANDLED)

        manager.cycle()
        assert name not in get_state(manager).records_of(JobRecordKind.HANDLED)

    def test_vanished_job(self, compute_setup, manager, backend, caplog):
        manager.cycle()
        name = backend.names()[0]
        run_job(compute_setup, backend, name)
        compute_setup.set_tasks(0)
        manager.cycle()
        before = get_state(manager)

        compute_setup.deregister_services(name)
        backend.vanish(name)
        manager.cycle()
        manager.cycle()

        after = get_state(manager)
        assert caplog.text.count(f"Job '{name}' disappeared") == 1
        assert not after.records_of(JobRecordKind.FAILURE)
        assert after.registration.last_healthy_at == before.registration.last_healthy_at

    def test_relisted_job_kept(self, compute_setup, manager, backend, caplog):
        # a live job missing from one listing, as when SLURM's accounting
        # lags, is taken to have disappeared, but isn't cancelled when it
        # comes back
        manager.cycle()
        name = backend.names()[0]
        run_job(compute_setup, backend, name)
        compute_setup.set_tasks(0)
        manager.cycle()

        job = backend.jobs.pop(name)
        manager.cycle()
        assert name in get_state(manager).records_of(JobRecordKind.HANDLED)

        backend.jobs[name] = job
        manager.cycle()
        assert name in backend.jobs
        assert "listed again" in caplog.text

        manager.cycle()
        state = get_state(manager)
        assert name not in state.records_of(JobRecordKind.HANDLED)
        assert name in state.records_of(JobRecordKind.ACTIVE)

    def test_relisted_terminal_job_handled(self, compute_setup, manager, backend):
        # a job taken to have disappeared that is listed again in a terminal
        # state has its outcome handled as usual
        manager.cycle()
        name = backend.names()[0]
        compute_setup.set_tasks(0)

        job = backend.jobs.pop(name)
        manager.cycle()
        assert name in get_state(manager).records_of(JobRecordKind.HANDLED)

        backend.jobs[name] = job
        backend.fail(name)
        manager.cycle()
        state = get_state(manager)
        assert name in state.records_of(JobRecordKind.FAILURE)
        assert name in state.records_of(JobRecordKind.HANDLED)
        assert name not in backend.jobs

    @pytest.mark.parametrize("relisted", [JobState.RUNNING, JobState.SUCCEEDED])
    def test_relisted_job_keeps_registered(
        self, compute_setup, manager, backend, relisted
    ):
        # the disappearance's HANDLED record replaced the job's REGISTERED
        # record, and the server doesn't record its service again while it is
        # handled; a relisted job keeps the fact that it registered
        manager.cycle()
        name = backend.names()[0]
        backend.start(name, started_at=ago(hours=1))
        compute_setup.register_service(name)
        compute_setup.set_tasks(0)
        manager.cycle()
        compute_setup.deregister_services(name)

        job = backend.jobs.pop(name)
        manager.cycle()
        assert name not in get_state(manager).records_of(JobRecordKind.REGISTERED)

        backend.jobs[name] = job
        if relisted == JobState.SUCCEEDED:
            backend.succeed(name)
        manager.cycle()
        manager.cycle()

        state = get_state(manager)
        assert not state.records_of(JobRecordKind.UNREGISTERED)
        assert not state.records_of(JobRecordKind.FAILURE)
        if relisted == JobState.RUNNING:
            assert name in state.records_of(JobRecordKind.REGISTERED)
            assert name in backend.jobs
        else:
            assert state.registration.last_healthy_at == job.ended_at

    def test_ended_before_registration(self, compute_setup, caplog):
        # a backend like SLURM keeps listing jobs that ended before the
        # registration expired and was replaced; their outcomes belong to the
        # old registration
        caplog.set_level(logging.INFO)
        backend = FakeComputeBackend(finished_job_lookback=timedelta(days=7))
        manager = make_manager(compute_setup, backend)
        manager.cycle()
        failed, succeeded = backend.names()
        backend.fail(failed)
        backend.succeed(succeeded)

        compute_setup.n4js.execute_query("""
            MATCH (n:ComputeManagerRegistration)
            OPTIONAL MATCH (n)-[:RECORDS]->(r)
            DETACH DELETE n, r
            """)
        compute_setup.set_tasks(0)
        manager.cycle()
        manager.cycle()

        state = get_state(manager)
        assert {failed, succeeded} <= set(state.records_of(JobRecordKind.HANDLED))
        assert not state.records_of(JobRecordKind.FAILURE)
        assert state.registration.last_healthy_at is None
        assert f"Job '{failed}' failed" not in caplog.text
        assert "never seen registered" not in caplog.text

    def test_untracked_registered_forgotten(self, compute_setup, manager, backend):
        # the server records a service under one of the manager's job names
        # that no job of the manager's runs, such as one started by hand
        manager.cycle()
        tracked = backend.names()[0]
        run_job(compute_setup, backend, tracked)
        untracked = make_job_name("testmanager")
        compute_setup.register_service(untracked)
        compute_setup.set_tasks(0)
        manager.cycle()
        registered = set(get_state(manager).records_of(JobRecordKind.REGISTERED))
        assert registered == {tracked, untracked}

        # once older than the registration grace period, the untracked
        # service's record is forgotten
        compute_setup.n4js.execute_query(
            """
            MATCH (r:ComputeManagerJobRecord {kind: "registered"})
            SET r.at = datetime($at)
            """,
            at=ago(minutes=5).isoformat(),
        )
        manager.cycle()
        registered = set(get_state(manager).records_of(JobRecordKind.REGISTERED))
        assert registered == {tracked}

    def test_registered_between_cycles(self, compute_setup, manager, backend):
        # a service that registers and finishes between two cycles is still
        # a sign of health
        manager.cycle()
        name = backend.names()[0]
        run_job(compute_setup, backend, name)
        finish_job(compute_setup, backend, name)
        ended_at = backend.jobs[name].ended_at
        manager.cycle()
        assert get_state(manager).registration.last_healthy_at == ended_at

    def test_infrastructure_failure(self, compute_setup, manager, backend):
        manager.cycle()
        name = backend.names()[0]
        backend.fail(name, FailureKind.INFRASTRUCTURE, "preempted")
        manager.cycle()
        (record,) = get_state(manager).records_of(JobRecordKind.FAILURE).values()
        assert record.failure_kind == "INFRASTRUCTURE"
        assert record.reason == "before its compute service registered: preempted"

    def test_failure_after_registering(self, compute_setup, manager, backend):
        manager.cycle()
        name = backend.names()[0]
        run_job(compute_setup, backend, name)
        manager.cycle()
        backend.fail(name, reason="exit code 1")
        manager.cycle()
        (record,) = get_state(manager).records_of(JobRecordKind.FAILURE).values()
        assert record.reason == "after its compute service registered: exit code 1"

    def test_succeeded_without_registering(
        self, compute_setup, manager, backend, caplog
    ):
        manager.cycle()
        name = backend.names()[0]
        backend.succeed(name)
        manager.cycle()
        assert get_state(manager).registration.last_healthy_at is None
        assert "never seen registered" in caplog.text

    def test_remove_retried(self, compute_setup, manager, backend):
        manager.cycle()
        name = backend.names()[0]
        backend.fail(name)
        backend.remove_error = TransientBackendError("API timeout")
        manager.cycle()
        assert name in backend.jobs

        backend.remove_error = None
        manager.cycle()
        assert name not in backend.jobs
        assert len(get_state(manager).records_of(JobRecordKind.FAILURE)) == 1

    def test_list_jobs_fails(self, manager, backend, caplog):
        before = get_state(manager).registration.last_status_update
        backend.list_error = TransientBackendError("slurmctld restarting")
        assert manager.cycle()
        assert not backend.jobs
        assert "skipping maintenance" in caplog.text
        # status is still posted, which keeps the registration alive
        assert get_state(manager).registration.last_status_update > before

    def test_registration_lost_before_posting(self, compute_setup, manager, backend):
        manager.cycle()
        name = backend.names()[0]
        backend.fail(name)

        # the registration expires during the cycle
        list_jobs = backend.list_jobs

        def expire():
            compute_setup.n4js.execute_query(
                "MATCH (n:ComputeManagerRegistration) DETACH DELETE n"
            )
            return list_jobs()

        backend.list_jobs = expire
        old_id = manager.compute_manager_id
        assert manager.cycle()
        # the outcome wasn't stored, so the job is kept to handle again
        assert name in backend.jobs
        assert manager.compute_manager_id != old_id

        backend.list_jobs = list_jobs
        manager.cycle()
        assert name not in backend.jobs
        assert name in get_state(manager).records_of(JobRecordKind.FAILURE)

    def test_adopts_replaced_registration(self, compute_setup, manager, backend):
        # another instance replaced the expired registration
        compute_setup.n4js.execute_query(
            "MATCH (n:ComputeManagerRegistration) DETACH DELETE n"
        )
        other = make_manager(compute_setup, FakeComputeBackend())
        manager.cycle()
        assert manager.compute_manager_id == other.compute_manager_id
        assert backend.compute_manager_id == other.compute_manager_id


class TestRegistrationCheck:
    def test_pending_jobs_not_checked(self, manager, backend):
        manager.cycle()
        backend.jobs[backend.names()[0]].submitted_at = ago(hours=5)
        manager.cycle()
        assert not get_state(manager).records_of(JobRecordKind.UNREGISTERED)

    def test_grace_counted_from_start(self, manager, backend):
        manager.cycle()
        name = backend.names()[0]
        # queued for hours, but only just started
        backend.jobs[name].submitted_at = ago(hours=5)
        backend.start(name)
        manager.cycle()
        assert not get_state(manager).records_of(JobRecordKind.UNREGISTERED)

    def test_flagged_after_two_checks(self, compute_setup, manager, backend):
        manager.settings.registration_grace_period = 60
        manager.cycle()
        name = backend.names()[0]
        backend.start(name, started_at=ago(minutes=5))

        # first check: recorded, checked again next cycle
        manager.cycle()
        state = get_state(manager)
        assert name in state.records_of(JobRecordKind.UNREGISTERED)
        assert name in backend.jobs

        # a second check within the grace period of the first does nothing
        manager.cycle()
        assert name in backend.jobs

        # once the checks span the grace period, the job is failed and removed
        compute_setup.n4js.execute_query(
            """
            MATCH (r:ComputeManagerJobRecord {job_name: $name, kind: "unregistered"})
            SET r.at = datetime($at)
            """,
            name=name,
            at=ago(minutes=2).isoformat(),
        )
        compute_setup.set_tasks(0)
        manager.cycle()
        state = get_state(manager)
        assert name not in backend.jobs
        (record,) = state.records_of(JobRecordKind.FAILURE).values()
        assert record.failure_kind == "WORKLOAD"
        assert "without its compute service registering" in record.reason
        assert name in state.records_of(JobRecordKind.HANDLED)

    def test_failed_job_kept_off_capacity(
        self, compute_setup, manager, backend, caplog
    ):
        # a job failed by the check, which the backend still lists after its
        # FAILURE record is pruned, stays handled until it's removed
        manager.settings.registration_grace_period = 60
        manager.cycle()
        compute_setup.set_tasks(0)
        bad, good = backend.names()
        backend.start(bad, started_at=ago(minutes=5))
        run_job(compute_setup, backend, good)
        manager.cycle()

        def backdate_check():
            compute_setup.n4js.execute_query(
                """
                MATCH (r:ComputeManagerJobRecord {job_name: $name, kind: "unregistered"})
                SET r.at = datetime($at)
                """,
                name=bad,
                at=ago(minutes=2).isoformat(),
            )

        backdate_check()
        backend.remove_error = TransientBackendError("API timeout")
        manager.cycle()
        assert bad in get_state(manager).records_of(JobRecordKind.FAILURE)

        # another job's success prunes the failure
        finish_job(compute_setup, backend, good)
        manager.cycle()
        assert not get_state(manager).records_of(JobRecordKind.FAILURE)

        # it isn't counted as active, nor failed again
        manager.cycle()
        state = get_state(manager)
        assert bad not in state.records_of(JobRecordKind.ACTIVE)
        assert bad in state.records_of(JobRecordKind.HANDLED)
        backdate_check()
        manager.cycle()
        assert caplog.text.count(f"Job '{bad}' is running since") == 1

        backend.remove_error = None
        manager.cycle()
        assert bad not in backend.jobs

    def test_registering_clears_check(self, compute_setup, manager, backend):
        manager.cycle()
        name = backend.names()[0]
        backend.start(name, started_at=ago(minutes=5))
        manager.cycle()
        assert name in get_state(manager).records_of(JobRecordKind.UNREGISTERED)

        compute_setup.register_service(name)
        manager.cycle()
        state = get_state(manager)
        assert name not in state.records_of(JobRecordKind.UNREGISTERED)
        assert name in state.records_of(JobRecordKind.REGISTERED)

    def test_end_of_life_not_flagged(self, compute_setup, manager, backend):
        # a job whose service registered and has deregistered, but which the
        # batch system still reports running, is ending, not failing
        manager.cycle()
        name = backend.names()[0]
        backend.start(name, started_at=ago(hours=1))
        compute_setup.register_service(name)
        manager.cycle()
        compute_setup.deregister_services(name)
        for _ in range(3):
            manager.cycle()
        assert not get_state(manager).records_of(JobRecordKind.UNREGISTERED)
        assert name in backend.jobs


class TestConcurrentInstances:
    def test_shared_capacity(self, compute_setup, backend):
        # instances cycling in turn see each other's jobs, and share capacity
        # exactly
        managers = [make_manager(compute_setup, backend) for _ in range(2)]
        assert managers[0].compute_manager_id == managers[1].compute_manager_id

        max_services = managers[0].settings.max_compute_services

        for _ in range(5):
            for manager in managers:
                manager.cycle()
                for name in backend.names(JobState.PENDING):
                    run_job(compute_setup, backend, name)
                assert len(backend.jobs) <= max_services

        assert len(backend.jobs) == max_services

    def test_simultaneous_reads(self, compute_setup):
        # both instances read the state and list jobs before either submits:
        # the overshoot is bounded by one cycle's submissions per extra
        # instance, and corrected as surplus services find no work
        backend = BarrierBackend(parties=2)
        managers = [make_manager(compute_setup, backend) for _ in range(2)]
        for manager in managers:
            manager.settings.max_compute_services = 2

        assert run_concurrently(*(manager.cycle for manager in managers)) == [True] * 2
        assert len(backend.jobs) == 4

        # once they see each other's jobs, neither submits more
        backend.barrier = None
        for name in backend.names():
            run_job(compute_setup, backend, name)
        for manager in managers:
            manager.cycle()
        assert len(backend.jobs) == 4

    def test_terminal_job_handled_once_across_instances(
        self, compute_setup, backend, caplog
    ):
        caplog.set_level(logging.INFO)
        backend.finished_job_lookback = timedelta(days=7)
        managers = [make_manager(compute_setup, backend) for _ in range(2)]
        managers[0].cycle()
        name = backend.names()[0]
        run_job(compute_setup, backend, name)
        managers[1].cycle()
        finish_job(compute_setup, backend, name, failed=True)

        compute_setup.set_tasks(0)
        for _ in range(3):
            for manager in managers:
                manager.cycle()

        assert caplog.text.count(f"Job '{name}' failed") == 1
        assert len(get_state(managers[0]).records_of(JobRecordKind.FAILURE)) == 1


def test_validate_failure_exits(compute_setup):
    backend = FakeComputeBackend(
        validate_error=PermanentBackendError("partition 'gpu' doesn't exist")
    )
    manager = make_manager(compute_setup, backend)
    with pytest.raises(PermanentBackendError):
        manager.start(max_cycles=1)
