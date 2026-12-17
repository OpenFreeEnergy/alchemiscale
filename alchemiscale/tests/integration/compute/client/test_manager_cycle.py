"""ComputeManager's reconcile cycle, run on a fake backend against the compute
API in front of a real state store."""

from concurrent.futures import ThreadPoolExecutor
import datetime
from datetime import timedelta
import logging
import threading

from gufe import AlchemicalNetwork
import pytest

from alchemiscale.compute.backend import (
    FailureKind,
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
    ComputeServiceID,
    JobRecordKind,
)
from alchemiscale.storage.statestore import Neo4jStore

from alchemiscale.tests.integration.compute.utils import get_compute_settings_override


class Server:
    """The compute API in front of the test state store, holding Tasks for
    the managers to find.

    Managers and their jobs' compute services talk to it through the API;
    tests set up and inspect what is stored behind it through ``n4js``.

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
def server(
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
    server = Server(n4js_fresh, compute_client, taskhub, tasks)
    server.set_tasks(10)
    return server


def make_manager(
    server: Server,
    backend: FakeComputeBackend,
    name: str = "testmanager",
    **settings,
) -> ComputeManager:
    """A ComputeManager running on ``backend`` against ``server``, registered."""
    settings = {
        "name": name,
        "logfile": None,
        "max_compute_services": 4,
        "max_submit_per_cycle": 2,
        "sleep_interval": 1,
        "loglevel": "INFO",
    } | settings
    client = server.compute_client
    service_settings = ComputeServiceSettings(
        api_url=client.api_url,
        identifier=client.identifier,
        key=client.key,
        name="unused",
        shared_basedir="./shared",
        scratch_basedir="./scratch",
    )
    manager = ComputeManager(
        ComputeManagerSettings(**settings), service_settings, backend
    )
    manager._register()
    return manager


def get_state(manager: ComputeManager) -> ComputeManagerState:
    return manager.client.get_status(manager.settings.name)["state"]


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
def manager(server, backend):
    return make_manager(server, backend)


def run_job(server, backend, name):
    """Start a job and register its compute service."""
    backend.start(name)
    server.register_service(name)


def finish_job(server, backend, name, failed=False):
    server.deregister_services(name)
    if failed:
        backend.fail(name)
    else:
        backend.succeed(name)


class TestSubmission:
    def test_submits_up_to_capacity(self, server, manager, backend):
        manager.cycle()
        assert len(backend.names(JobState.PENDING)) == 2

        # nothing is submitted while jobs are pending
        manager.cycle()
        assert len(backend.jobs) == 2

        for name in backend.names():
            run_job(server, backend, name)
        manager.cycle()
        assert len(backend.jobs) == 4

        # at capacity: a running job and its registered service count once
        for name in backend.names(JobState.PENDING):
            run_job(server, backend, name)
        manager.cycle()
        assert len(backend.jobs) == 4
        assert get_state(manager).registration.saturation == 1

    def test_no_submission_without_work(self, server, manager, backend, caplog):
        server.set_tasks(0)
        manager.cycle()
        assert not backend.jobs

        server.set_tasks(10)
        server.fail_service(make_job_name("testmanager"))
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
    def test_runs_every_cycle(self, server, manager, backend, condition):
        manager.cycle()
        names = backend.names()
        for name in names:
            run_job(server, backend, name)
        manager.cycle()

        match condition:
            case "no tasks":
                server.set_tasks(0)
            case "skip":
                server.fail_service(make_job_name("testmanager"))
            case "no capacity":
                manager.settings.max_compute_services = 1

        finish_job(server, backend, names[0])
        finish_job(server, backend, names[1], failed=True)
        manager.cycle()

        state = get_state(manager)
        assert set(names) <= set(state.records_of(JobRecordKind.HANDLED))
        assert set(state.records_of(JobRecordKind.FAILURE)) == {names[1]}
        assert state.registration.last_healthy_at is not None
        # finished jobs were removed
        assert set(names) <= set(backend.removed)

    def test_terminal_job_handled_once(self, server, caplog):
        # a backend like SLURM keeps reporting finished jobs
        caplog.set_level(logging.INFO)
        backend = FakeComputeBackend(finished_job_lookback=timedelta(days=7))
        manager = make_manager(server, backend, max_submit_per_cycle=1)

        manager.cycle()
        server.set_tasks(0)
        (ok,) = backend.names()
        run_job(server, backend, ok)
        manager.cycle()
        finish_job(server, backend, ok)

        server.set_tasks(10)
        manager.cycle()
        server.set_tasks(0)
        (failed,) = set(backend.names()) - {ok}
        run_job(server, backend, failed)
        manager.cycle()
        finish_job(server, backend, failed, failed=True)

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

    def test_handled_records_pruned(self, server):
        backend = FakeComputeBackend(finished_job_lookback=timedelta(hours=1))
        manager = make_manager(server, backend, max_submit_per_cycle=1)
        manager.cycle()
        (name,) = backend.names()
        run_job(server, backend, name)
        manager.cycle()
        finish_job(server, backend, name)
        server.set_tasks(0)
        manager.cycle()
        assert name in get_state(manager).records_of(JobRecordKind.HANDLED)

        # once the job ended longer ago than the lookback, the backend no
        # longer reports it, and its record is dropped
        server.n4js.execute_query(
            """
            MATCH (r:ComputeManagerJobRecord {kind: "handled"})
            SET r.ended_at = datetime($ended_at)
            """,
            ended_at=ago(hours=2).isoformat(),
        )
        backend.vanish(name)
        manager.cycle()
        assert not get_state(manager).records_of(JobRecordKind.HANDLED)

    def test_removed_job_record_dropped(self, server, manager, backend):
        manager.cycle()
        name = backend.names()[0]
        run_job(server, backend, name)
        manager.cycle()
        finish_job(server, backend, name)
        server.set_tasks(0)
        manager.cycle()
        assert name not in backend.jobs
        assert name in get_state(manager).records_of(JobRecordKind.HANDLED)

        manager.cycle()
        assert name not in get_state(manager).records_of(JobRecordKind.HANDLED)

    def test_vanished_job(self, server, manager, backend, caplog):
        manager.cycle()
        name = backend.names()[0]
        run_job(server, backend, name)
        server.set_tasks(0)
        manager.cycle()
        before = get_state(manager)

        server.deregister_services(name)
        backend.vanish(name)
        manager.cycle()
        manager.cycle()

        after = get_state(manager)
        assert caplog.text.count(f"Job '{name}' disappeared") == 1
        assert not after.records_of(JobRecordKind.FAILURE)
        assert after.registration.last_healthy_at == before.registration.last_healthy_at

    def test_relisted_job_kept(self, server, manager, backend, caplog):
        # a live job missing from one listing, as when SLURM's accounting
        # lags, is taken to have disappeared, but isn't cancelled when it
        # comes back
        manager.cycle()
        name = backend.names()[0]
        run_job(server, backend, name)
        server.set_tasks(0)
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

    def test_relisted_terminal_job_handled(self, server, manager, backend):
        # a job taken to have disappeared that is listed again in a terminal
        # state has its outcome handled as usual
        manager.cycle()
        name = backend.names()[0]
        server.set_tasks(0)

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
    def test_relisted_job_keeps_registered(self, server, manager, backend, relisted):
        # the disappearance's HANDLED record replaced the job's REGISTERED
        # record, and the server doesn't record its service again while it is
        # handled; a relisted job keeps the fact that it registered
        manager.cycle()
        name = backend.names()[0]
        backend.start(name, started_at=ago(hours=1))
        server.register_service(name)
        server.set_tasks(0)
        manager.cycle()
        server.deregister_services(name)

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

    def test_ended_before_registration(self, server, caplog):
        # a backend like SLURM keeps listing jobs that ended before the
        # registration expired and was replaced; their outcomes belong to the
        # old registration
        caplog.set_level(logging.INFO)
        backend = FakeComputeBackend(finished_job_lookback=timedelta(days=7))
        manager = make_manager(server, backend)
        manager.cycle()
        failed, succeeded = backend.names()
        backend.fail(failed)
        backend.succeed(succeeded)

        server.n4js.execute_query("""
            MATCH (n:ComputeManagerRegistration)
            OPTIONAL MATCH (n)-[:RECORDS]->(r)
            DETACH DELETE n, r
            """)
        server.set_tasks(0)
        manager.cycle()
        manager.cycle()

        state = get_state(manager)
        assert {failed, succeeded} <= set(state.records_of(JobRecordKind.HANDLED))
        assert not state.records_of(JobRecordKind.FAILURE)
        assert state.registration.last_healthy_at is None
        assert f"Job '{failed}' failed" not in caplog.text
        assert "never seen registered" not in caplog.text

    def test_untracked_registered_forgotten(self, server, manager, backend):
        # the server records a service under one of the manager's job names
        # that no job of the manager's runs, such as one started by hand
        manager.cycle()
        tracked = backend.names()[0]
        run_job(server, backend, tracked)
        untracked = make_job_name("testmanager")
        server.register_service(untracked)
        server.set_tasks(0)
        manager.cycle()
        registered = set(get_state(manager).records_of(JobRecordKind.REGISTERED))
        assert registered == {tracked, untracked}

        # once older than the registration grace period, the untracked
        # service's record is forgotten
        server.n4js.execute_query(
            """
            MATCH (r:ComputeManagerJobRecord {kind: "registered"})
            SET r.at = datetime($at)
            """,
            at=ago(minutes=5).isoformat(),
        )
        manager.cycle()
        registered = set(get_state(manager).records_of(JobRecordKind.REGISTERED))
        assert registered == {tracked}

    def test_registered_between_cycles(self, server, manager, backend):
        # a service that registers and finishes between two cycles is still
        # a sign of health
        manager.cycle()
        name = backend.names()[0]
        run_job(server, backend, name)
        finish_job(server, backend, name)
        ended_at = backend.jobs[name].ended_at
        manager.cycle()
        assert get_state(manager).registration.last_healthy_at == ended_at

    def test_infrastructure_failure(self, server, manager, backend):
        manager.cycle()
        name = backend.names()[0]
        backend.fail(name, FailureKind.INFRASTRUCTURE, "preempted")
        manager.cycle()
        (record,) = get_state(manager).records_of(JobRecordKind.FAILURE).values()
        assert record.failure_kind == "INFRASTRUCTURE"
        assert record.reason == "before its compute service registered: preempted"

    def test_failure_after_registering(self, server, manager, backend):
        manager.cycle()
        name = backend.names()[0]
        run_job(server, backend, name)
        manager.cycle()
        backend.fail(name, reason="exit code 1")
        manager.cycle()
        (record,) = get_state(manager).records_of(JobRecordKind.FAILURE).values()
        assert record.reason == "after its compute service registered: exit code 1"

    def test_succeeded_without_registering(self, server, manager, backend, caplog):
        manager.cycle()
        name = backend.names()[0]
        backend.succeed(name)
        manager.cycle()
        assert get_state(manager).registration.last_healthy_at is None
        assert "never seen registered" in caplog.text

    def test_remove_retried(self, server, manager, backend):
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

    def test_registration_lost_before_posting(self, server, manager, backend):
        manager.cycle()
        name = backend.names()[0]
        backend.fail(name)

        # the registration expires during the cycle
        list_jobs = backend.list_jobs

        def expire():
            server.n4js.execute_query(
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

    def test_adopts_replaced_registration(self, server, manager, backend):
        # another instance replaced the expired registration
        server.n4js.execute_query(
            "MATCH (n:ComputeManagerRegistration) DETACH DELETE n"
        )
        other = make_manager(server, FakeComputeBackend())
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

    def test_flagged_after_two_checks(self, server, manager, backend):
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
        server.n4js.execute_query(
            """
            MATCH (r:ComputeManagerJobRecord {job_name: $name, kind: "unregistered"})
            SET r.at = datetime($at)
            """,
            name=name,
            at=ago(minutes=2).isoformat(),
        )
        server.set_tasks(0)
        manager.cycle()
        state = get_state(manager)
        assert name not in backend.jobs
        (record,) = state.records_of(JobRecordKind.FAILURE).values()
        assert record.failure_kind == "WORKLOAD"
        assert "without its compute service registering" in record.reason
        assert name in state.records_of(JobRecordKind.HANDLED)

    def test_registering_clears_check(self, server, manager, backend):
        manager.cycle()
        name = backend.names()[0]
        backend.start(name, started_at=ago(minutes=5))
        manager.cycle()
        assert name in get_state(manager).records_of(JobRecordKind.UNREGISTERED)

        server.register_service(name)
        manager.cycle()
        state = get_state(manager)
        assert name not in state.records_of(JobRecordKind.UNREGISTERED)
        assert name in state.records_of(JobRecordKind.REGISTERED)

    def test_end_of_life_not_flagged(self, server, manager, backend):
        # a job whose service registered and has deregistered, but which the
        # batch system still reports running, is ending, not failing
        manager.cycle()
        name = backend.names()[0]
        backend.start(name, started_at=ago(hours=1))
        server.register_service(name)
        manager.cycle()
        server.deregister_services(name)
        for _ in range(3):
            manager.cycle()
        assert not get_state(manager).records_of(JobRecordKind.UNREGISTERED)
        assert name in backend.jobs


class TestConcurrentInstances:
    def test_shared_capacity(self, server, backend):
        managers = [make_manager(server, backend) for _ in range(2)]
        assert managers[0].compute_manager_id == managers[1].compute_manager_id

        max_services = managers[0].settings.max_compute_services
        per_cycle = managers[0].settings.max_submit_per_cycle

        for _ in range(5):
            for manager in managers:
                manager.cycle()
                for name in backend.names(JobState.PENDING):
                    run_job(server, backend, name)
                # never more than one cycle's submissions over the limit
                assert len(backend.jobs) <= max_services + per_cycle

        assert len(backend.jobs) == max_services

    def test_simultaneous_reads(self, server):
        # both instances read the state and list jobs before either submits:
        # the overshoot is bounded by one cycle's submissions per extra
        # instance, and corrected as surplus services find no work
        backend = BarrierBackend(parties=2)
        managers = [make_manager(server, backend) for _ in range(2)]
        for manager in managers:
            manager.settings.max_compute_services = 2

        assert run_concurrently(*(manager.cycle for manager in managers)) == [True] * 2
        assert len(backend.jobs) == 4

        # once they see each other's jobs, neither submits more
        backend.barrier = None
        for name in backend.names():
            run_job(server, backend, name)
        for manager in managers:
            manager.cycle()
        assert len(backend.jobs) == 4

    def test_terminal_job_handled_once_across_instances(self, server, backend, caplog):
        caplog.set_level(logging.INFO)
        backend.finished_job_lookback = timedelta(days=7)
        managers = [make_manager(server, backend) for _ in range(2)]
        managers[0].cycle()
        name = backend.names()[0]
        run_job(server, backend, name)
        managers[1].cycle()
        finish_job(server, backend, name, failed=True)

        server.set_tasks(0)
        for _ in range(3):
            for manager in managers:
                manager.cycle()

        assert caplog.text.count(f"Job '{name}' failed") == 1
        assert len(get_state(managers[0]).records_of(JobRecordKind.FAILURE)) == 1


def test_validate_failure_exits(server):
    backend = FakeComputeBackend(
        validate_error=PermanentBackendError("partition 'gpu' doesn't exist")
    )
    manager = make_manager(server, backend)
    with pytest.raises(PermanentBackendError):
        manager.start(max_cycles=1)
