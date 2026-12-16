import datetime
from datetime import timedelta
import random
from pathlib import Path
from functools import reduce
from itertools import chain
import operator
from collections import defaultdict
import uuid
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from gufe import AlchemicalNetwork
from gufe.tokenization import TOKENIZABLE_REGISTRY
from gufe.protocols.protocoldag import execute_DAG

from alchemiscale.compute.backend import make_job_name
from alchemiscale.storage.statestore import (
    Neo4jStore,
    ComputeManagerNotFoundError,
    ComputeManagerStateError,
)
from alchemiscale.storage.cypher import cypher_list_from_scoped_keys
from alchemiscale.storage.models import (
    TaskHub,
    ProtocolDAGResultRef,
    TaskStatusEnum,
    NetworkStateEnum,
    ComputeManagerID,
    ComputeManagerRegistration,
    ComputeManagerStatus,
    ComputeManagerInstruction,
    ComputeManagerJobRecord,
    ComputeManagerState,
    ComputeManagerStateUpdate,
    JobRecordKind,
    ComputeServiceID,
    ComputeServiceRegistration,
    StrategyState,
    StrategyModeEnum,
    StrategyStatusEnum,
)
from alchemiscale.models import Scope, ScopedKey
from alchemiscale.security.models import (
    CredentialedEntity,
    CredentialedUserIdentity,
    CredentialedComputeIdentity,
)
from alchemiscale.security.auth import hash_key

from alchemiscale.tests.integration.storage.utils import (
    complete_tasks,
    fail_task,
    tasks_are_errored,
    tasks_are_not_actioned_on_taskhub,
    tasks_are_waiting,
)
from ..conftest import DummyProtocolA, DummyProtocolB, DummyProtocolC, DummyStrategy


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


class TestStateStore: ...


class TestNeo4jStore(TestStateStore):
    ...

    @pytest.fixture
    def n4js(self, n4js_fresh):
        return n4js_fresh

    def test_assemble_network(self, n4js, network_tyk2, scope_test):
        an = network_tyk2

        network_sk, taskhub_sk, mark_sk = n4js.assemble_network(an, scope_test)

        q = """
            MATCH (th:TaskHub {_scoped_key: $th_sk})-[:PERFORMS]->(an:AlchemicalNetwork {_gufe_key: $key,
                                                                                         _org: $org,
                                                                                         _campaign: $campaign,
                                                                                         _project: $project,
                                                                                         _scoped_key: $nw_sk})<-[:MARKS]-(:NetworkMark {_scoped_key: $nm_sk})
            return an.name, th
        """

        query_params = dict(
            th_sk=str(taskhub_sk),
            nm_sk=str(mark_sk),
            nw_sk=str(network_sk),
            key=an.key,
            org=network_sk.org,
            campaign=network_sk.campaign,
            project=network_sk.project,
        )
        results = n4js.execute_query(
            q,
            parameters_=query_params,
        )

        assert len(results.records) == 1
        assert results.records[0]["an.name"] == "tyk2_relative_benchmark"
        assert results.records[0]["th"]["weight"] == 0.5

    def test_create_overlapping_networks(self, n4js, network_tyk2, scope_test):
        an = network_tyk2

        sk: ScopedKey = n4js.assemble_network(an, scope_test)[0]

        q = f"""match (n:AlchemicalNetwork {{_gufe_key: '{an.key}',
                                             _org: '{sk.org}',
                                             _campaign: '{sk.campaign}',
                                             _project: '{sk.project}'}})
                return n
                """
        n = n4js.execute_query(q).records[0]["n"]

        assert n["name"] == "tyk2_relative_benchmark"

        # add the same network twice
        sk2: ScopedKey = n4js.assemble_network(an, scope_test)[0]
        assert sk2 == sk

        q = f"""match (n:AlchemicalNetwork {{_gufe_key: '{an.key}',
                                             _org: '{sk.org}',
                                             _campaign: '{sk.campaign}',
                                             _project: '{sk.project}'}})
                return n
                """
        n2 = n4js.execute_query(q).records[0]["n"]

        assert n2["name"] == "tyk2_relative_benchmark"

        # add a slightly different network
        an2 = AlchemicalNetwork(
            edges=list(an.edges)[:-1], name="tyk2_relative_benchmark_-1"
        )
        sk3 = n4js.assemble_network(an2, scope_test)[0]
        assert sk3 != sk

        q = """match (n:AlchemicalNetwork)
                return n
                """

        n3 = n4js.execute_query(q)

        assert len(n3.records) == 2

    @pytest.mark.xfail(raises=NotImplementedError)
    def test_delete_network(self):
        raise NotImplementedError

    def test_set_network_state(self, n4js, network_tyk2, scope_test):
        valid_states = [state.value for state in NetworkStateEnum]
        network_sks = []
        for i, state in enumerate(valid_states):
            an = network_tyk2.copy_with_replacements(
                name=network_tyk2.name + f"_test_set_network_state_{i}"
            )
            sk = n4js.assemble_network(an, scope_test)[0]
            network_sks.append(sk)

        results = n4js.set_network_state(network_sks, valid_states)
        assert results == network_sks

        q = """
            UNWIND $networks as network
            MATCH (an:AlchemicalNetwork {`_scoped_key`: network})<-[:MARKS]-(nm:NetworkMark {target: network})
            RETURN nm
        """
        results = n4js.execute_query(q, networks=[str(x) for x in network_sks])

        network_results = {}
        for record in results.records:
            nm = record["nm"]
            network = nm["target"]
            state = nm["state"]
            network_results[ScopedKey.from_str(network)] = state

            try:
                NetworkStateEnum(state)
            except ValueError:
                raise ValueError(f"database contains an invalid state: {state}")

        for network_sk, state in zip(network_sks, valid_states):
            assert network_results[network_sk] == state

        network_sk_no_exists = ScopedKey.from_str(str(network_sks[0]) + "_no_exists")
        results = n4js.set_network_state(
            network_sks + [network_sk_no_exists],
            [NetworkStateEnum.active.value] * (len(NetworkStateEnum) + 1),
        )

        assert results == network_sks + [None]

    def test_get_network_state(self, n4js, network_tyk2, scope_test):
        valid_states = [state.value for state in NetworkStateEnum]
        network_sks = []
        for i, state in enumerate(valid_states):
            an = network_tyk2.copy_with_replacements(
                name=network_tyk2.name + f"_test_get_network_state_{i}"
            )
            sk = n4js.assemble_network(an, scope_test)[0]
            network_sks.append(sk)

        n4js.set_network_state(network_sks, ["active"] * len(network_sks))

        results = n4js.get_network_state(network_sks)
        assert results == [NetworkStateEnum.active.value] * len(network_sks)

        n4js.set_network_state(network_sks, valid_states)

        results = n4js.get_network_state(network_sks)
        assert results == valid_states

        network_sk_no_exists = ScopedKey.from_str(str(network_sks[0]) + "_no_exists")

        results = n4js.get_network_state([network_sk_no_exists] + network_sks)
        assert results == [None] + valid_states

    def test_get_network(self, n4js, network_tyk2, scope_test):
        an = network_tyk2
        sk: ScopedKey = n4js.assemble_network(an, scope_test)[0]

        an2 = n4js.get_gufe(sk)

        assert an2 == an
        assert an2 is an

        TOKENIZABLE_REGISTRY.clear()

        an3 = n4js.get_gufe(sk)

        assert an3 == an2 == an

    def test_get_network_membrane(self, n4js, network_membrane, scope_test):
        """A network with attributes neo4j can't store natively (here, the
        `pint.Quantity` `box_vectors` of a `ProteinMembraneComponent`) should
        round-trip through the state store.

        """
        an = network_membrane
        sk: ScopedKey = n4js.assemble_network(an, scope_test)[0]

        TOKENIZABLE_REGISTRY.clear()

        an2 = n4js.get_gufe(sk)

        assert an2 == an

        component = list(an2.nodes)[0].components["protein"]
        expected = list(an.nodes)[0].components["protein"]
        assert (component.box_vectors == expected.box_vectors).all()

    def test_query_networks(self, n4js, network_tyk2, scope_test, multiple_scopes):
        an = network_tyk2
        an2 = AlchemicalNetwork(edges=list(an.edges)[:-2], name=None)

        sk: ScopedKey = n4js.assemble_network(an, scope_test)[0]
        sk2: ScopedKey = n4js.assemble_network(an2, scope_test)[0]

        n4js.set_network_state([sk, sk2], ["active", "inactive"])

        an_sks: list[ScopedKey] = n4js.query_networks()

        assert sk in an_sks
        assert sk2 in an_sks
        assert len(an_sks) == 2

        # test scopes query
        an_sks = n4js.query_networks(scope=scope_test)
        assert len(an_sks) == 2

        an_sks = n4js.query_networks(scope=multiple_scopes[1])
        assert len(an_sks) == 0

        # test name query
        an_sks = n4js.query_networks(name="tyk2_relative_benchmark")
        assert len(an_sks) == 1

        # test state query
        an_sks = n4js.query_networks(state=NetworkStateEnum.active.value)
        assert len(an_sks) == 1

        an_sks = n4js.query_networks(state=NetworkStateEnum.inactive.value)
        assert len(an_sks) == 1

        network_state = (
            f"{NetworkStateEnum.active.value}|{NetworkStateEnum.inactive.value}"
        )
        an_sks = n4js.query_networks(state=network_state)
        assert len(an_sks) == 2

    def test_query_transformations(self, n4js, network_tyk2, multiple_scopes):
        an = network_tyk2

        n4js.assemble_network(an, multiple_scopes[0])
        n4js.assemble_network(an, multiple_scopes[1])

        transformation_sks = n4js.query_transformations()

        assert len(transformation_sks) == len(network_tyk2.edges) * 2
        assert len(n4js.query_transformations(scope=multiple_scopes[0])) == len(
            network_tyk2.edges
        )
        assert (
            len(n4js.query_transformations(name="lig_ejm_31_to_lig_ejm_50_complex"))
            == 2
        )
        assert (
            len(
                n4js.query_transformations(
                    scope=multiple_scopes[0], name="lig_ejm_31_to_lig_ejm_50_complex"
                )
            )
            == 1
        )

    def test_query_transformations_exploit(self, n4js, multiple_scopes, network_tyk2):
        # This test is to show that common cypher exploits are mitigated by using parameters

        an = network_tyk2

        n4js.assemble_network(an, multiple_scopes[0])
        n4js.assemble_network(an, multiple_scopes[1])

        malicious_name = """'})
        WITH {_org: '', _campaign: '', _project: '', _gufe_key: ''} AS n
        RETURN n
        UNION
        MATCH (m) DETACH DELETE m
        WITH {_org: '', _campaign: '', _project: '', _gufe_key: ''} AS n
        RETURN n
        UNION
        CREATE (mark:InjectionMark {_scoped_key: 'InjectionMark-12345-test-testcamp-testproj'})
        WITH {_org: '', _campaign: '', _project: '', _gufe_key: ''} AS n // """
        try:
            n4js.query_transformations(name=malicious_name)
        except AttributeError as e:
            # With old _query, AttributeError would be thrown AFTER the transaction has finished, and the database is already corrupted
            assert "'dict' object has no attribute 'labels'" in str(e)
            assert len(n4js.query_transformations(scope=multiple_scopes[0])) == 0

        mark_from__query = n4js._query(qualname="InjectionMark")
        # Just to be double sure, check explicitly
        q = """
            match (m:InjectionMark)
            return m
            """
        mark_explicit = n4js.execute_query(q).records

        assert len(mark_from__query) == len(mark_explicit) == 0

        assert len(n4js.query_transformations()) == len(network_tyk2.edges) * 2
        assert len(n4js.query_transformations(scope=multiple_scopes[0])) == len(
            network_tyk2.edges
        )

        assert (
            len(n4js.query_transformations(name="lig_ejm_31_to_lig_ejm_50_complex"))
            == 2
        )
        assert (
            len(
                n4js.query_transformations(
                    scope=multiple_scopes[0], name="lig_ejm_31_to_lig_ejm_50_complex"
                )
            )
            == 1
        )

    def test_query_chemicalsystems(self, n4js, network_tyk2, multiple_scopes):
        an = network_tyk2

        n4js.assemble_network(an, multiple_scopes[0])
        n4js.assemble_network(an, multiple_scopes[1])

        chemicalsystem_sks = n4js.query_chemicalsystems()

        assert len(chemicalsystem_sks) == len(network_tyk2.nodes) * 2
        assert len(n4js.query_chemicalsystems(scope=multiple_scopes[0])) == len(
            network_tyk2.nodes
        )
        assert len(n4js.query_chemicalsystems(name="lig_ejm_31_complex")) == 2
        assert (
            len(
                n4js.query_chemicalsystems(
                    scope=multiple_scopes[0], name="lig_ejm_31_complex"
                )
            )
            == 1
        )

    def test_get_network_transformations(self, n4js, network_tyk2, scope_test):
        an = network_tyk2
        sk: ScopedKey = n4js.assemble_network(an, scope_test)[0]

        tf_sks = n4js.get_network_transformations(sk)

        assert len(tf_sks) == len(network_tyk2.edges)
        assert {tf_sk.gufe_key for tf_sk in tf_sks} == {
            t.key for t in network_tyk2.edges
        }

    def test_get_transformation_networks(self, n4js, network_tyk2, scope_test):
        an = network_tyk2
        sk: ScopedKey = n4js.assemble_network(an, scope_test)[0]

        tf_sks = n4js.get_network_transformations(sk)
        an_sks = n4js.get_transformation_networks(tf_sks[0])

        assert sk in an_sks
        assert len(an_sks) == 1

    def test_get_network_chemicalsystems(self, n4js, network_tyk2, scope_test):
        an = network_tyk2
        sk: ScopedKey = n4js.assemble_network(an, scope_test)[0]

        cs_sks = n4js.get_network_chemicalsystems(sk)

        assert len(cs_sks) == len(network_tyk2.nodes)
        assert {cs_sk.gufe_key for cs_sk in cs_sks} == {
            cs.key for cs in network_tyk2.nodes
        }

    def test_get_chemicalsystem_networks(self, n4js, network_tyk2, scope_test):
        an = network_tyk2
        sk: ScopedKey = n4js.assemble_network(an, scope_test)[0]

        cs_sks = n4js.get_network_chemicalsystems(sk)
        an_sks = n4js.get_chemicalsystem_networks(cs_sks[0])

        assert sk in an_sks
        assert len(an_sks) == 1

    @pytest.mark.parametrize(
        "transformation_class_name", ["Transformation", "NonTransformation"]
    )
    def test_get_transformation_chemicalsystems(
        self,
        n4js,
        network_tyk2,
        scope_test,
        transformation,
        nontransformation,
        transformation_class_name,
    ):
        an = network_tyk2
        n4js.assemble_network(an, scope_test)

        match transformation_class_name:
            case "Transformation":
                _transformation = transformation
            case "NonTransformation":
                _transformation = nontransformation
            case _:
                raise ValueError('Expected "Transformation" or "NonTransformation"')

        tf_sk = ScopedKey(gufe_key=_transformation.key, **scope_test.to_dict())
        cs_sks = n4js.get_transformation_chemicalsystems(tf_sk)

        if transformation_class_name == "Transformation":
            assert [cs_sk.gufe_key for cs_sk in cs_sks] == [
                _transformation.stateA.key,
                _transformation.stateB.key,
            ]
        elif transformation_class_name == "NonTransformation":
            assert len(cs_sks) == 1
            assert cs_sks[0].gufe_key == _transformation.system.key

    def test_get_chemicalsystem_transformations(
        self, n4js, network_tyk2, scope_test, chemicalsystem
    ):
        an = network_tyk2
        n4js.assemble_network(an, scope_test)

        cs_sk = ScopedKey(gufe_key=chemicalsystem.key, **scope_test.to_dict())

        tf_sks = n4js.get_chemicalsystem_transformations(cs_sk)

        tfs = []
        for tf in network_tyk2.edges:
            if chemicalsystem in (tf.stateA, tf.stateB):
                tfs.append(tf)

        assert {tf_sk.gufe_key for tf_sk in tf_sks} == {t.key for t in tfs}

    def test_get_transformation_results(
        self,
        n4js: Neo4jStore,
        network_tyk2,
        scope_test,
        transformation,
        protocoldagresults,
    ):
        an = network_tyk2
        n4js.assemble_network(an, scope_test)
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create a task; pretend we computed it, submit reference for pre-baked
        # result
        task_sk = n4js.create_task(transformation_sk)

        pdr_ref = ProtocolDAGResultRef(
            scope=task_sk.scope,
            obj_key=protocoldagresults[0].key,
            ok=protocoldagresults[0].ok(),
        )

        # push the result
        pdr_ref_sk = n4js.set_task_result(task_sk, pdr_ref)

        # get the result back, at the transformation level
        pdr_ref_sks = n4js.get_transformation_results(transformation_sk)

        assert len(pdr_ref_sks) == 1
        assert pdr_ref_sk in pdr_ref_sks

        # try adding a new task, then adding the same result to it
        # should result in two tasks pointing to the same result, and yield
        # only one
        task_sk2 = n4js.create_task(transformation_sk)
        n4js.set_task_result(task_sk2, pdr_ref)
        pdr_ref_sks_2 = n4js.get_transformation_results(transformation_sk)

        assert len(pdr_ref_sks_2) == 1
        assert pdr_ref_sk in pdr_ref_sks_2

        # try adding additional unique results to one of the tasks
        for pdr in protocoldagresults[1:]:
            pdr_ref_ = ProtocolDAGResultRef(
                scope=task_sk.scope, obj_key=pdr.key, ok=pdr.ok()
            )
            # push the result
            n4js.set_task_result(task_sk, pdr_ref_)

        # now get all results back for this transformation
        pdr_ref_sks_3 = n4js.get_transformation_results(transformation_sk)

        assert len(pdr_ref_sks_3) == 3
        assert {n4js.get_gufe(p).obj_key for p in pdr_ref_sks_3} == {
            p.key for p in protocoldagresults
        }

    def test_get_transformation_failures(
        self,
        n4js: Neo4jStore,
        network_tyk2_failure,
        scope_test,
        transformation_failure,
        protocoldagresults_failure,
    ):
        an = network_tyk2_failure
        n4js.assemble_network(an, scope_test)
        transformation_sk = n4js.get_scoped_key(transformation_failure, scope_test)

        # create a task; pretend we computed it, submit reference for pre-baked
        # result
        task_sk = n4js.create_task(transformation_sk)

        pdr_ref = ProtocolDAGResultRef(
            scope=task_sk.scope,
            obj_key=protocoldagresults_failure[0].key,
            ok=protocoldagresults_failure[0].ok(),
        )

        # push the result
        pdr_ref_sk = n4js.set_task_result(task_sk, pdr_ref)

        # try to get the result back, at the transformation level
        pdr_ref_sks = n4js.get_transformation_results(transformation_sk)

        assert len(pdr_ref_sks) == 0

        # try to get failure back
        failure_pdr_ref_sks = n4js.get_transformation_failures(transformation_sk)

        assert len(failure_pdr_ref_sks) == 1
        assert pdr_ref_sk in failure_pdr_ref_sks

        # try adding a new task, then adding the same result to it
        # should result in two tasks pointing to the same result, and yield
        # only one
        task_sk2 = n4js.create_task(transformation_sk)
        n4js.set_task_result(task_sk2, pdr_ref)
        pdr_ref_sks_2 = n4js.get_transformation_failures(transformation_sk)

        assert len(pdr_ref_sks_2) == 1
        assert pdr_ref_sk in pdr_ref_sks_2

        # try adding additional unique results to one of the tasks
        for pdr in protocoldagresults_failure[1:]:
            pdr_ref_ = ProtocolDAGResultRef(
                scope=task_sk.scope, obj_key=pdr.key, ok=pdr.ok()
            )
            # push the result
            n4js.set_task_result(task_sk, pdr_ref_)

        # should still get 0 results back for this transformation
        assert len(n4js.get_transformation_results(transformation_sk)) == 0

        # but should get 3 failures back if we ask for those
        pdr_ref_sks_3 = n4js.get_transformation_failures(transformation_sk)

        assert len(pdr_ref_sks_3) == 3
        assert {n4js.get_gufe(p).obj_key for p in pdr_ref_sks_3} == {
            p.key for p in protocoldagresults_failure
        }

    ### compute

    def test_register_computeservice(self, n4js, compute_service_id):
        now = datetime.datetime.now(tz=datetime.UTC)
        registration = ComputeServiceRegistration(
            identifier=compute_service_id,
            registered=now,
            heartbeat=now,
            failure_times=[],
        )

        compute_service_id_ = n4js.register_computeservice(registration)

        assert compute_service_id == compute_service_id_

        q = f"""match (csreg:ComputeServiceRegistration {{identifier: '{compute_service_id}'}})
            return csreg
            """
        csreg = n4js.execute_query(q).records[0]["csreg"]

        assert csreg["identifier"] == compute_service_id

        # we round to integer seconds from epoch to avoid somewhat different
        # floats on either side of comparison even if practically the same
        # straight datetime comparisons would sometimes fail depending on timing
        assert int(csreg["registered"].to_native().timestamp()) == int(now.timestamp())
        assert int(csreg["heartbeat"].to_native().timestamp()) == int(now.timestamp())

    def test_deregister_computeservice(self, n4js, compute_service_id):
        now = datetime.datetime.now(tz=datetime.UTC)
        registration = ComputeServiceRegistration(
            identifier=compute_service_id,
            registered=now,
            heartbeat=now,
            failure_times=[],
        )

        n4js.register_computeservice(registration)

        # try deregistering
        compute_service_id_ = n4js.deregister_computeservice(compute_service_id)

        assert compute_service_id == compute_service_id_

        q = f"""match (csreg:ComputeServiceRegistration {{identifier: '{compute_service_id}'}})
            return csreg
            """
        csreg = n4js.execute_query(q)

        assert not csreg.records

    def test_heartbeat_computeservice(self, n4js, compute_service_id):
        now = datetime.datetime.now(tz=datetime.UTC)
        registration = ComputeServiceRegistration(
            identifier=compute_service_id,
            registered=now,
            heartbeat=now,
            failure_times=[],
        )

        n4js.register_computeservice(registration)

        # perform a heartbeat
        tomorrow = now + timedelta(days=1)
        n4js.heartbeat_computeservice(compute_service_id, tomorrow)

        q = f"""match (csreg:ComputeServiceRegistration {{identifier: '{compute_service_id}'}})
            return csreg
            """

        csreg = n4js.execute_query(q).records[0]["csreg"]

        # we round to integer seconds from epoch to avoid somewhat different
        # floats on either side of comparison even if practically the same
        # straight datetime comparisons would sometimes fail depending on timing
        assert int(csreg["registered"].to_native().timestamp()) == int(now.timestamp())
        assert int(csreg["heartbeat"].to_native().timestamp()) == int(
            tomorrow.timestamp()
        )

    def test_expire_registrations(self, n4js, compute_service_id):
        now = datetime.datetime.now(tz=datetime.UTC)
        yesterday = now - timedelta(days=1)
        an_hour_ago = now - timedelta(hours=1)
        registration = ComputeServiceRegistration(
            identifier=compute_service_id,
            registered=yesterday,
            heartbeat=an_hour_ago,
            failure_times=[],
        )

        n4js.register_computeservice(registration)

        # expire any compute service that had a heartbeat more than 30 mins ago
        thirty_mins_ago = now - timedelta(minutes=30)

        identities = n4js.expire_registrations(expire_time=thirty_mins_ago)

        q = f"""match (csreg:ComputeServiceRegistration {{identifier: '{compute_service_id}'}})
            return csreg
            """

        results = n4js.execute_query(q)

        assert not results.records
        assert compute_service_id in identities

    def test_log_failure_computeservice(self, n4js, compute_service_id):
        now = datetime.datetime.now(tz=datetime.UTC)
        registration = ComputeServiceRegistration(
            identifier=compute_service_id,
            registered=now,
            heartbeat=now,
            failure_times=[],
        )

        n4js.register_computeservice(registration)

        previous_failures = 5

        # pretend we failed before, 5 minutes apart from one another
        for i in range(1, previous_failures + 1):
            previous_failure_time = now - timedelta(minutes=5 * i)
            n4js.log_failure_compute_service(compute_service_id, previous_failure_time)

        q = """MATCH (n:ComputeServiceRegistration {identifier: $compute_service_id})
        RETURN size(n.failure_times) AS n_failures
        """
        results = n4js.execute_query(q, compute_service_id=str(compute_service_id))
        assert 5 == results.records[0]["n_failures"]

        n4js.log_failure_compute_service(compute_service_id, now)
        results = n4js.execute_query(q, compute_service_id=str(compute_service_id))
        assert 6 == results.records[0]["n_failures"]

    def test_compute_service_can_claim(self, n4js, compute_service_id):
        now = datetime.datetime.now(tz=datetime.UTC)
        registration = ComputeServiceRegistration(
            identifier=compute_service_id,
            registered=now,
            heartbeat=now,
            failure_times=[],
        )

        n4js.register_computeservice(registration)

        previous_failures = 5

        # pretend we failed before, 5 minutes apart from one another
        for i in range(1, previous_failures + 1):
            previous_failure_time = now - timedelta(minutes=i * 5)
            n4js.log_failure_compute_service(compute_service_id, previous_failure_time)

        # we have 1 failure at t=-5m, so we can't claim
        assert not n4js.compute_service_can_claim(
            compute_service_id, now - timedelta(minutes=6), 0
        )

        # increase to 1 allowed failures, will allow claiming with same forgive time
        assert n4js.compute_service_can_claim(
            compute_service_id, now - timedelta(minutes=6), 1
        )

        # no fails within 1 min
        assert n4js.compute_service_can_claim(
            compute_service_id, now - timedelta(minutes=1), 0
        )

    def test_compute_services_can_claim_deregistered(self, n4js):
        # a compute service deregistered while its failures are being counted
        # counts as having none, rather than failing the count
        for _ in range(100):
            now = datetime.datetime.now(tz=datetime.UTC)
            compute_service_id = ComputeServiceID.new_from_name("testservice")
            n4js.register_computeservice(
                ComputeServiceRegistration(
                    identifier=compute_service_id,
                    registered=now,
                    heartbeat=now,
                    failure_times=[],
                )
            )
            can_claim, _ = run_concurrently(
                lambda: n4js.compute_services_can_claim(
                    [compute_service_id], now - timedelta(minutes=5), 0
                ),
                lambda: n4js.deregister_computeservice(compute_service_id),
            )
            assert can_claim in ([True], [])

    def test_create_task(self, n4js, network_tyk2, scope_test):
        # add alchemical network, then try generating task
        an = network_tyk2
        n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # test the `n4js.create_task` method, which calls `n4js.create_tasks`
        # for convenience
        task_sk: ScopedKey = n4js.create_task(transformation_sk)
        q = f"""match (n:Task {{_gufe_key: '{task_sk.gufe_key}',
                                             _org: '{task_sk.org}', _campaign: '{task_sk.campaign}',
                                             _project: '{task_sk.project}'}})-[:PERFORMS]->(m:Transformation|NonTransformation)
                return m
                """
        m = n4js.execute_query(q).records[0]["m"]

        assert m["_gufe_key"] == transformation.key

        N = 100
        task_sks = n4js.create_tasks([transformation_sk] * N)

        assert len(task_sks) == N

        # extend all of these tasks
        child_task_sks = n4js.create_tasks([transformation_sk] * N, task_sks)

        assert len(child_task_sks) == N

        q = f"""
            UNWIND {cypher_list_from_scoped_keys(child_task_sks)} AS task_sk
            MATCH (n:Task)<-[:EXTENDS]-(m:Task {{`_scoped_key`: task_sk}})
            RETURN n, m
            """
        results = n4js.execute_query(q)

        assert len(results.records) == N

        for record in results.records:
            # n is a parent Task, m is a child Task
            n, m = record["n"], record["m"]

            task_sk = ScopedKey.from_str(n["_scoped_key"])
            assert task_sk in task_sks

            child_task_sk = child_task_sks[task_sks.index(task_sk)]

            assert ScopedKey.from_str(m["_scoped_key"]) == child_task_sk

        incompatible_transformation_sk = n4js.get_scoped_key(
            list(an.edges)[1], scope_test
        )

        with pytest.raises(ValueError):
            incompatible_transformations = [transformation_sk] * len(child_task_sks)
            incompatible_transformations[0] = incompatible_transformation_sk
            # since the child tasks all PERFORM transformation_sk, the addition
            # of incompatible_transformation_sk raises a ValueError
            n4js.create_tasks(incompatible_transformations, child_task_sks)

    def test_create_task_extends_invalid_deleted(self, n4js, network_tyk2, scope_test):
        # add alchemical network, then try generating task
        an = network_tyk2
        n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        task_sk_invalid = n4js.create_task(transformation_sk)
        n4js.set_task_invalid([task_sk_invalid])

        task_sk_deleted = n4js.create_task(transformation_sk)
        n4js.set_task_deleted([task_sk_deleted])

        with pytest.raises(ValueError, match="Cannot extend"):
            # try and create a task that extends an invalid task
            _ = n4js.create_task(transformation_sk, extends=task_sk_invalid)

        with pytest.raises(ValueError, match="Cannot extend"):
            # try and create a task that extends a deleted task
            _ = n4js.create_task(transformation_sk, extends=task_sk_deleted)

    def test_query_tasks(self, n4js, network_tyk2, scope_test, multiple_scopes):
        an = network_tyk2
        n4js.assemble_network(an, scope_test)

        task_sks = n4js.query_tasks()
        assert len(task_sks) == 0

        tf_sks = n4js.query_transformations(scope=scope_test)

        n4js.create_tasks([tf_sk for tf_sk in tf_sks[:10]] * 3)

        task_sks = n4js.query_tasks()
        assert len(task_sks) == 10 * 3

        task_sks = n4js.query_tasks(scope=scope_test)
        assert len(task_sks) == 10 * 3

        task_sks = n4js.query_tasks(scope=multiple_scopes[1])
        assert len(task_sks) == 0

        # check that we can query by status
        task_sks = n4js.query_tasks()
        n4js.set_task_invalid(task_sks[:10])

        task_sks = n4js.query_tasks(status="waiting")
        assert len(task_sks) == 10 * 3 - 10

        task_sks = n4js.query_tasks(status="invalid")
        assert len(task_sks) == 10

        task_sks = n4js.query_tasks(status="complete")
        assert len(task_sks) == 0

    def test_get_network_tasks(self, n4js, network_tyk2, scope_test):
        an = network_tyk2
        sk = n4js.assemble_network(an, scope_test)[0]
        n4js.set_network_state([sk], ["active"])

        an_sk = n4js.query_networks(scope=scope_test)[0]
        tf_sks = n4js.get_network_transformations(an_sk)

        task_sks = []
        for tf_sk in tf_sks[:10]:
            task_sks.extend(n4js.create_tasks([tf_sk] * 3))

        task_sks_network = n4js.get_network_tasks(an_sk)
        assert set(task_sks_network) == set(task_sks)
        assert len(task_sks_network) == len(task_sks)

        n4js.set_task_invalid(task_sks[:10])

        task_sks = n4js.get_network_tasks(an_sk, status=TaskStatusEnum.waiting)
        assert len(task_sks) == len(task_sks_network) - 10

        task_sks = n4js.get_network_tasks(an_sk, status=TaskStatusEnum.invalid)
        assert len(task_sks) == 10

        task_sks = n4js.get_network_tasks(an_sk, status=TaskStatusEnum.complete)
        assert len(task_sks) == 0

    def test_get_task_networks(self, n4js, network_tyk2, scope_test):
        an = network_tyk2
        sk_1 = n4js.assemble_network(an, scope_test)[0]
        sk_2 = n4js.assemble_network(
            AlchemicalNetwork(edges=list(an.edges)[:-2]), scope_test
        )[0]

        n4js.set_network_state([sk_1, sk_2], ["active", "active"])

        an_sk = n4js.query_networks(scope=scope_test)[0]
        tf_sks = n4js.get_network_transformations(an_sk)

        task_sks = n4js.create_tasks([tf_sk for tf_sk in tf_sks[:10]] * 3)

        for task_sk in task_sks:
            an_sks = n4js.get_task_networks(task_sk)
            assert an_sk in an_sks
            for an_sk in an_sks:
                assert task_sk in n4js.get_network_tasks(an_sk)

    def test_get_transformation_tasks(self, n4js, network_tyk2, scope_test):
        an = network_tyk2
        n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create a tree of tasks for a selected transformation
        task_sks = []
        for i in range(3):
            task_i: ScopedKey = n4js.create_task(transformation_sk)
            task_sks.append(task_i)
            for j in range(3):
                task_j = n4js.create_task(transformation_sk, extends=task_i)
                task_sks.append(task_j)
                for k in range(3):
                    task_k = n4js.create_task(transformation_sk, extends=task_j)
                    task_sks.append(task_k)

        # get all tasks for the transformation
        all_task_sks: list[ScopedKey] = n4js.get_transformation_tasks(transformation_sk)

        def f(x, y):
            return x**y + x ** (y - 1) + x ** (y - 2)

        assert len(all_task_sks) == f(3, 3)
        assert set(task_sks) == set(all_task_sks)

        # try getting back only tasks extending from a given one
        subtree = n4js.get_transformation_tasks(transformation_sk, extends=task_sks[0])

        assert len(subtree) == f(3, 2) - 1
        assert set(subtree) == set(task_sks[1:13])

        # try getting tasks back in the "graph" representation instead
        # this is a mapping of each Task to the Task they extend, if applicable
        graph = n4js.get_transformation_tasks(transformation_sk, return_as="graph")

        assert len(graph) == len(task_sks)
        assert set(graph.keys()) == set(task_sks)
        assert all([graph[t] == task_sks[0] for t in task_sks[1:13:4]])

    def test_get_transformation_actioned_tasks(self, n4js, network_tyk2, scope_test):
        an = network_tyk2
        network_sk, taskhub_sk, _ = n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create tasks for the transformation
        task_sks = n4js.create_tasks([transformation_sk] * 5)

        # initially, no tasks should be actioned
        actioned_tasks = n4js.get_transformation_actioned_tasks(
            transformation_sk, taskhub_sk
        )
        assert actioned_tasks == []

        # action 3 of 5 tasks
        n4js.action_tasks(task_sks[:3], taskhub_sk)

        # should now get back the 3 actioned tasks
        actioned_tasks = n4js.get_transformation_actioned_tasks(
            transformation_sk, taskhub_sk
        )
        assert len(actioned_tasks) == 3
        assert set(actioned_tasks) == set(task_sks[:3])

        # create a second network to get a second taskhub
        an2 = an.copy_with_replacements(name=an.name + "_2")
        network2_sk, taskhub2_sk, _ = n4js.assemble_network(an2, scope_test)
        n4js.action_tasks(task_sks[3:], taskhub2_sk)

        # first taskhub should still only have 3 tasks
        actioned_tasks = n4js.get_transformation_actioned_tasks(
            transformation_sk, taskhub_sk
        )
        assert len(actioned_tasks) == 3
        assert set(actioned_tasks) == set(task_sks[:3])

        # second taskhub should have 2 tasks
        actioned_tasks2 = n4js.get_transformation_actioned_tasks(
            transformation_sk, taskhub2_sk
        )
        assert len(actioned_tasks2) == 2
        assert set(actioned_tasks2) == set(task_sks[3:])

        # test with different transformation - should get no results
        transformation2 = list(an.edges)[1]
        transformation2_sk = n4js.get_scoped_key(transformation2, scope_test)
        actioned_tasks_diff = n4js.get_transformation_actioned_tasks(
            transformation2_sk, taskhub_sk
        )
        assert actioned_tasks_diff == []

    def test_get_task_transformation(
        self,
        n4js: Neo4jStore,
        network_tyk2,
        scope_test,
        protocoldagresults,
    ):
        # create a network with just the transformation we care about
        transformation = list(network_tyk2.edges)[0]
        n4js.assemble_network(AlchemicalNetwork(edges=[transformation]), scope_test)

        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create a task; use its scoped key to get its transformation
        # this should be the same one we used to spawn the task
        task_sk = n4js.create_task(transformation_sk)

        # get transformations back as both gufe objects and scoped keys
        tf, _ = n4js.get_task_transformation(task_sk)
        tf_sk, _ = n4js.get_task_transformation(task_sk, return_gufe=False)

        assert tf == transformation
        assert tf_sk == transformation_sk

        # pretend we completed this one, and we have a protocoldagresult for it
        pdr_ref = ProtocolDAGResultRef(
            scope=task_sk.scope, obj_key=protocoldagresults[0].key, ok=True
        )

        # try to push the result
        pdr_ref_sk = n4js.set_task_result(task_sk, pdr_ref)

        # create a task that extends the previous one
        task_sk2 = n4js.create_task(transformation_sk, extends=task_sk)

        # get transformations and protocoldagresultrefs as both gufe objects and scoped keys
        tf, protocoldagresultref = n4js.get_task_transformation(task_sk2)
        tf_sk, protocoldagresultref_sk = n4js.get_task_transformation(
            task_sk2, return_gufe=False
        )

        assert pdr_ref == protocoldagresultref
        assert pdr_ref_sk == protocoldagresultref_sk

        assert tf == transformation
        assert tf_sk == transformation_sk

    def test_set_task_priority(self, n4js, network_tyk2, scope_test):
        an = network_tyk2
        network_sk, taskhub_sk, _ = n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        task_sks = n4js.create_tasks([transformation_sk] * 3)

        base_case = n4js.get_task_priority(task_sks)
        assert [10, 10, 10] == base_case

        n4js.set_task_priority([task_sks[0]], 20)
        single_change = n4js.get_task_priority(task_sks)
        assert [20, 10, 10] == single_change

        n4js.set_task_priority(task_sks, 30)
        change_all = n4js.get_task_priority(task_sks)
        assert [30, 30, 30] == change_all

    def test_set_task_priority_returned_keys(self, n4js, network_tyk2, scope_test):
        an = network_tyk2
        n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        task_sks = n4js.create_tasks([transformation_sk] * 3)

        updated = n4js.set_task_priority(task_sks, 1)
        assert updated == task_sks

        # "updating" includes setting the priority to itself
        # None is only returned when a task doesn't exist
        # run the above block again to check this
        updated = n4js.set_task_priority(task_sks, 1)
        assert updated == task_sks

    def test_set_task_priority_missing_task(self, n4js, network_tyk2, scope_test):
        an = network_tyk2
        n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        task_sks = n4js.create_tasks([transformation_sk] * 3)
        task_sks_with_fake = task_sks + [
            ScopedKey.from_str("Task-FAKE-test_org-test_campaign-test_project")
        ]

        updated = n4js.set_task_priority(task_sks_with_fake, 1)
        assert updated == task_sks + [None]

    def test_set_task_priority_out_of_bounds(self, n4js, network_tyk2, scope_test):
        an = network_tyk2
        n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        task_sks = n4js.create_tasks([transformation_sk] * 3)

        msg = "priority must be between"

        # should raise ValueError when providing list
        # of ScopedKeys
        with pytest.raises(ValueError, match=msg):
            n4js.set_task_priority(task_sks, -1)

        with pytest.raises(ValueError, match=msg):
            n4js.set_task_priority(task_sks, 2**63)

    def test_get_task_priority(self, n4js, network_tyk2, scope_test):
        an = network_tyk2
        n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        task_sks = n4js.create_tasks([transformation_sk] * 3)

        result = n4js.get_task_priority(task_sks)
        assert result == [10, 10, 10]

    def test_get_task_priority_missing_task(self, n4js, network_tyk2, scope_test):
        an = network_tyk2
        n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        task_sks = n4js.create_tasks([transformation_sk] * 3)
        task_sks_with_fake = task_sks + [
            ScopedKey.from_str("Task-FAKE-test_org-test_campaign-test_project")
        ]

        result = n4js.get_task_priority(task_sks_with_fake)
        assert result == [10, 10, 10] + [None]

    def test_query_taskhubs(self, n4js: Neo4jStore, network_tyk2, scope_test):
        an = network_tyk2
        n4js.assemble_network(an, scope_test)

        # add a slightly different network
        an2 = AlchemicalNetwork(
            edges=list(an.edges)[:-1], name="tyk2_relative_benchmark_-1"
        )
        n4js.assemble_network(an2, scope_test)

        tq_sks: list[ScopedKey] = n4js.query_taskhubs()
        assert len(tq_sks) == 2
        assert all([isinstance(i, ScopedKey) for i in tq_sks])

        tq_dict: dict[ScopedKey, TaskHub] = n4js.query_taskhubs(return_gufe=True)
        assert len(tq_dict) == 2
        assert all([isinstance(i, TaskHub) for i in tq_dict.values()])

    def test_get_taskhub_actioned_tasks(
        self, n4js: Neo4jStore, network_tyk2, scope_test
    ):
        an = network_tyk2
        network_sk, taskhub_sk, _ = n4js.assemble_network(an, scope_test)
        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        task_sks = n4js.create_tasks([transformation_sk] * 5)

        # do not action the tasks yet; should get back nothing
        actioned_tasks = n4js.get_taskhub_actioned_tasks([taskhub_sk])[0]
        assert actioned_tasks == {}

        # action 3 of 5 tasks
        n4js.action_tasks(task_sks[:3], taskhub_sk)

        actioned_tasks = n4js.get_taskhub_actioned_tasks([taskhub_sk])[0]

        assert len(actioned_tasks) == 3
        assert all([task_i in task_sks for task_i in actioned_tasks])

        # check that we get back expected weights
        all([w == 0.5 for w in actioned_tasks.values()])

    def test_get_task_actioned_networks(
        self, n4js: Neo4jStore, network_tyk2, scope_test
    ):
        an_1 = network_tyk2
        an_2 = network_tyk2.copy_with_replacements(name=an_1.name + "_2")

        network_sk_1, taskhub_sk_1, _ = n4js.assemble_network(an_1, scope_test)
        network_sk_2, taskhub_sk_2, _ = n4js.assemble_network(an_2, scope_test)

        transformation = list(an_1.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        task_sk = n4js.create_task(transformation_sk)

        # do not action the task yet; should get back nothing
        an_sks = n4js.get_task_actioned_networks(task_sk)
        assert an_sks == {}

        n4js.action_tasks([task_sk], taskhub_sk_1)
        n4js.action_tasks([task_sk], taskhub_sk_2)

        an_sks = n4js.get_task_actioned_networks(task_sk)

        assert all([an_sk in an_sks for an_sk in [network_sk_1, network_sk_2]])

        # check that we get back expected weights
        all([w == 0.5 for w in an_sks.values()])

    def test_get_taskhub_weight(self, n4js: Neo4jStore, network_tyk2, scope_test):
        network_sk = n4js.assemble_network(network_tyk2, scope_test)[0]

        q = f"""
        MATCH (network:AlchemicalNetwork {{_scoped_key: '{network_sk}'}})--(taskhub:TaskHub)
        return taskhub.weight
        """

        weight = n4js.execute_query(q).records[0].data()["taskhub.weight"]
        weight_ = n4js.get_taskhub_weight([network_sk])[0]

        assert weight == 0.5
        assert weight_ == 0.5

    def test_set_taskhub_weight(self, n4js: Neo4jStore, network_tyk2, scope_test):
        network_sk = n4js.assemble_network(network_tyk2, scope_test)[0]

        results = n4js.set_taskhub_weight([network_sk], [1.0])
        weight = n4js.get_taskhub_weight([network_sk])[0]

        assert results == [network_sk]
        assert weight == 1.0

        # create three new networks
        network_sks = []
        for i in range(3):
            an = network_tyk2.copy_with_replacements(
                name=network_tyk2.name + f"_test_set_taskhub_weight_{i}"
            )
            network_sk, _, _ = n4js.assemble_network(an, scope_test)
            network_sks.append(network_sk)

        results = n4js.set_taskhub_weight(network_sks, [1.0] * 3)
        weight = n4js.get_taskhub_weight(network_sks)

        assert results == network_sks
        assert weight == [1.0, 1.0, 1.0]

        results = n4js.set_taskhub_weight([network_sks[0]], [0.5])
        weight = n4js.get_taskhub_weight(network_sks)

        assert results == [network_sks[0]]
        assert weight == [0.5, 1.0, 1.0]

        wrong_scoped_key = ScopedKey.from_str(str(network_sks[1]) + "noexist")

        results = n4js.set_taskhub_weight(
            [network_sks[0], wrong_scoped_key, network_sks[2]], [0.25] * 3
        )
        weight = n4js.get_taskhub_weight(
            [network_sks[0], wrong_scoped_key, network_sks[2]]
        )

        assert results == [network_sks[0], None, network_sks[2]]
        assert weight == [0.25, None, 0.25]

        results = n4js.set_taskhub_weight(network_sks, [0.5, 0.3, 0.7])
        weight = n4js.get_taskhub_weight(network_sks)

        assert weight == [0.5, 0.3, 0.7]

    def test_action_task(self, n4js: Neo4jStore, network_tyk2, scope_test):
        an = network_tyk2
        network_sk, taskhub_sk, _ = n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create 10 tasks
        task_sks = n4js.create_tasks([transformation_sk] * 10)

        # action the tasks
        n4js.action_tasks(task_sks, taskhub_sk)

        # count tasks actioned
        actioned_task_sks = n4js.get_taskhub_tasks(taskhub_sk)
        assert set(task_sks) == set(actioned_task_sks)
        assert len(task_sks) == 10

        # add a second network, with the transformation above missing
        # try to add a task from that transformation to the new network's hub
        # this should fail
        an2 = AlchemicalNetwork(
            edges=list(an.edges)[1:], name="tyk2_relative_benchmark_-1"
        )
        assert transformation not in an2.edges

        network_sk2, taskhub_sk2, _ = n4js.assemble_network(an2, scope_test)

        task_sks_fail = n4js.action_tasks(task_sks, taskhub_sk2)
        assert all([i is None for i in task_sks_fail])

        # test for APPLIES relationship between an ACTIONED task and a TaskRestartPattern

        ## create a restart pattern, should already create APPLIES relationships with those
        ## already actioned
        n4js.add_task_restart_patterns(taskhub_sk, ["test_pattern"], 5)

        query = """
        MATCH (:TaskRestartPattern)-[applies:APPLIES]->(Task)<-[:ACTIONS]-(:TaskHub {`_scoped_key`: $taskhub_scoped_key})
        // change this so that later tests can show the value was not overwritten
        SET applies.num_retries = 1
        RETURN count(applies) AS applies_count
        """

        ## sanity check that this number makes sense
        applies_count = n4js.execute_query(
            query, taskhub_scoped_key=str(taskhub_sk)
        ).records[0]["applies_count"]

        assert applies_count == 10

        # create 10 more tasks and action them
        task_sks = n4js.create_tasks([transformation_sk] * 10)
        n4js.action_tasks(task_sks, taskhub_sk)

        assert len(n4js.get_taskhub_actioned_tasks([taskhub_sk])[0]) == 20

        # same as above query without the set num_retries = 1
        query = """
        MATCH (:TaskRestartPattern)-[applies:APPLIES]->(:Task)<-[:ACTIONS]-(:TaskHub {`_scoped_key`: $taskhub_scoped_key})
        RETURN count(applies) AS applies_count
        """

        applies_count = n4js.execute_query(
            query, taskhub_scoped_key=str(taskhub_sk)
        ).records[0]["applies_count"]

        assert applies_count == 20

        query = """
        MATCH (:TaskRestartPattern)-[applies:APPLIES]->(:Task)
        RETURN applies
        """

        results = n4js.execute_query(query)

        count_0, count_1 = 0, 0
        for count in map(
            lambda record: record["applies"]["num_retries"], results.records
        ):
            match count:
                case 0:
                    count_0 += 1
                case 1:
                    count_1 += 1
                case _:
                    raise AssertionError(
                        "Unexpected count value found in num_retries field"
                    )

        assert count_0 == count_1 == 10

    def test_action_task_other_statuses(
        self, n4js: Neo4jStore, network_tyk2, scope_test
    ):
        an = network_tyk2
        network_sk, taskhub_sk, _ = n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create 6 tasks
        task_sks = n4js.create_tasks([transformation_sk] * 6)

        # set all but first task to running
        n4js.set_task_running(task_sks[1:])

        # set 1 task for each available status
        n4js.set_task_error(task_sks[2:3])
        n4js.set_task_complete(task_sks[3:4])
        n4js.set_task_invalid(task_sks[4:5])
        n4js.set_task_deleted(task_sks[5:6])

        # action all tasks; only those that are 'waiting', 'running', or
        # 'error' should be actioned
        actioned = n4js.action_tasks(task_sks, taskhub_sk)

        assert actioned[:3] == task_sks[:3]
        assert actioned[3:] == [None] * 3

    def test_action_task_extends(self, n4js: Neo4jStore, network_tyk2, scope_test):
        an = network_tyk2
        network_sk, taskhub_sk, _ = n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create 10 tasks that extend in an EXTENDS chain
        first_task = n4js.create_task(transformation_sk)
        collected_sks = [first_task]
        prev = first_task
        for i in range(9):
            curr = n4js.create_task(transformation_sk, extends=prev)
            collected_sks.append(curr)
            prev = curr

        # action the tasks
        actioned_task_sks = n4js.action_tasks(collected_sks, taskhub_sk)
        assert set(actioned_task_sks) == set(collected_sks)

    def test_get_unclaimed_tasks(
        self, n4js: Neo4jStore, network_tyk2, scope_test, compute_service_id
    ):
        an = network_tyk2
        network_sk, taskhub_sk, _ = n4js.assemble_network(an, scope_test)

        n4js.register_computeservice(
            ComputeServiceRegistration.from_now(compute_service_id)
        )

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create 10 tasks
        task_sks = n4js.create_tasks([transformation_sk] * 10)

        # action the tasks
        n4js.action_tasks(task_sks, taskhub_sk)

        # claim a single task; There is no deterministic ordering of tasks, so
        # simply test that the claimed task is one of the actioned tasks
        claimed = n4js.claim_taskhub_tasks(taskhub_sk, compute_service_id)

        assert claimed[0] in task_sks

        # query for unclaimed tasks
        unclaimed = n4js.get_taskhub_unclaimed_tasks(taskhub_sk)

        assert set(unclaimed) == set(task_sks) - set(claimed)
        assert len(unclaimed) == 9

    def test_get_set_weights(self, n4js: Neo4jStore, network_tyk2, scope_test):
        an = network_tyk2
        network_sk, taskhub_sk, _ = n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create 10 tasks
        task_sks = n4js.create_tasks([transformation_sk] * 10)
        n4js.action_tasks(task_sks, taskhub_sk)

        # weights should all be the default 0.5
        weights = n4js.get_task_weights(task_sks, taskhub_sk)
        assert all([w == 0.5 for w in weights])

        # set weights on the tasks to be all 1.0
        n4js.set_task_weights(task_sks, taskhub_sk, weight=1.0)
        weights = n4js.get_task_weights(task_sks, taskhub_sk)
        assert all([w == 1.0 for w in weights])

    def test_cancel_task(self, n4js, network_tyk2, scope_test):
        an = network_tyk2
        network_sk, taskhub_sk, _ = n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create 10 tasks
        task_sks = n4js.create_tasks([transformation_sk] * 10)

        # action the tasks
        actioned = n4js.action_tasks(task_sks, taskhub_sk)

        # cancel the second and third task we created
        canceled = n4js.cancel_tasks(task_sks[1:3], taskhub_sk)

        # cancel a fake task
        fake_canceled = n4js.cancel_tasks(
            [ScopedKey.from_str("Task-FAKE-test_org-test_campaign-test_project")],
            taskhub_sk,
        )

        assert fake_canceled[0] is None

        # check that the hub has the contents we expect
        q = """
        MATCH (:TaskHub {_scoped_key: $taskhub_scoped_key})-[:ACTIONS]->(task:Task)
        RETURN task._scoped_key AS task_scoped_key
        """

        tasks = n4js.execute_query(q, taskhub_scoped_key=str(taskhub_sk))
        tasks = [
            ScopedKey.from_str(record["task_scoped_key"]) for record in tasks.records
        ]

        assert len(tasks) == 8
        assert set(tasks) == set(actioned) - set(canceled)

        # create a TaskRestartPattern
        n4js.add_task_restart_patterns(taskhub_sk, ["Test pattern"], 1)

        query = """
        MATCH (:TaskHub {`_scoped_key`: $taskhub_scoped_key})<-[:ENFORCES]-(:TaskRestartPattern)-[applies:APPLIES]->(:Task)
        RETURN count(applies) AS applies_count
        """

        assert (
            n4js.execute_query(query, taskhub_scoped_key=str(taskhub_sk)).records[0][
                "applies_count"
            ]
            == 8
        )

        # cancel the fourth and fifth task we created
        canceled = n4js.cancel_tasks(task_sks[3:5], taskhub_sk)

        assert (
            n4js.execute_query(query, taskhub_scoped_key=str(taskhub_sk)).records[0][
                "applies_count"
            ]
            == 6
        )

    def test_get_taskhub_tasks(self, n4js, network_tyk2, scope_test):
        an = network_tyk2
        network_sk, taskhub_sk, _ = n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create 10 tasks
        task_sks = n4js.create_tasks([transformation_sk] * 10)

        # action the tasks
        actioned = n4js.action_tasks(task_sks, taskhub_sk)
        assert len(actioned) == 10

        # get the full hub back; no particular order
        task_sks = n4js.get_taskhub_tasks(taskhub_sk)

        # no particular order so must check that the sets are equal
        assert set(actioned) == set(task_sks)

        # try getting back as gufe objects instead
        tasks = n4js.get_taskhub_tasks(taskhub_sk, return_gufe=True)

        assert all([t.key == tsk.gufe_key for t, tsk in zip(tasks.values(), task_sks)])

    def test_claim_taskhub_tasks(self, n4js: Neo4jStore, network_tyk2, scope_test):
        an = network_tyk2
        network_sk, taskhub_sk, _ = n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create 10 tasks
        N = 10
        task_sks = n4js.create_tasks([transformation_sk] * N)

        # shuffle the tasks; want to check that order of claiming is unrelated
        # to order created
        random.shuffle(task_sks)

        # try to claim from an empty hub
        csid = ComputeServiceID.new_from_name("early_bird_task_handler")
        n4js.register_computeservice(ComputeServiceRegistration.from_now(csid))
        nothing = n4js.claim_taskhub_tasks(taskhub_sk, csid)

        assert nothing[0] is None

        # action the tasks
        n4js.action_tasks(task_sks, taskhub_sk)

        # claim a single task; there is no deterministic ordering of tasks, so
        # simply test that the claimed task is one of the actioned tasks
        csid = ComputeServiceID.new_from_name("the_best_task_handler")
        n4js.register_computeservice(ComputeServiceRegistration.from_now(csid))
        claimed = n4js.claim_taskhub_tasks(taskhub_sk, csid)

        assert claimed[0] in task_sks
        N -= 1

        # filter out the claimed task so that we have clean list of remaining
        # tasks
        remaining_tasks = n4js.get_taskhub_unclaimed_tasks(taskhub_sk)

        # set all tasks to priority 5, first task to priority 1; claim should
        # yield first task
        n4js.set_task_priority(remaining_tasks, 5)
        n4js.set_task_priority([remaining_tasks[0]], 1)

        csid = ComputeServiceID.new_from_name("another_task_handler")
        n4js.register_computeservice(ComputeServiceRegistration.from_now(csid))
        claimed2 = n4js.claim_taskhub_tasks(taskhub_sk, csid)
        assert claimed2[0] == remaining_tasks[0]
        N -= 1

        remaining_tasks = n4js.get_taskhub_unclaimed_tasks(taskhub_sk)

        # next task claimed should be one of the remaining tasks
        csid = ComputeServiceID.new_from_name("yet_another_task_handler")
        n4js.register_computeservice(ComputeServiceRegistration.from_now(csid))
        claimed3 = n4js.claim_taskhub_tasks(taskhub_sk, csid)
        assert claimed3[0] in remaining_tasks
        N -= 1

        remaining_tasks = n4js.get_taskhub_unclaimed_tasks(taskhub_sk)

        # try to claim multiple tasks
        csid = ComputeServiceID.new_from_name("last_task_handler")
        n4js.register_computeservice(ComputeServiceRegistration.from_now(csid))
        claimed4 = n4js.claim_taskhub_tasks(taskhub_sk, csid, count=4)
        assert len(claimed4) == 4
        for sk in claimed4:
            assert sk in remaining_tasks
        N -= 4

        # exhaust the hub
        _ = n4js.claim_taskhub_tasks(taskhub_sk, csid, count=N)

        # try to claim from a hub with no tasks available
        claimed6 = n4js.claim_taskhub_tasks(taskhub_sk, csid, count=2)
        assert claimed6 == [None] * 2

    def test_claim_taskhub_tasks_protocol_split(
        self, n4js: Neo4jStore, network_tyk2, scope_test
    ):
        an = network_tyk2
        network_sk, taskhub_sk, _ = n4js.assemble_network(an, scope_test)

        def reducer(collection, transformation):
            protocol = transformation.protocol.__class__
            if len(collection[protocol]) >= 3:
                return collection
            sk = n4js.get_scoped_key(transformation, scope_test)
            collection[transformation.protocol.__class__].append(sk)
            return collection

        transformations = reduce(
            reducer,
            an.edges,
            {DummyProtocolA: [], DummyProtocolB: [], DummyProtocolC: []},
        )

        transformation_sks = [
            value for _, values in transformations.items() for value in values
        ]

        task_sks = n4js.create_tasks(transformation_sks)
        assert len(task_sks) == 9

        # action the tasks
        n4js.action_tasks(task_sks, taskhub_sk)
        assert len(n4js.get_taskhub_unclaimed_tasks(taskhub_sk)) == 9

        csid = ComputeServiceID.new_from_name("another_task_handler")
        n4js.register_computeservice(ComputeServiceRegistration.from_now(csid))

        claimedA = n4js.claim_taskhub_tasks(
            taskhub_sk, csid, protocols=["DummyProtocolA"], count=9
        )

        assert len([sk for sk in claimedA if sk]) == 3

        claimedBC = n4js.claim_taskhub_tasks(
            taskhub_sk, csid, protocols=["DummyProtocolB", "DummyProtocolC"], count=9
        )

        assert len([sk for sk in claimedBC if sk]) == 6

    def test_claim_taskhub_tasks_deregister(
        self, n4js: Neo4jStore, network_tyk2, scope_test
    ):
        """Test that deregistration clears active claims on Tasks."""
        an = network_tyk2
        network_sk, taskhub_sk, _ = n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create 10 tasks
        N = 10
        task_sks = n4js.create_tasks([transformation_sk] * N)

        # action the tasks
        n4js.action_tasks(task_sks, taskhub_sk)

        # try to claim multiple tasks
        csid = ComputeServiceID.new_from_name("task_handler")
        n4js.register_computeservice(ComputeServiceRegistration.from_now(csid))
        claimed4 = n4js.claim_taskhub_tasks(taskhub_sk, csid, count=4)
        assert len(claimed4) == 4

        res = n4js.execute_query(f"""
        match (cs:ComputeServiceRegistration {{identifier: '{csid}'}})-[:CLAIMS]->(t:Task)
        with t.status as status
        return status
        """)

        # check that all tasks in a running state
        statuses = [rec["status"] for rec in res.records]
        assert set(statuses) == {"running"}

        # deregister service
        _ = n4js.deregister_computeservice(csid)

        # check that all tasks are in a waiting state after deregistering
        res = n4js.execute_query("""
        match (t:Task) where t.status = 'waiting'
        with t._scoped_key as sk
        return sk
        """)

        task_scoped_keys = [rec["sk"] for rec in res.records]
        assert len(set(task_scoped_keys)) == 10

    def test_action_claim_task_extends(
        self, n4js: Neo4jStore, network_tyk2, scope_test
    ):
        # tests the ability to action and claim a set of tasks in an
        # EXTENDS chain
        an = network_tyk2
        network_sk, taskhub_sk, _ = n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create 10 tasks that extend in an EXTENDS chain
        first_task = n4js.create_task(transformation_sk)
        collected_sks = [first_task]
        prev = first_task
        for i in range(9):
            curr = n4js.create_task(transformation_sk, extends=prev)
            collected_sks.append(curr)
            prev = curr

        # action the tasks
        actioned_task_sks = n4js.action_tasks(collected_sks, taskhub_sk)
        assert set(actioned_task_sks) == set(collected_sks)

        csid = ComputeServiceID.new_from_name("task_handler")
        n4js.register_computeservice(ComputeServiceRegistration.from_now(csid))

        # claim the first task
        claimed_task_sks = n4js.claim_taskhub_tasks(taskhub_sk, csid)

        assert claimed_task_sks == collected_sks[:1]

        # claim the next 9 tasks
        claimed_task_sks = n4js.claim_taskhub_tasks(taskhub_sk, csid, count=9)
        # oops the extends task is still running!
        assert claimed_task_sks == [None] * 9

        # complete the extends task
        n4js.set_task_complete([first_task])

        # claim the next task again
        claimed_task_sks = n4js.claim_taskhub_tasks(taskhub_sk, csid, count=1)
        assert claimed_task_sks == collected_sks[1:2]

    def test_action_claim_task_extends_non_extends(
        self, n4js: Neo4jStore, network_tyk2, scope_test
    ):
        # tests the ability to action and claim a set of tasks that have a mix of
        # EXTENDS and non-EXTENDS tasks
        an = network_tyk2
        network_sk, taskhub_sk, _ = n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create 10 tasks that extend in an EXTENDS chain
        first_task = n4js.create_task(transformation_sk)
        collected_sks = [first_task]
        prev = first_task
        for i in range(9):
            curr = n4js.create_task(transformation_sk, extends=prev)
            collected_sks.append(curr)
            prev = curr

        # create another two tasks that don't extend anything
        extra_task_1 = n4js.create_task(transformation_sk)
        extra_task_2 = n4js.create_task(transformation_sk)
        extra_tasks = [extra_task_1, extra_task_2]
        collected_sks.extend(extra_tasks)

        # action the tasks
        actioned_task_sks = n4js.action_tasks(collected_sks, taskhub_sk)
        assert set(actioned_task_sks) == set(collected_sks)

        csid = ComputeServiceID.new_from_name("task_handler")
        n4js.register_computeservice(ComputeServiceRegistration.from_now(csid))

        # claim the first task **3** tasks, this set should be the first extends
        # task and the two non-extends tasks
        claimed_task_sks = n4js.claim_taskhub_tasks(taskhub_sk, csid, count=3)

        assert set(claimed_task_sks) == set([first_task] + extra_tasks)

        # claim the next 10 tasks
        claimed_task_sks = n4js.claim_taskhub_tasks(taskhub_sk, csid, count=10)
        # oops the extends task is still running and there should be no other tasks to grab
        assert claimed_task_sks == [None] * 10

        # complete the extends task
        n4js.set_task_complete([first_task])

        # claim the next task again
        claimed_task_sks = n4js.claim_taskhub_tasks(taskhub_sk, csid, count=1)
        assert claimed_task_sks == collected_sks[1:2]

    def test_action_claim_task_extends_bifuricating(
        self, n4js: Neo4jStore, network_tyk2, scope_test
    ):
        # tests the ability to action and claim a set of tasks in an
        # EXTENDS chain
        an = network_tyk2
        network_sk, taskhub_sk, _ = n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create 7 tasks that extend in a bifuricating  EXTENDS chain

        first_task = n4js.create_task(transformation_sk)

        layer_two_1 = n4js.create_task(transformation_sk, extends=first_task)
        layer_two_2 = n4js.create_task(transformation_sk, extends=first_task)

        layer_three_1 = n4js.create_task(transformation_sk, extends=layer_two_1)
        layer_three_2 = n4js.create_task(transformation_sk, extends=layer_two_1)
        layer_three_3 = n4js.create_task(transformation_sk, extends=layer_two_2)
        layer_three_4 = n4js.create_task(transformation_sk, extends=layer_two_2)

        collected_sks = [
            first_task,
            layer_two_1,
            layer_two_2,
            layer_three_1,
            layer_three_2,
            layer_three_3,
            layer_three_4,
        ]
        # action the tasks
        actioned_task_sks = n4js.action_tasks(collected_sks, taskhub_sk)
        assert set(actioned_task_sks) == set(collected_sks)

        csid = ComputeServiceID.new_from_name("task_handler")
        n4js.register_computeservice(ComputeServiceRegistration.from_now(csid))

        # claim the first task
        claimed_task_sks = n4js.claim_taskhub_tasks(taskhub_sk, csid)

        assert claimed_task_sks == [first_task]
        # complete the first task
        n4js.set_task_complete([first_task])

        # claim the next layer of tasks, should be all of layer two
        claimed_task_sks = n4js.claim_taskhub_tasks(taskhub_sk, csid, count=2)
        assert set(claimed_task_sks) == {layer_two_1, layer_two_2}

        # complete the layer two tasks
        n4js.set_task_complete([layer_two_1, layer_two_2])

        # claim the next layer of tasks, should be all of layer three
        claimed_task_sks = n4js.claim_taskhub_tasks(taskhub_sk, csid, count=4)
        assert set(claimed_task_sks) == {
            layer_three_1,
            layer_three_2,
            layer_three_3,
            layer_three_4,
        }

    def test_claim_task_byweight(self, n4js: Neo4jStore, network_tyk2, scope_test):
        an = network_tyk2
        network_sk, taskhub_sk, _ = n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create 10 tasks
        task_sks = n4js.create_tasks([transformation_sk] * 10)

        # action the tasks
        n4js.action_tasks(task_sks, taskhub_sk)

        # shuffle the tasks; want to check that order of claiming is unrelated
        # to order actioned
        random.shuffle(task_sks)

        # set weights on the tasks to be all 0, disabling them
        n4js.set_task_weights(task_sks, taskhub_sk, weight=0)

        # set the weight of the first task to be 1
        weight_dict = {task_sks[0]: 1.0}
        n4js.set_task_weights(weight_dict, taskhub_sk)

        csid = ComputeServiceID.new_from_name("the_best_task_handler")
        n4js.register_computeservice(ComputeServiceRegistration.from_now(csid))

        # check that the claimed task is the first task
        claimed = n4js.claim_taskhub_tasks(taskhub_sk, csid)
        assert claimed[0] == task_sks[0]

        # claim again; should get None as no other tasks have any weight
        claimed_again = n4js.claim_taskhub_tasks(taskhub_sk, csid)
        assert claimed_again[0] is None

    def test_get_scope_status(self, n4js: Neo4jStore, network_tyk2, scope_test):
        an = network_tyk2
        an_sk = n4js.assemble_network(an, scope_test)[0]

        tf_sks = n4js.get_network_transformations(an_sk)

        task_sks = n4js.create_tasks(tf_sks)

        # try all scopes first
        status = n4js.get_scope_status(Scope())
        assert len(status) == 1
        assert len(task_sks) == status["waiting"]

        # try specific scope
        status = n4js.get_scope_status(scope_test)
        assert len(status) == 1
        assert len(task_sks) == status["waiting"]

        # try a different scope
        status = n4js.get_scope_status(Scope(org="test_org_1"))
        assert status == {}

        # change some task statuses
        n4js.set_task_invalid(task_sks[:10])

        # try specific scope
        status = n4js.get_scope_status(scope_test)
        assert len(status) == 2
        assert status["waiting"] == len(task_sks) - 10
        assert status["invalid"] == 10

    def test_get_scope_status_network_state(
        self, n4js: Neo4jStore, network_tyk2, scope_test
    ):
        # create two AlchemicalNetworks with only 1 shared Transformation
        transformations = list(network_tyk2.edges)

        an1 = AlchemicalNetwork(edges=transformations[:4], name="0 - 3")
        an2 = AlchemicalNetwork(edges=transformations[3:], name="3 - ...")

        # set the first network as active, the second as inactive
        an1_sk, _, _ = n4js.assemble_network(an1, scope_test, state="active")
        an2_sk, _, _ = n4js.assemble_network(an2, scope_test, state="inactive")

        # for each transformation, create 3 tasks
        tf_sks = n4js.query_transformations()
        n4js.create_tasks(list(chain(*[[tf_sk] * 3 for tf_sk in tf_sks])))

        # get scope status; expect to only see task statuses for
        # transformations in active network by default
        statuses = n4js.get_scope_status(scope_test)

        assert len(statuses) == 1
        assert statuses["waiting"] == len(an1.edges) * 3

        # get inactive task status counts
        statuses = n4js.get_scope_status(scope_test, network_state="inactive")

        assert len(statuses) == 1
        assert statuses["waiting"] == len(an2.edges) * 3

        # get all task status counts;
        # show that status counts are not double counted
        statuses = n4js.get_scope_status(scope_test, network_state=None)

        assert len(statuses) == 1
        assert statuses["waiting"] == len(network_tyk2.edges) * 3

        # set the inactive network to active, then get status counts
        n4js.set_network_state([an2_sk], states=["active"])

        statuses = n4js.get_scope_status(scope_test)

        assert len(statuses) == 1
        assert statuses["waiting"] == len(network_tyk2.edges) * 3

        # set all networks to not active, get status counts
        n4js.set_network_state([an1_sk, an2_sk], states=["inactive", "deleted"])

        statuses = n4js.get_scope_status(scope_test)

        assert len(statuses) == 0

    def test_get_network_status(self, n4js: Neo4jStore, network_tyk2, scope_test):
        an = network_tyk2
        an_sk = n4js.assemble_network(an, scope_test)[0]

        tf_sks = n4js.get_network_transformations(an_sk)

        task_sks = n4js.create_tasks(tf_sks)

        status = n4js.get_network_status([an_sk])[0]
        assert len(status) == 1
        assert status["waiting"] == len(task_sks)

        # change some task statuses
        n4js.set_task_invalid(task_sks[:10])

        status = n4js.get_network_status([an_sk])[0]
        assert len(status) == 2
        assert status["waiting"] == len(task_sks) - 10
        assert status["invalid"] == 10

    def test_get_transformation_status(
        self, n4js: Neo4jStore, network_tyk2, scope_test
    ):
        an = network_tyk2
        an_sk = n4js.assemble_network(an, scope_test)[0]

        tf_sks = n4js.get_network_transformations(an_sk)[:3]

        task_sks = []
        for tf_sk in tf_sks:
            task_sks.append(n4js.create_tasks([tf_sk] * 3))

            status = n4js.get_transformation_status(tf_sk)
            assert status == {"waiting": 3}

        for tf_task_sks in task_sks:
            # change some task statuses
            n4js.set_task_invalid(tf_task_sks[:1])

        for tf_sk in tf_sks:
            status = n4js.get_transformation_status(tf_sk)
            assert status == {"waiting": 2, "invalid": 1}

    def test_set_task_result(self, n4js: Neo4jStore, network_tyk2, scope_test, tmpdir):
        an = network_tyk2
        network_sk, taskhub_sk, _ = n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create a task; compute its result, and attempt to submit it
        task_sk = n4js.create_task(transformation_sk)

        transformation, protocoldag_prev = n4js.get_task_transformation(task_sk)
        protocoldag = transformation.create(
            extends=protocoldag_prev,
            name=str(task_sk),
        )

        # execute the task
        with tmpdir.as_cwd():
            shared_basedir = Path("shared").absolute()
            shared_basedir.mkdir()
            scratch_basedir = Path("scratch").absolute()
            scratch_basedir.mkdir()

            protocoldagresult = execute_DAG(
                protocoldag,
                shared_basedir=shared_basedir,
                scratch_basedir=scratch_basedir,
            )

        pdr_ref = ProtocolDAGResultRef(
            scope=task_sk.scope, obj_key=protocoldagresult.key, ok=True
        )

        # try to push the result
        n4js.set_task_result(task_sk, pdr_ref)

        n = n4js.execute_query("""
                match (n:ProtocolDAGResultRef)<-[:RESULTS_IN]-(t:Task)
                return n
                """).records[0]["n"]

        assert n["location"] == pdr_ref.location
        assert n["obj_key"] == str(protocoldagresult.key)

    def test_get_task_results(
        self,
        n4js: Neo4jStore,
        network_tyk2,
        scope_test,
        transformation,
        protocoldagresults,
    ):
        an = network_tyk2
        n4js.assemble_network(an, scope_test)
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create a task; pretend we computed it, submit reference for pre-baked
        # result
        task_sk = n4js.create_task(transformation_sk)

        pdr_ref = ProtocolDAGResultRef(
            scope=task_sk.scope,
            obj_key=protocoldagresults[0].key,
            ok=protocoldagresults[0].ok(),
        )

        # push the result
        pdr_ref_sk = n4js.set_task_result(task_sk, pdr_ref)

        # get the result back
        pdr_ref_sks = n4js.get_task_results(task_sk)

        assert len(pdr_ref_sks) == 1
        assert pdr_ref_sk in pdr_ref_sks

        # try doing it again; should be idempotent
        n4js.set_task_result(task_sk, pdr_ref)
        pdr_ref_sks = n4js.get_task_results(task_sk)

        assert len(pdr_ref_sks) == 1
        assert pdr_ref_sk in pdr_ref_sks

        # if we add a different result, should now have 2
        pdr_ref2 = ProtocolDAGResultRef(
            scope=task_sk.scope,
            obj_key=protocoldagresults[1].key,
            ok=protocoldagresults[1].ok(),
        )

        # push the result
        pdr_ref2_sk = n4js.set_task_result(task_sk, pdr_ref2)

        # get the result back
        pdr_ref_sks = n4js.get_task_results(task_sk)

        assert len(pdr_ref_sks) == 2
        assert pdr_ref_sk in pdr_ref_sks
        assert pdr_ref2_sk in pdr_ref_sks

    def test_get_task_failures(
        self,
        n4js: Neo4jStore,
        network_tyk2_failure,
        scope_test,
        transformation_failure,
        protocoldagresults_failure,
    ):
        an = network_tyk2_failure
        n4js.assemble_network(an, scope_test)
        transformation_sk = n4js.get_scoped_key(transformation_failure, scope_test)

        # create a task; pretend we computed it, submit reference for pre-baked
        # result
        task_sk = n4js.create_task(transformation_sk)

        pdr_ref = ProtocolDAGResultRef(
            scope=task_sk.scope,
            obj_key=protocoldagresults_failure[0].key,
            ok=protocoldagresults_failure[0].ok(),
        )

        # push the result
        pdr_ref_sk = n4js.set_task_result(task_sk, pdr_ref)

        # try get results back
        pdr_ref_sks = n4js.get_task_results(task_sk)

        assert len(pdr_ref_sks) == 0
        assert pdr_ref_sk not in pdr_ref_sks

        # try to get failure back
        failure_pdr_ref_sks = n4js.get_task_failures(task_sk)

        assert len(failure_pdr_ref_sks) == 1
        assert pdr_ref_sk in failure_pdr_ref_sks

        # try doing it again; should be idempotent
        n4js.set_task_result(task_sk, pdr_ref)
        failure_pdr_ref_sks = n4js.get_task_failures(task_sk)

        assert len(failure_pdr_ref_sks) == 1
        assert pdr_ref_sk in failure_pdr_ref_sks

        # if we add a different failure, should now have 2
        pdr_ref2 = ProtocolDAGResultRef(
            scope=task_sk.scope,
            obj_key=protocoldagresults_failure[1].key,
            ok=protocoldagresults_failure[1].ok(),
        )

        # push the result
        pdr_ref2_sk = n4js.set_task_result(task_sk, pdr_ref2)

        # get the result back
        failure_pdr_ref_sks = n4js.get_task_failures(task_sk)

        assert len(failure_pdr_ref_sks) == 2
        assert pdr_ref_sk in failure_pdr_ref_sks
        assert pdr_ref2_sk in failure_pdr_ref_sks

    @pytest.mark.parametrize("failure_count", (1, 2, 3, 4))
    def test_add_protocol_dag_result_ref_traceback(
        self,
        network_tyk2_failure,
        n4js,
        scope_test,
        transformation_failure,
        protocoldagresults_failure,
        failure_count: int,
    ):

        an = network_tyk2_failure.copy_with_replacements(
            name=network_tyk2_failure.name
            + "_test_add_protocol_dag_result_ref_traceback"
        )
        n4js.assemble_network(an, scope_test)
        transformation_scoped_key = n4js.get_scoped_key(
            transformation_failure, scope_test
        )

        # create a task; pretend we computed it, submit reference for pre-baked
        # result
        task_scoped_key = n4js.create_task(transformation_scoped_key)

        protocol_unit_failure = protocoldagresults_failure[0].protocol_unit_failures[0]

        pdrr = ProtocolDAGResultRef(
            scope=task_scoped_key.scope,
            obj_key=protocoldagresults_failure[0].key,
            ok=protocoldagresults_failure[0].ok(),
        )

        # push the result
        pdrr_scoped_key = n4js.set_task_result(task_scoped_key, pdrr)

        # simulating many failures
        protocol_unit_failures = []
        for failure_index in range(failure_count):
            protocol_unit_failures.append(
                protocol_unit_failure.copy_with_replacements(
                    traceback=protocol_unit_failure.traceback + "_" + str(failure_index)
                )
            )

        n4js.add_protocol_dag_result_ref_tracebacks(
            protocol_unit_failures, pdrr_scoped_key
        )

        query = """
        MATCH (traceback:Tracebacks)-[:DETAILS]->(:ProtocolDAGResultRef {`_scoped_key`: $pdrr_scoped_key})
        RETURN traceback
        """

        results = n4js.execute_query(query, pdrr_scoped_key=str(pdrr_scoped_key))

        returned_tracebacks = results.records[0]["traceback"]["tracebacks"]

        assert returned_tracebacks == [puf.traceback for puf in protocol_unit_failures]

    ### task restart policies

    class TestTaskRestartPolicy:

        @pytest.mark.parametrize("status", ("complete", "invalid", "deleted"))
        def test_task_status_change(self, n4js, network_tyk2, scope_test, status):
            an = network_tyk2.copy_with_replacements(
                name=network_tyk2.name + "_test_task_status_change"
            )
            _, taskhub_scoped_key, _ = n4js.assemble_network(an, scope_test)
            transformation = list(an.edges)[0]
            transformation_scoped_key = n4js.get_scoped_key(transformation, scope_test)
            task_scoped_keys = n4js.create_tasks([transformation_scoped_key])
            n4js.action_tasks(task_scoped_keys, taskhub_scoped_key)

            n4js.add_task_restart_patterns(taskhub_scoped_key, ["Test pattern"], 10)

            query = """
            MATCH (:TaskRestartPattern)-[:APPLIES]->(task:Task {`_scoped_key`: $task_scoped_key})<-[:ACTIONS]-(:TaskHub {`_scoped_key`: $taskhub_scoped_key})
            RETURN task
            """

            results = n4js.execute_query(
                query,
                task_scoped_key=str(task_scoped_keys[0]),
                taskhub_scoped_key=str(taskhub_scoped_key),
            )

            assert len(results.records) == 1

            if status == "complete":
                n4js.set_task_running(task_scoped_keys)

            assert (
                n4js.set_task_status(task_scoped_keys, TaskStatusEnum[status])[0]
                is not None
            )

            query = """
            MATCH (:TaskRestartPattern)-[:APPLIES]->(task:Task)
            RETURN task
            """

            results = n4js.execute_query(
                query,
                task_scoped_key=str(task_scoped_keys[0]),
                taskhub_scoped_key=str(taskhub_scoped_key),
            )

            assert len(results.records) == 0

        def test_add_task_restart_patterns(self, n4js, network_tyk2, scope_test):
            # create three new alchemical networks (and taskhubs)
            taskhub_sks = []
            for network_index in range(3):
                an = network_tyk2.copy_with_replacements(
                    name=network_tyk2.name
                    + f"_test_add_task_restart_patterns_{network_index}"
                )
                _, taskhub_scoped_key, _ = n4js.assemble_network(an, scope_test)

                # don't action tasks on every network, take every other
                if network_index % 2 == 0:
                    transformation = list(an.edges)[0]
                    transformation_sk = n4js.get_scoped_key(transformation, scope_test)
                    task_sks = n4js.create_tasks([transformation_sk] * 3)
                    n4js.action_tasks(task_sks, taskhub_scoped_key)

                taskhub_sks.append(taskhub_scoped_key)

            # test a shared pattern with and without shared number of restarts
            # this will create 6 unique patterns
            for network_index in range(3):
                taskhub_scoped_key = taskhub_sks[network_index]
                n4js.add_task_restart_patterns(
                    taskhub_scoped_key, ["shared_pattern_and_restarts.+"], 5
                )
                n4js.add_task_restart_patterns(
                    taskhub_scoped_key,
                    ["shared_pattern_and_different_restarts.+"],
                    network_index + 1,
                )

            q = """UNWIND $taskhub_sks AS taskhub_sk
            MATCH (trp: TaskRestartPattern)-[:ENFORCES]->(th: TaskHub {`_scoped_key`: taskhub_sk}) RETURN trp, th
            """

            taskhub_sks = list(map(str, taskhub_sks))
            records = n4js.execute_query(q, taskhub_sks=taskhub_sks).records

            assert len(records) == 6

            taskhub_scoped_key_set = set()
            taskrestartpattern_scoped_key_set = set()

            for record in records:
                taskhub_scoped_key = ScopedKey.from_str(record["th"]["_scoped_key"])
                taskrestartpattern_scoped_key = ScopedKey.from_str(
                    record["trp"]["_scoped_key"]
                )

                taskhub_scoped_key_set.add(taskhub_scoped_key)
                taskrestartpattern_scoped_key_set.add(taskrestartpattern_scoped_key)

            assert len(taskhub_scoped_key_set) == 3
            assert len(taskrestartpattern_scoped_key_set) == 6

            # check that the applies relationships were correctly added

            ## first check that the number of applies relationships is correct and
            ## that the number of retries is zero
            applies_query = """
            MATCH (trp: TaskRestartPattern)-[app:APPLIES {num_retries: 0}]->(task: Task)<-[:ACTIONS]-(th: TaskHub)
            RETURN th, count(app) AS num_applied
            """

            records = n4js.execute_query(applies_query).records

            ### one record per taskhub with tasks actioned, each with six num_applied
            assert len(records) == 2
            assert records[0]["num_applied"] == records[1]["num_applied"] == 6

            applies_nonzero_retries = """
            MATCH (trp: TaskRestartPattern)-[app:APPLIES]->(task: Task)<-[:ACTIONS]-(th: TaskHub)
            WHERE app.num_retries <> 0
            RETURN th, count(app) AS num_applied
            """
            assert len(n4js.execute_query(applies_nonzero_retries).records) == 0

        def test_remove_task_restart_patterns(self, n4js, network_tyk2, scope_test):

            # collect what we expect `get_task_restart_patterns` to return
            expected_results = defaultdict(set)

            # create three new alchemical networks (and taskhubs)
            taskhub_sks = []
            for network_index in range(3):
                an = network_tyk2.copy_with_replacements(
                    name=network_tyk2.name
                    + f"_test_remove_task_restart_patterns_{network_index}"
                )
                _, taskhub_scoped_key, _ = n4js.assemble_network(an, scope_test)
                taskhub_sks.append(taskhub_scoped_key)

            # test a shared pattern with and without shared number of restarts
            # this will create 6 unique patterns
            for network_index in range(3):
                taskhub_scoped_key = taskhub_sks[network_index]
                n4js.add_task_restart_patterns(
                    taskhub_scoped_key, ["shared_pattern_and_restarts.+"], 5
                )
                expected_results[taskhub_scoped_key].add(
                    ("shared_pattern_and_restarts.+", 5)
                )

                n4js.add_task_restart_patterns(
                    taskhub_scoped_key,
                    ["shared_pattern_and_different_restarts.+"],
                    network_index + 1,
                )
                expected_results[taskhub_scoped_key].add(
                    ("shared_pattern_and_different_restarts.+", network_index + 1)
                )

            # remove both patterns enforcing the first taskhub at the same time, two patterns
            target_taskhub = taskhub_sks[0]
            target_patterns = []

            for pattern, _ in expected_results[target_taskhub]:
                target_patterns.append(pattern)

            expected_results[target_taskhub].clear()

            n4js.remove_task_restart_patterns(target_taskhub, target_patterns)
            assert expected_results == n4js.get_task_restart_patterns(taskhub_sks)

            # remove both patterns enforcing the second taskhub one at a time, two patterns
            target_taskhub = taskhub_sks[1]
            # pointer to underlying set, pops will update comparison data structure
            target_patterns = expected_results[target_taskhub]

            pattern, _ = target_patterns.pop()
            n4js.remove_task_restart_patterns(target_taskhub, [pattern])
            assert expected_results == n4js.get_task_restart_patterns(taskhub_sks)

            pattern, _ = target_patterns.pop()
            n4js.remove_task_restart_patterns(target_taskhub, [pattern])
            assert expected_results == n4js.get_task_restart_patterns(taskhub_sks)

        def test_set_task_restart_patterns_max_retries(
            self, n4js, network_tyk2, scope_test
        ):
            network_name = (
                network_tyk2.name + "_test_set_task_restart_patterns_max_retries"
            )
            an = network_tyk2.copy_with_replacements(name=network_name)
            _, taskhub_scoped_key, _ = n4js.assemble_network(an, scope_test)

            pattern_data = [("pattern_1", 5), ("pattern_2", 5), ("pattern_3", 5)]

            n4js.add_task_restart_patterns(
                taskhub_scoped_key,
                patterns=[data[0] for data in pattern_data],
                number_of_retries=5,
            )

            expected_results = {taskhub_scoped_key: set(pattern_data)}

            assert expected_results == n4js.get_task_restart_patterns(
                [taskhub_scoped_key]
            )

            # reflect changing just one max_retry
            new_pattern_1_tuple = ("pattern_1", 1)

            expected_results[taskhub_scoped_key].remove(pattern_data[0])
            expected_results[taskhub_scoped_key].add(new_pattern_1_tuple)

            n4js.set_task_restart_patterns_max_retries(
                taskhub_scoped_key, new_pattern_1_tuple[0], new_pattern_1_tuple[1]
            )

            assert expected_results == n4js.get_task_restart_patterns(
                [taskhub_scoped_key]
            )

            # reflect changing more than one at a time
            new_pattern_2_tuple = ("pattern_2", 2)
            new_pattern_3_tuple = ("pattern_3", 2)

            expected_results[taskhub_scoped_key].remove(pattern_data[1])
            expected_results[taskhub_scoped_key].add(new_pattern_2_tuple)

            expected_results[taskhub_scoped_key].remove(pattern_data[2])
            expected_results[taskhub_scoped_key].add(new_pattern_3_tuple)

            n4js.set_task_restart_patterns_max_retries(
                taskhub_scoped_key, [new_pattern_2_tuple[0], new_pattern_3_tuple[0]], 2
            )

            assert expected_results == n4js.get_task_restart_patterns(
                [taskhub_scoped_key]
            )

        def test_get_task_restart_patterns(self, n4js, network_tyk2, scope_test):
            # create three new alchemical networks (and taskhubs)
            taskhub_sks = []
            for network_index in range(3):
                an = network_tyk2.copy_with_replacements(
                    name=network_tyk2.name
                    + f"_test_add_task_restart_patterns_{network_index}"
                )
                _, taskhub_scoped_key, _ = n4js.assemble_network(an, scope_test)
                taskhub_sks.append(taskhub_scoped_key)

            expected_results = defaultdict(set)
            # test a shared pattern with and without shared number of restarts
            # this will create 6 unique patterns
            for network_index in range(3):
                taskhub_scoped_key = taskhub_sks[network_index]
                n4js.add_task_restart_patterns(
                    taskhub_scoped_key, ["shared_pattern_and_restarts.+"], 5
                )
                expected_results[taskhub_scoped_key].add(
                    ("shared_pattern_and_restarts.+", 5)
                )
                n4js.add_task_restart_patterns(
                    taskhub_scoped_key,
                    ["shared_pattern_and_different_restarts.+"],
                    network_index + 1,
                )
                expected_results[taskhub_scoped_key].add(
                    ("shared_pattern_and_different_restarts.+", network_index + 1)
                )

            taskhub_grouped_patterns = n4js.get_task_restart_patterns(taskhub_sks)

            assert taskhub_grouped_patterns == expected_results

        def test_resolve_task_restarts(
            self,
            n4js_task_restart_policy: Neo4jStore,
        ):
            n4js = n4js_task_restart_policy

            # get the actioned tasks for each taskhub
            taskhub_actioned_tasks = {}
            for taskhub_scoped_key in n4js.query_taskhubs():
                taskhub_actioned_tasks[taskhub_scoped_key] = set(
                    n4js.get_taskhub_actioned_tasks([taskhub_scoped_key])[0]
                )

            restart_patterns = n4js.get_task_restart_patterns(
                list(taskhub_actioned_tasks.keys())
            )

            # create a map of the transformations and all of the tasks that perform them
            transformation_tasks: dict[ScopedKey, list[ScopedKey]] = defaultdict(list)
            for task in n4js.query_tasks(status=TaskStatusEnum.waiting.value):
                transformation_scoped_key, _ = n4js.get_task_transformation(
                    task, return_gufe=False
                )
                transformation_tasks[transformation_scoped_key].append(task)

            # get a list of all tasks for more convient calls of the resolve method
            all_tasks = []
            for task_group in transformation_tasks.values():
                all_tasks.extend(task_group)

            taskhub_scoped_key_no_policy = None
            taskhub_scoped_key_with_policy = None

            # bind taskhub scoped keys to variables for convenience later
            for taskhub_scoped_key, patterns in restart_patterns.items():
                if not patterns:
                    taskhub_scoped_key_no_policy = taskhub_scoped_key
                    continue
                else:
                    taskhub_scoped_key_with_policy = taskhub_scoped_key
                    continue

                if patterns and taskhub_scoped_key_with_policy:
                    raise AssertionError("More than one TaskHub has restart patterns")

            assert (
                taskhub_scoped_key_no_policy
                and taskhub_scoped_key_with_policy
                and (taskhub_scoped_key_no_policy != taskhub_scoped_key_with_policy)
            )

            # we first check the behavior involving tasks that are actioned by both taskhubs
            # this involves confirming:
            #
            # 1. Completed Tasks do not have an actions relationship with either TaskHub
            # 2. A Task entering the error state is switched back to waiting if any restart patterns apply
            # 3. A Task entering the error state is left in the error state if no patterns apply and only the TaskHub
            #    without an enforcing task restart policy actions the Task
            #
            # Tasks will be set to the error state with a spoofing method, which will create a fake ProtocolDAGResultRef
            # and Tracebacks. This is done since making a protocol fail systematically in the testing environment is not
            # obvious at this time.

            # reduce down all tasks until only the common elements between taskhubs exist
            tasks_actioned_by_all_taskhubs: list[ScopedKey] = list(
                reduce(operator.and_, taskhub_actioned_tasks.values())
            )

            assert len(tasks_actioned_by_all_taskhubs) == 4

            # we're going to just pass the first 2 and fail the second 2
            tasks_to_complete = tasks_actioned_by_all_taskhubs[:2]
            tasks_to_fail = tasks_actioned_by_all_taskhubs[2:]

            complete_tasks(n4js, tasks_to_complete)

            records = n4js.execute_query(
                """
                UNWIND $task_scoped_keys as task_scoped_key
                MATCH (task:Task {_scoped_key: task_scoped_key})-[:RESULTS_IN]->(:ProtocolDAGResultRef)
                RETURN count(task) as task_count
            """,
                task_scoped_keys=list(map(str, tasks_to_complete)),
            ).records

            assert records[0]["task_count"] == 2

            # test the behavior of the compute API
            for i, task in enumerate(tasks_to_fail):
                error_messages = [
                    f"Error message {repeat}, round {i}" for repeat in range(3)
                ]

                fail_task(
                    n4js,
                    task,
                    resolve=False,
                    error_messages=error_messages,
                )

                n4js.resolve_task_restarts(all_tasks)

            # both tasks should have the waiting status and the APPLIES
            # relationship num_retries should have incremented by 1
            query = """
            UNWIND $task_scoped_keys as task_scoped_key
            MATCH (task:Task {`_scoped_key`: task_scoped_key, status: $waiting})<-[:APPLIES {num_retries: 1}]-(:TaskRestartPattern {max_retries: 2})
            RETURN count(DISTINCT task) as renewed_waiting_tasks
            """

            renewed_waiting = n4js.execute_query(
                query,
                task_scoped_keys=list(map(str, tasks_to_fail)),
                waiting=TaskStatusEnum.waiting.value,
            ).records[0]["renewed_waiting_tasks"]

            assert renewed_waiting == 2

            # we want the resolve restarts to cancel a task.
            # deconstruct the tasks to fail, where the first
            # one will be cancelled and the second will continue to wait
            task_to_cancel, task_to_wait = tasks_to_fail

            # error out the first task
            for _ in range(2):
                error_messages = [
                    f"Error message {repeat}, round {i}" for repeat in range(3)
                ]

                fail_task(
                    n4js,
                    task_to_cancel,
                    resolve=False,
                    error_messages=error_messages,
                )

                n4js.resolve_task_restarts(tasks_to_fail)

            # check that it is no longer actioned on the enforced taskhub
            assert tasks_are_not_actioned_on_taskhub(
                n4js,
                [task_to_cancel],
                taskhub_scoped_key_with_policy,
            )

            # check that it is still actioned on the unenforced taskhub
            assert not tasks_are_not_actioned_on_taskhub(
                n4js,
                [task_to_cancel],
                taskhub_scoped_key_no_policy,
            )

            # it should still be errored though!
            assert tasks_are_errored(n4js, [task_to_cancel])

            # fail the second task one time
            error_messages = [
                f"Error message {repeat}, round {i}" for repeat in range(3)
            ]

            fail_task(
                n4js,
                task_to_wait,
                resolve=False,
                error_messages=error_messages,
            )

            n4js.resolve_task_restarts(tasks_to_fail)

            # check that the waiting task is actioned on both taskhubs
            assert not tasks_are_not_actioned_on_taskhub(
                n4js,
                [task_to_wait],
                taskhub_scoped_key_with_policy,
            )

            assert not tasks_are_not_actioned_on_taskhub(
                n4js,
                [task_to_wait],
                taskhub_scoped_key_no_policy,
            )

            # it should be waiting
            assert tasks_are_waiting(n4js, [task_to_wait])

    ### authentication

    @pytest.mark.parametrize(
        "credential_type", [CredentialedUserIdentity, CredentialedComputeIdentity]
    )
    def test_create_credentialed_entity(
        self, n4js: Neo4jStore, credential_type: CredentialedEntity
    ):
        user = credential_type(
            identifier="bill",
            hashed_key=hash_key("and ted"),
        )

        cls_name = credential_type.__name__

        n4js.create_credentialed_entity(user)

        n = n4js.execute_query(f"""
            match (n:{cls_name} {{identifier: '{user.identifier}'}})
            return n
            """).records[0]["n"]

        assert n["identifier"] == user.identifier
        assert n["hashed_key"] == user.hashed_key

    @pytest.mark.parametrize(
        "credential_type", [CredentialedUserIdentity, CredentialedComputeIdentity]
    )
    def test_get_credentialed_entity(
        self, n4js: Neo4jStore, credential_type: CredentialedEntity
    ):
        user = credential_type(
            identifier="bill",
            hashed_key=hash_key("and ted"),
        )

        n4js.create_credentialed_entity(user)

        # get the user back
        user_g = n4js.get_credentialed_entity(user.identifier, credential_type)

        assert user_g == user

    @pytest.mark.parametrize(
        "credential_type", [CredentialedUserIdentity, CredentialedComputeIdentity]
    )
    def test_list_credentialed_entities(
        self, n4js: Neo4jStore, credential_type: CredentialedEntity
    ):
        identities = ("bill", "ted", "napoleon")

        for ident in identities:
            user = credential_type(
                identifier=ident,
                hashed_key=hash_key("a string for a key"),
            )

            n4js.create_credentialed_entity(user)

        # get the user back
        identities_ = n4js.list_credentialed_entities(credential_type)

        assert set(identities) == set(identities_)

    @pytest.mark.parametrize(
        "credential_type", [CredentialedUserIdentity, CredentialedComputeIdentity]
    )
    def test_remove_credentialed_entity(
        self, n4js: Neo4jStore, credential_type: CredentialedEntity
    ):
        user = credential_type(
            identifier="bill",
            hashed_key=hash_key("and ted"),
        )

        n4js.create_credentialed_entity(user)

        # get the user back
        user_g = n4js.get_credentialed_entity(user.identifier, credential_type)

        assert user_g == user

        n4js.remove_credentialed_identity(user.identifier, credential_type)
        with pytest.raises(KeyError):
            n4js.get_credentialed_entity(user.identifier, credential_type)

    @pytest.mark.parametrize(
        "credential_type", [CredentialedUserIdentity, CredentialedComputeIdentity]
    )
    @pytest.mark.parametrize(
        "scope_strs", (["*-*-*"], ["a-*-*"], ["a-b-*"], ["a-b-c", "a-b-d"])
    )
    def test_list_scope(
        self,
        n4js: Neo4jStore,
        credential_type: CredentialedEntity,
        scope_strs: list[str],
    ):
        user = credential_type(
            identifier="bill",
            hashed_key=hash_key("and ted"),
        )

        n4js.create_credentialed_entity(user)
        ref_scopes = []
        for scope_str in scope_strs:
            scope = Scope.from_str(scope_str)
            ref_scopes.append(scope)
            n4js.add_scope(user.identifier, credential_type, scope)

        scopes = n4js.list_scopes(user.identifier, credential_type)
        assert set(scopes) == set(ref_scopes)

    @pytest.mark.parametrize(
        "credential_type", [CredentialedUserIdentity, CredentialedComputeIdentity]
    )
    @pytest.mark.parametrize("scope_str", ("*-*-*", "a-*-*", "a-b-*", "a-b-c"))
    def test_add_scope(
        self, n4js: Neo4jStore, credential_type: CredentialedEntity, scope_str: str
    ):
        user = credential_type(
            identifier="bill",
            hashed_key=hash_key("and ted"),
        )

        n4js.create_credentialed_entity(user)

        scope = Scope.from_str(scope_str)

        n4js.add_scope(user.identifier, credential_type, scope)

        q = f"""
        MATCH (n:{credential_type.__name__} {{identifier: '{user.identifier}'}})
        RETURN n
        """
        n = n4js.execute_query(q).records[0]["n"]
        scopes = n["scopes"]
        assert len(scopes) == 1

        new_scope = Scope.from_str(scopes[0])
        assert new_scope == scope

    @pytest.mark.parametrize(
        "credential_type", [CredentialedUserIdentity, CredentialedComputeIdentity]
    )
    def test_add_scope_duplicate(
        self, n4js: Neo4jStore, credential_type: CredentialedEntity
    ):
        user = credential_type(
            identifier="bill",
            hashed_key=hash_key("and ted"),
        )

        n4js.create_credentialed_entity(user)

        scope1 = Scope.from_str("*-*-*")
        scope2 = Scope.from_str("*-*-*")

        n4js.add_scope(user.identifier, credential_type, scope1)
        n4js.add_scope(user.identifier, credential_type, scope2)

        q = f"""
        MATCH (n:{credential_type.__name__} {{identifier: '{user.identifier}'}})
        RETURN n
        """
        n = n4js.execute_query(q).records[0]["n"]
        scopes = n["scopes"]
        assert len(scopes) == 1

        new_scope = Scope.from_str(scopes[0])
        assert new_scope == scope1

    @pytest.mark.parametrize(
        "credential_type", [CredentialedUserIdentity, CredentialedComputeIdentity]
    )
    @pytest.mark.parametrize("scope_str", ("*-*-*", "a-*-*", "a-b-*", "a-b-c"))
    def test_remove_scope(
        self, n4js: Neo4jStore, credential_type: CredentialedEntity, scope_str: str
    ):
        user = credential_type(
            identifier="bill",
            hashed_key=hash_key("and ted"),
        )

        n4js.create_credentialed_entity(user)

        scope = Scope.from_str(scope_str)
        not_removed = Scope.from_str("scope-not-removed")

        n4js.add_scope(user.identifier, credential_type, scope)
        n4js.add_scope(user.identifier, credential_type, not_removed)

        n4js.remove_scope(user.identifier, credential_type, scope)

        scopes = n4js.list_scopes(user.identifier, credential_type)
        assert scope not in scopes
        assert not_removed in scopes

    @pytest.mark.parametrize(
        "credential_type", [CredentialedUserIdentity, CredentialedComputeIdentity]
    )
    @pytest.mark.parametrize("scope_str", ("*-*-*", "a-*-*", "a-b-*", "a-b-c"))
    def test_remove_scope_duplicate(
        self, n4js: Neo4jStore, credential_type: CredentialedEntity, scope_str: str
    ):
        user = credential_type(
            identifier="bill",
            hashed_key=hash_key("and ted"),
        )

        n4js.create_credentialed_entity(user)

        scope = Scope.from_str(scope_str)
        not_removed = Scope.from_str("scope-not-removed")

        n4js.add_scope(user.identifier, credential_type, scope)
        n4js.add_scope(user.identifier, credential_type, not_removed)

        n4js.remove_scope(user.identifier, credential_type, scope)
        n4js.remove_scope(user.identifier, credential_type, scope)

        scopes = n4js.list_scopes(user.identifier, credential_type)
        assert scope not in scopes
        assert not_removed in scopes

    # status-setting function related tests.
    # would be too much boilerplate to test all the functions individually
    # so we parameterize over the methods

    @pytest.fixture()
    def f_set_task_waiting(self, n4js):
        return n4js.set_task_waiting

    @pytest.fixture()
    def f_set_task_running(self, n4js):
        return n4js.set_task_running

    @pytest.fixture()
    def f_set_task_complete(self, n4js):
        return n4js.set_task_complete

    @pytest.fixture()
    def f_set_task_error(self, n4js):
        return n4js.set_task_error

    @pytest.fixture()
    def f_set_task_invalid(self, n4js):
        return n4js.set_task_invalid

    @pytest.fixture()
    def f_set_task_deleted(self, n4js):
        return n4js.set_task_deleted

    # allowed = [running, invalid, deleted]
    # not allowed = [complete, error]
    @pytest.mark.parametrize(
        "status_func, result_status, allowed",
        [
            ("f_set_task_waiting", TaskStatusEnum.waiting, True),
            ("f_set_task_running", TaskStatusEnum.running, True),
            ("f_set_task_complete", TaskStatusEnum.waiting, False),
            ("f_set_task_error", TaskStatusEnum.waiting, False),
            ("f_set_task_invalid", TaskStatusEnum.invalid, True),
            ("f_set_task_deleted", TaskStatusEnum.deleted, True),
        ],
    )
    def test_set_task_status_from_waiting(
        self,
        n4js: Neo4jStore,
        network_tyk2,
        scope_test,
        status_func,
        result_status,
        allowed,
        request,
    ):
        # request param fixture used to get function fixture.
        neo4j_status_op = request.getfixturevalue(status_func)
        an = network_tyk2
        n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create 10 tasks
        task_sks = n4js.create_tasks([transformation_sk] * 10)

        if not allowed:
            with pytest.raises(ValueError, match="Cannot set task"):
                neo4j_status_op(task_sks, raise_error=True)

        tasks_statused = neo4j_status_op(task_sks)
        all_status = n4js.get_task_status(task_sks)

        assert all(s == result_status for s in all_status)
        if not allowed:
            assert all(t is None for t in tasks_statused)
        else:
            assert tasks_statused == task_sks

    # allowed = [waiting, complete, error, invalid, deleted]
    @pytest.mark.parametrize(
        "status_func, result_status, allowed",
        [
            ("f_set_task_waiting", TaskStatusEnum.waiting, True),
            ("f_set_task_running", TaskStatusEnum.running, True),
            ("f_set_task_complete", TaskStatusEnum.complete, True),
            ("f_set_task_error", TaskStatusEnum.error, True),
            ("f_set_task_invalid", TaskStatusEnum.invalid, True),
            ("f_set_task_deleted", TaskStatusEnum.deleted, True),
        ],
    )
    def test_set_task_status_from_running(
        self,
        n4js: Neo4jStore,
        network_tyk2,
        scope_test,
        status_func,
        result_status,
        allowed,
        request,
    ):
        # request param fixture used to get function fixture.
        neo4j_status_op = request.getfixturevalue(status_func)
        an = network_tyk2
        n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create 10 tasks
        task_sks = n4js.create_tasks([transformation_sk] * 10)

        # set all the tasks to running
        n4js.set_task_running(task_sks)

        if not allowed:
            with pytest.raises(ValueError, match="Cannot set task"):
                neo4j_status_op(task_sks, raise_error=True)

        tasks_statused = neo4j_status_op(task_sks)
        all_status = n4js.get_task_status(task_sks)

        assert all(s == result_status for s in all_status)
        if not allowed:
            assert all(t is None for t in tasks_statused)
        else:
            assert tasks_statused == task_sks

    # allowed = [invalid, deleted]
    # not allowed = [waiting, running, error]
    @pytest.mark.parametrize(
        "status_func, result_status, allowed",
        [
            ("f_set_task_waiting", TaskStatusEnum.complete, False),
            ("f_set_task_running", TaskStatusEnum.complete, False),
            ("f_set_task_complete", TaskStatusEnum.complete, True),
            ("f_set_task_error", TaskStatusEnum.complete, False),
            ("f_set_task_invalid", TaskStatusEnum.invalid, True),
            ("f_set_task_deleted", TaskStatusEnum.deleted, True),
        ],
    )
    def test_set_task_status_from_complete(
        self,
        n4js: Neo4jStore,
        network_tyk2,
        scope_test,
        status_func,
        result_status,
        allowed,
        request,
    ):
        # request param fixture used to get function fixture.
        neo4j_status_op = request.getfixturevalue(status_func)
        an = network_tyk2
        n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create 10 tasks
        task_sks = n4js.create_tasks([transformation_sk] * 10)

        # set all the tasks to running
        n4js.set_task_running(task_sks)

        # set all the tasks to complete
        n4js.set_task_complete(task_sks)

        if not allowed:
            with pytest.raises(ValueError, match="Cannot set task"):
                neo4j_status_op(task_sks, raise_error=True)

        tasks_statused = neo4j_status_op(task_sks)
        all_status = n4js.get_task_status(task_sks)

        assert all(s == result_status for s in all_status)
        if not allowed:
            assert all(t is None for t in tasks_statused)
        else:
            assert tasks_statused == task_sks

    # allowed = [invalid, deleted, waiting]
    # not allowed = [running, complete]
    @pytest.mark.parametrize(
        "status_func, result_status, allowed",
        [
            ("f_set_task_waiting", TaskStatusEnum.waiting, True),
            ("f_set_task_running", TaskStatusEnum.error, False),
            ("f_set_task_complete", TaskStatusEnum.error, False),
            ("f_set_task_error", TaskStatusEnum.error, True),
            ("f_set_task_invalid", TaskStatusEnum.invalid, True),
            ("f_set_task_deleted", TaskStatusEnum.deleted, True),
        ],
    )
    def test_set_task_status_from_error(
        self,
        n4js: Neo4jStore,
        network_tyk2,
        scope_test,
        status_func,
        result_status,
        allowed,
        request,
    ):
        # request param fixture used to get function fixture.
        neo4j_status_op = request.getfixturevalue(status_func)
        an = network_tyk2
        n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create 10 tasks
        task_sks = n4js.create_tasks([transformation_sk] * 10)

        # set all the tasks to running
        n4js.set_task_running(task_sks)

        # set all the tasks to error
        n4js.set_task_error(task_sks)

        if not allowed:
            with pytest.raises(ValueError, match="Cannot set task"):
                neo4j_status_op(task_sks, raise_error=True)

        tasks_statused = neo4j_status_op(task_sks)
        all_status = n4js.get_task_status(task_sks)

        assert all(s == result_status for s in all_status)
        if not allowed:
            assert all(t is None for t in tasks_statused)
        else:
            assert tasks_statused == task_sks

    @pytest.mark.parametrize(
        "terminal_status_func, terminal_status",
        [
            ("f_set_task_invalid", TaskStatusEnum.invalid),
            ("f_set_task_deleted", TaskStatusEnum.deleted),
        ],
    )
    @pytest.mark.parametrize(
        "status_func, result_status",
        [
            ("f_set_task_waiting", None),
            ("f_set_task_running", None),
            ("f_set_task_complete", None),
            ("f_set_task_error", None),
            ("f_set_task_invalid", TaskStatusEnum.invalid),
            ("f_set_task_deleted", TaskStatusEnum.deleted),
        ],
    )
    def test_set_task_status_from_terminals(
        self,
        n4js: Neo4jStore,
        network_tyk2,
        scope_test,
        terminal_status_func,
        terminal_status,
        status_func,
        result_status,
        request,
    ):
        # request param fixture used to get function fixture.
        neo4j_status_op = request.getfixturevalue(status_func)
        neo4j_terminal_op = request.getfixturevalue(terminal_status_func)

        an = network_tyk2
        n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create 10 tasks
        task_sks = n4js.create_tasks([transformation_sk] * 10)

        # move it to one of the terminal statuses
        neo4j_terminal_op(task_sks)

        if not neo4j_status_op == neo4j_terminal_op:
            with pytest.raises(ValueError, match="Cannot set task"):
                neo4j_status_op(task_sks, raise_error=True)

        tasks_statused = neo4j_status_op(task_sks)
        all_status = n4js.get_task_status(task_sks)

        if not neo4j_status_op == neo4j_terminal_op:
            assert all(s == terminal_status for s in all_status)
            assert all(t is None for t in tasks_statused)
        else:
            assert tasks_statused == task_sks
            assert all(s == result_status for s in all_status)

    # check that setting complete, invalid or deleted removes the
    # actions relationship with taskhub
    def test_set_task_status_removes_actions_relationship(
        self,
        n4js: Neo4jStore,
        network_tyk2,
        scope_test,
    ):
        an = network_tyk2
        network_sk, taskhub_sk, _ = n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create 3 tasks
        task_sks = n4js.create_tasks([transformation_sk] * 3)

        n4js.action_tasks(task_sks, taskhub_sk)

        csid = ComputeServiceID.new_from_name("claimer")
        n4js.register_computeservice(ComputeServiceRegistration.from_now(csid))

        # claim all the tasks
        n4js.claim_taskhub_tasks(taskhub_sk, csid, count=3)

        q = f"""
        MATCH (taskhub:TaskHub {{_scoped_key: '{taskhub_sk}'}})
        MATCH (taskhub)-[:ACTIONS]->(task:Task)
        return task
        """

        result = n4js.execute_query(q)
        sks = [
            ScopedKey.from_str(record["task"]["_scoped_key"])
            for record in result.records
        ]
        assert set(sks) == set(task_sks)

        # set one to invalid
        n4js.set_task_invalid(task_sks[0:1])
        # set one to deleted
        n4js.set_task_deleted(task_sks[1:2])
        # set one to complete
        n4js.set_task_complete(task_sks[2:3])

        result = n4js.execute_query(q)
        assert not result.records

    def test_set_task_status_removes_actions_relationship_extends(
        self,
        n4js: Neo4jStore,
        network_tyk2,
        scope_test,
    ):
        # tests the ability to action and claim a set of tasks in an
        # EXTENDS chain
        an = network_tyk2
        network_sk, taskhub_sk, _ = n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create 7 tasks that extend in a bifuricating  EXTENDS chain

        first_task = n4js.create_task(transformation_sk)

        layer_two_1 = n4js.create_task(transformation_sk, extends=first_task)
        layer_two_2 = n4js.create_task(transformation_sk, extends=first_task)

        layer_three_1 = n4js.create_task(transformation_sk, extends=layer_two_1)
        layer_three_2 = n4js.create_task(transformation_sk, extends=layer_two_1)
        layer_three_3 = n4js.create_task(transformation_sk, extends=layer_two_2)
        layer_three_4 = n4js.create_task(transformation_sk, extends=layer_two_2)

        collected_sks = [
            first_task,
            layer_two_1,
            layer_two_2,
            layer_three_1,
            layer_three_2,
            layer_three_3,
            layer_three_4,
        ]
        # action the tasks
        n4js.action_tasks(collected_sks, taskhub_sk)

        q = f"""
        MATCH (taskhub:TaskHub {{_scoped_key: '{taskhub_sk}'}})
        MATCH (taskhub)-[:ACTIONS]->(task:Task)
        return task
        """

        result = n4js.execute_query(q)
        sks = [
            ScopedKey.from_str(record["task"]["_scoped_key"])
            for record in result.records
        ]
        assert set(sks) == set(collected_sks)
        assert len(sks) == 7

        # set layer one to invalid, this should invalidate the entire chain
        n4js.set_task_invalid([first_task])

        result = n4js.execute_query(q)
        assert not result.records

        q = """
        MATCH (task:Task)
        WHERE task.status = 'invalid'
        return task
        """
        result = n4js.execute_query(q)
        sks = [
            ScopedKey.from_str(record["task"]["_scoped_key"])
            for record in result.records
        ]
        assert set(sks) == set(collected_sks)
        assert len(sks) == 7

    # check that the status is set correctly through the generic method
    # NOTE: a precondition operation is used for `complete`,`error` as these
    # are not reachable from the default status of `waiting`
    @pytest.mark.parametrize(
        "status, precondition_op",
        [
            (TaskStatusEnum.waiting, None),
            (TaskStatusEnum.running, None),
            (TaskStatusEnum.error, "f_set_task_running"),
            (TaskStatusEnum.complete, "f_set_task_running"),
            (TaskStatusEnum.invalid, None),
            (TaskStatusEnum.deleted, None),
        ],
    )
    def test_set_task_status(
        self,
        n4js: Neo4jStore,
        network_tyk2,
        scope_test,
        status,
        precondition_op,
        request,
    ):
        an = network_tyk2
        n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create a single task
        task_sk = n4js.create_task(transformation_sk)

        # request param fixture used to get function fixture.
        if precondition_op:
            precondition_op = request.getfixturevalue(precondition_op)
            precondition_op([task_sk])

        # set the status
        n4js.set_task_status([task_sk], status)

        # check the status
        assert n4js.get_task_status([task_sk])[0] == status

    def test_get_task_status(
        self,
        n4js: Neo4jStore,
        network_tyk2,
        scope_test,
    ):
        an = network_tyk2
        n4js.assemble_network(an, scope_test)

        transformation = list(an.edges)[0]
        transformation_sk = n4js.get_scoped_key(transformation, scope_test)

        # create 6 tasks
        task_sks = n4js.create_tasks([transformation_sk] * 6)

        # task 0 will remain waiting

        # task 1 will be set to running
        n4js.set_task_running(task_sks[1:2])

        # task 2 will be set to error
        n4js.set_task_running(task_sks[2:3])
        n4js.set_task_error(task_sks[2:3])

        # task 3 will be set to complete
        n4js.set_task_running(task_sks[3:4])
        n4js.set_task_complete(task_sks[3:4])

        # task 4 will be set to invalid
        n4js.set_task_invalid(task_sks[4:5])

        # task 5 will be set to deleted
        n4js.set_task_deleted(task_sks[5:6])

        # now lets try get them back as a list of statuses
        task_statuses = n4js.get_task_status(task_sks)

        assert task_statuses[0] == TaskStatusEnum.waiting
        assert task_statuses[1] == TaskStatusEnum.running
        assert task_statuses[2] == TaskStatusEnum.error
        assert task_statuses[3] == TaskStatusEnum.complete
        assert task_statuses[4] == TaskStatusEnum.invalid
        assert task_statuses[5] == TaskStatusEnum.deleted

    class TestStrategy:

        def test_set_network_strategy(
            self,
            n4js: Neo4jStore,
            network_tyk2,
            scope_test,
        ):
            """Test setting and removing network strategies."""
            an = network_tyk2
            network_sk = n4js.assemble_network(an, scope_test)[0]

            # Create a test strategy
            strategy = DummyStrategy()
            strategy_state = StrategyState(
                mode=StrategyModeEnum.partial,
                status=StrategyStatusEnum.awake,
                max_tasks_per_transformation=5,
            )

            # Set the strategy
            strategy_sk = n4js.set_network_strategy(
                network_sk, strategy, strategy_state
            )
            assert strategy_sk is not None

            # Verify strategy was set
            retrieved_strategy = n4js.get_network_strategy(network_sk)
            assert retrieved_strategy is not None
            assert retrieved_strategy == strategy
            assert retrieved_strategy is strategy

            # Verify strategy state was set
            retrieved_state = n4js.get_network_strategy_state(network_sk)
            assert retrieved_state is not None
            assert retrieved_state.mode == StrategyModeEnum.partial
            assert retrieved_state.status == StrategyStatusEnum.awake
            assert retrieved_state.max_tasks_per_transformation == 5

            # Remove the strategy
            result = n4js.set_network_strategy(network_sk, None)
            assert result is None

            # Verify strategy was removed
            assert n4js.get_network_strategy(network_sk) is None
            assert n4js.get_network_strategy_state(network_sk) is None

        def test_update_strategy_state(
            self,
            n4js: Neo4jStore,
            network_tyk2,
            scope_test,
        ):
            """Test updating strategy state."""
            an = network_tyk2
            network_sk = n4js.assemble_network(an, scope_test)[0]

            # Create and set a strategy
            strategy = DummyStrategy()
            strategy_state = StrategyState(
                mode=StrategyModeEnum.partial, status=StrategyStatusEnum.awake
            )
            n4js.set_network_strategy(network_sk, strategy, strategy_state)

            # Update the strategy state
            new_state = StrategyState(
                mode=StrategyModeEnum.full,
                status=StrategyStatusEnum.dormant,
                iterations=5,
                last_iteration_result_count=10,
            )
            n4js.update_strategy_state(network_sk, new_state)

            # Verify state was updated
            retrieved_state = n4js.get_network_strategy_state(network_sk)
            assert retrieved_state.mode == StrategyModeEnum.full
            assert retrieved_state.status == StrategyStatusEnum.dormant
            assert retrieved_state.iterations == 5
            assert retrieved_state.last_iteration_result_count == 10

        def test_get_strategies_for_execution_filtering(
            self,
            n4js: Neo4jStore,
            network_tyk2,
            scope_test,
        ):
            """Test that get_strategies_for_execution correctly filters strategies."""
            an = network_tyk2

            # Create 4 networks with different strategy states
            networks = []
            for i in range(4):
                network_copy = an.copy_with_replacements(name=f"{an.name}_{i}")
                network_sk = n4js.assemble_network(network_copy, scope_test)[0]
                networks.append(network_sk)

            strategy = DummyStrategy()

            # Network 0: awake + partial (should be returned)
            n4js.set_network_strategy(
                networks[0],
                strategy,
                StrategyState(
                    mode=StrategyModeEnum.partial, status=StrategyStatusEnum.awake
                ),
            )

            # Network 1: dormant + full (should be returned)
            n4js.set_network_strategy(
                networks[1],
                strategy,
                StrategyState(
                    mode=StrategyModeEnum.full, status=StrategyStatusEnum.dormant
                ),
            )

            # Network 2: awake + disabled (should NOT be returned)
            n4js.set_network_strategy(
                networks[2],
                strategy,
                StrategyState(
                    mode=StrategyModeEnum.disabled, status=StrategyStatusEnum.awake
                ),
            )

            # Network 3: error + partial (should NOT be returned)
            n4js.set_network_strategy(
                networks[3],
                strategy,
                StrategyState(
                    mode=StrategyModeEnum.partial, status=StrategyStatusEnum.error
                ),
            )

            # Get strategies for execution
            strategies = n4js.get_strategies_for_execution()

            # Should return exactly 2 strategies (awake+partial and dormant+full)
            assert len(strategies) == 2

            # Extract network keys from returned strategies
            returned_network_keys = {s[0] for s in strategies}
            expected_network_keys = {networks[0], networks[1]}

            assert returned_network_keys == expected_network_keys

            # Verify the returned strategies have correct states
            for network_sk, strategy_obj, strategy_state in strategies:
                if network_sk == networks[0]:
                    assert strategy_state.mode == StrategyModeEnum.partial
                    assert strategy_state.status == StrategyStatusEnum.awake
                elif network_sk == networks[1]:
                    assert strategy_state.mode == StrategyModeEnum.full
                    assert strategy_state.status == StrategyStatusEnum.dormant

    class TestComputeManager:

        @staticmethod
        def confirm_is_registered(
            n4js: Neo4jStore, compute_manager_id: ComputeManagerID
        ):
            """Just check that the registration exists by name and UUID."""
            query = """
            MATCH (cmr: ComputeManagerRegistration {name: $name, uuid: $uuid})
            RETURN cmr.name as name, cmr.uuid as uuid
            """

            results = n4js.execute_query(query, **compute_manager_id.to_dict())

            return True if results.records else False

        @staticmethod
        def confirm_registration_contents(
            n4js: Neo4jStore, cmr: ComputeManagerRegistration
        ):
            """Confirm that database registration information is consistent with registration inputs."""
            query = """
            MATCH (cmr: ComputeManagerRegistration {name: $name, uuid: $uuid})
            RETURN cmr
            """

            results = n4js.execute_query(query, **cmr.to_dict())
            if not results.records:
                return False

            stored = n4js._manager_registration_from_node(results.records[0]["cmr"])
            return cmr.to_dict() == stored.to_dict()

        @staticmethod
        def create_compute_service(
            n4js: Neo4jStore,
            compute_manager_id: str,
            creation_time=None,
            failure_deltas=[],
            name="compute_service",
        ) -> ComputeServiceID:
            creation_time = creation_time or datetime.datetime.now(tz=datetime.UTC)
            failure_times = list(map(lambda td: creation_time + td, failure_deltas))

            registration = ComputeServiceRegistration(
                identifier=ComputeServiceID.new_from_name(name),
                registered=creation_time,
                heartbeat=creation_time,
                failure_times=failure_times,
                manager_name=compute_manager_id.name,
            )

            compute_service_id = n4js.register_computeservice(registration)

            return compute_service_id

        @staticmethod
        def compute_manager_registration_from_name(name: str):
            compute_manager_id = ComputeManagerID.new_from_name(name)

            now = datetime.datetime.now(tz=datetime.UTC)
            return ComputeManagerRegistration(
                name=compute_manager_id.name,
                uuid=compute_manager_id.uuid,
                saturation=0,
                registered=now,
                last_status_update=now,
                status=ComputeManagerStatus.OK,
                detail="",
            )

        def test_register(self, n4js: Neo4jStore):
            cmr_1: ComputeManagerRegistration = (
                self.compute_manager_registration_from_name("testmanager")
            )
            id_1 = n4js.register_computemanager(cmr_1)
            assert id_1 == cmr_1.to_compute_manager_id()
            assert self.confirm_registration_contents(n4js, cmr_1)

            # a second instance under the same name joins the registration
            cmr_2 = self.compute_manager_registration_from_name("testmanager")
            assert n4js.register_computemanager(cmr_2) == id_1
            assert not self.confirm_is_registered(n4js, cmr_2.to_compute_manager_id())

            # an ERROR registration doesn't block, and is joined while live
            n4js.update_compute_manager_status(
                id_1, ComputeManagerStatus.ERROR, detail="broken"
            )
            assert n4js.register_computemanager(cmr_2) == id_1

        def test_register_stale(self, n4js: Neo4jStore):
            cmr_1 = self.compute_manager_registration_from_name("testmanager")
            id_1 = n4js.register_computemanager(cmr_1)
            n4js.update_compute_manager_status(
                id_1,
                ComputeManagerStatus.ERROR,
                detail="broken",
                update_time=datetime.datetime.now(tz=datetime.UTC) - timedelta(hours=2),
            )

            now = datetime.datetime.now(tz=datetime.UTC)
            cmr_2 = self.compute_manager_registration_from_name("testmanager")

            # live within a 3 hour window: joined
            assert (
                n4js.register_computemanager(
                    cmr_2, expire_time=now - timedelta(hours=3)
                )
                == id_1
            )

            # joining renewed it; age it again, then use a 1 hour window
            n4js.update_compute_manager_status(
                id_1,
                ComputeManagerStatus.ERROR,
                detail="broken",
                update_time=now - timedelta(hours=2),
            )
            id_2 = n4js.register_computemanager(
                cmr_2, expire_time=now - timedelta(hours=1)
            )
            assert id_2 == cmr_2.to_compute_manager_id()
            assert not self.confirm_is_registered(n4js, id_1)
            state = n4js.get_compute_manager_state(id_2)
            assert state.registration.status == ComputeManagerStatus.OK

        def test_deregister(self, n4js: Neo4jStore):
            cmr: ComputeManagerRegistration = (
                self.compute_manager_registration_from_name("testmanager")
            )
            compute_manager_id = cmr.to_compute_manager_id()
            n4js.register_computemanager(cmr)

            # the shared registration is left to expire
            n4js.deregister_computemanager(compute_manager_id)
            assert self.confirm_is_registered(n4js, compute_manager_id)

            # and deregistering a missing registration does nothing
            n4js.deregister_computemanager(
                ComputeManagerID.new_from_name("othermanager")
            )

        def test_identities(self, n4js: Neo4jStore):
            first = self.compute_manager_registration_from_name("testmanager")
            second = self.compute_manager_registration_from_name("testmanager")
            n4js.register_computemanager(first, identity="compute-a")
            n4js.register_computemanager(second, identity="compute-b")
            n4js.register_computemanager(second, identity="compute-a")
            state = n4js.get_compute_manager_state(first.to_compute_manager_id())
            assert state.registration.identities == ["compute-a", "compute-b"]

        def test_lookup_by_name(self, n4js: Neo4jStore):
            # an instance that joined can use its own ID
            cmr = self.compute_manager_registration_from_name("testmanager")
            n4js.register_computemanager(cmr)
            other = ComputeManagerID.new_from_name("testmanager")
            state = n4js.get_compute_manager_state(other)
            assert state.registration.uuid == cmr.uuid

        def test_registration_reclaims_services(self, n4js: Neo4jStore):

            cmr: ComputeManagerRegistration = (
                self.compute_manager_registration_from_name("testmanager")
            )
            compute_manager_id = cmr.to_compute_manager_id()
            n4js.register_computemanager(cmr)

            # attach a few compute services
            for _ in range(3):
                self.create_compute_service(n4js, compute_manager_id)

            def services(compute_manager_id):
                _, data = n4js.get_computemanager_instruction(
                    compute_manager_id,
                    datetime.datetime.now(tz=datetime.UTC),
                    3,
                    [Scope()],
                    [],
                )
                return data["compute_service_ids"]

            assert len(services(compute_manager_id)) == 3

            # a new registration replacing this one takes over its services
            cmr_2 = self.compute_manager_registration_from_name("testmanager")
            id_2 = n4js.register_computemanager(
                cmr_2,
                expire_time=datetime.datetime.now(tz=datetime.UTC)
                + timedelta(seconds=1),
            )
            assert id_2 == cmr_2.to_compute_manager_id()
            assert len(services(id_2)) == 3

        def test_clear_errored(self, n4js: Neo4jStore):
            cmr: ComputeManagerRegistration = (
                self.compute_manager_registration_from_name("testmanager")
            )
            compute_manager_id = cmr.to_compute_manager_id()
            n4js.register_computemanager(cmr)
            assert self.confirm_is_registered(n4js, compute_manager_id)

            n4js.update_compute_manager_status(
                compute_manager_id,
                ComputeManagerStatus.ERROR,
                repr(RuntimeError("UnexpectedError")),
            )
            assert self.confirm_is_registered(n4js, compute_manager_id)

            n4js.clear_errored_computemanager(compute_manager_id)
            assert not self.confirm_is_registered(n4js, compute_manager_id)

            # clearing a manager that isn't registered
            with pytest.raises(ComputeManagerNotFoundError):
                n4js.clear_errored_computemanager(compute_manager_id)

            # clearing a manager without the ERROR status
            n4js.register_computemanager(cmr)
            with pytest.raises(ComputeManagerStateError, match="has status OK"):
                n4js.clear_errored_computemanager(compute_manager_id)
            assert self.confirm_is_registered(n4js, compute_manager_id)

        def test_missing_registration(self, n4js: Neo4jStore, scope_test: Scope):
            """Every method that needs a registration raises
            ComputeManagerNotFoundError when there is none."""
            cmr: ComputeManagerRegistration = (
                self.compute_manager_registration_from_name("testmanager")
            )
            compute_manager_id = cmr.to_compute_manager_id()
            now = datetime.datetime.now(tz=datetime.UTC)

            calls = [
                lambda: n4js.get_compute_manager_id("testmanager"),
                lambda: n4js.get_compute_manager_state(compute_manager_id),
                lambda: n4js.clear_errored_computemanager(compute_manager_id),
                lambda: n4js.update_compute_manager_status(
                    compute_manager_id, ComputeManagerStatus.OK, saturation=0
                ),
                lambda: n4js.get_computemanager_instruction(
                    compute_manager_id, now, 3, [scope_test], []
                ),
            ]
            for call in calls:
                with pytest.raises(ComputeManagerNotFoundError):
                    call()

            # deregistering does nothing
            n4js.deregister_computemanager(compute_manager_id)

            # registering with nothing to join creates the registration
            assert n4js.register_computemanager(cmr) == compute_manager_id

        def test_get_instruction(
            self, n4js: Neo4jStore, scope_test: Scope, network_tyk2: AlchemicalNetwork
        ):
            cmr: ComputeManagerRegistration = (
                self.compute_manager_registration_from_name("testmanager")
            )
            compute_manager_id = cmr.to_compute_manager_id()
            n4js.register_computemanager(cmr)

            def get_instruction(forgive_seconds=-60, failures=2, protocols=[]):
                nonlocal n4js, compute_manager_id
                now = datetime.datetime.now(tz=datetime.UTC)
                instruction, instruction_data = n4js.get_computemanager_instruction(
                    compute_manager_id,
                    forgive_time=now + timedelta(seconds=forgive_seconds),
                    max_failures=failures,
                    scopes=[scope_test],
                    protocols=protocols,
                )
                state = ComputeManagerState.from_dict(instruction_data.pop("state"))
                assert state.registration.name == compute_manager_id.name
                return instruction, instruction_data

            # check that a compute manager with no registered compute
            # services is given the OK instruction
            instruction, data = get_instruction()
            assert instruction == ComputeManagerInstruction.OK
            assert data == {"compute_service_ids": [], "num_tasks": 0}

            # creating a failed a compute service with prior failures
            # (3 failures, 30 seconds ago) triggers the SKIP
            # instruction if the forgive time has not been reached,
            # forgive time is 60 seconds ago
            compute_service_id = self.create_compute_service(
                n4js,
                compute_manager_id,
                creation_time=None,
                failure_deltas=[timedelta(seconds=-30)] * 3,
            )

            instruction, data = get_instruction(forgive_seconds=-60)
            assert instruction == ComputeManagerInstruction.SKIP
            assert data == {"compute_service_ids": [compute_service_id]}

            # if we allow up to 3 failures, we should be allowed to grow
            instruction, data = get_instruction(forgive_seconds=-60, failures=3)
            assert instruction == ComputeManagerInstruction.OK
            assert data == {
                "compute_service_ids": [compute_service_id],
                "num_tasks": 0,
            }

            # check with the forgive time set to now and try again
            instruction, data = get_instruction(forgive_seconds=0)
            assert instruction == ComputeManagerInstruction.OK
            assert data == {
                "compute_service_ids": [compute_service_id],
                "num_tasks": 0,
            }

            # Check the number of claimable tasks
            an = network_tyk2
            network_sk, taskhub_sk, _ = n4js.assemble_network(an, scope_test)
            transformation = list(an.edges)[0]
            transformation_sk = n4js.get_scoped_key(transformation, scope_test)

            task_sks = n4js.create_tasks([transformation_sk] * 5)
            n4js.action_tasks(task_sks, taskhub_sk)

            instruction, data = get_instruction(forgive_seconds=0)

            assert data == {
                "compute_service_ids": [compute_service_id],
                "num_tasks": 5,
            }

            # protocol filtration
            instruction, data = get_instruction(
                forgive_seconds=0, protocols=["FakeProtocol"]
            )

            assert data == {
                "compute_service_ids": [compute_service_id],
                "num_tasks": 0,
            }

            instruction, data = get_instruction(
                forgive_seconds=0,
                protocols=[
                    "FakeProtocol",
                    "DummyProtocolA",
                    "DummyProtocolB",
                    "DummyProtocolC",
                ],
            )

            assert data == {
                "compute_service_ids": [compute_service_id],
                "num_tasks": 5,
            }

            # an unregistered compute manager gets no instruction
            n4js._delete_computemanager_registration(compute_manager_id.name)
            with pytest.raises(ComputeManagerNotFoundError):
                get_instruction(forgive_seconds=0)

        def test_update_status(self, n4js: Neo4jStore):

            cmr: ComputeManagerRegistration = (
                self.compute_manager_registration_from_name("testmanager")
            )
            compute_manager_id = cmr.to_compute_manager_id()

            # attempt to update the status before registering
            with pytest.raises(ComputeManagerNotFoundError):
                n4js.update_compute_manager_status(
                    compute_manager_id,
                    ComputeManagerStatus.OK,
                    detail=None,
                    saturation=0,
                )

            n4js.register_computemanager(cmr)

            def get_registration():
                query_get_registration = """
                MATCH (cmr: ComputeManagerRegistration {name: $name, uuid: $uuid})
                RETURN cmr
                """
                return n4js.execute_query(
                    query_get_registration, **compute_manager_id.to_dict()
                ).records[0]["cmr"]

            def get_last_status_update_time():
                return get_registration()["last_status_update"].to_native()

            # updating with OK and test saturation is set correctly
            previous_update_time = get_last_status_update_time()
            n4js.update_compute_manager_status(
                compute_manager_id,
                ComputeManagerStatus.OK,
                saturation=0.25,
            )
            assert previous_update_time < get_last_status_update_time()
            assert get_registration()["saturation"] == 0.25

            # if a detail is provided for OK, a ValueError is raised
            with pytest.raises(
                ValueError,
                match="detail should only be provided for the 'DEGRADED' and 'ERROR' statuses",
            ):
                n4js.update_compute_manager_status(
                    compute_manager_id,
                    ComputeManagerStatus.OK,
                    detail="Needless detail",
                    saturation=0,
                )

            # test omission of saturation with OK
            with pytest.raises(
                ValueError, match="saturation is required for the 'OK' status"
            ):
                n4js.update_compute_manager_status(
                    compute_manager_id, ComputeManagerStatus.OK
                )

            # check that status update time can be set manually, even
            # so far as setting it in the past
            previous_update_time = get_last_status_update_time()
            n4js.update_compute_manager_status(
                compute_manager_id,
                ComputeManagerStatus.OK,
                update_time=datetime.datetime.now(tz=datetime.UTC)
                + timedelta(minutes=-10),
                saturation=0,
            )
            assert previous_update_time > get_last_status_update_time()

            # updating with ERROR and test detail is set correctly
            previous_update_time = get_last_status_update_time()
            n4js.update_compute_manager_status(
                compute_manager_id, ComputeManagerStatus.ERROR, detail="Something"
            )
            assert previous_update_time < get_last_status_update_time()

            # if a detail is not provided for ERROR, a ValueError is raised
            with pytest.raises(
                ValueError, match="detail is required for the 'ERROR' status"
            ):
                n4js.update_compute_manager_status(
                    compute_manager_id, ComputeManagerStatus.ERROR, detail=None
                )

            # try setting a nonsense status
            with pytest.raises(
                ValueError, match='"INVALID" is not a valid ComputeManagerStatus'
            ):
                # try updating with an invalid status
                n4js.update_compute_manager_status(compute_manager_id, "INVALID")

            for invalid_saturation in [-1, 1.01]:
                with pytest.raises(
                    ValueError, match="saturation must be between 0 and 1"
                ):
                    n4js.update_compute_manager_status(
                        compute_manager_id,
                        ComputeManagerStatus.OK,
                        saturation=invalid_saturation,
                    )

        def test_expiration(self, n4js: Neo4jStore):

            cmr: ComputeManagerRegistration = (
                self.compute_manager_registration_from_name("testmanager")
            )
            compute_manager_id = cmr.to_compute_manager_id()
            n4js.register_computemanager(cmr)

            n4js.update_compute_manager_status(
                compute_manager_id,
                ComputeManagerStatus.OK,
                update_time=datetime.datetime.now(tz=datetime.UTC) + timedelta(days=-1),
                saturation=0,
            )

            # attach a few compute services
            for _ in range(3):
                self.create_compute_service(n4js, compute_manager_id)

            now = datetime.datetime.now(tz=datetime.UTC)

            # stale registrations are treated as missing on read
            with pytest.raises(ComputeManagerNotFoundError, match="expired"):
                n4js.get_compute_manager_state(
                    compute_manager_id, expire_time=now + timedelta(hours=-2)
                )

            n4js.expire_computemanager_registrations(now + timedelta(hours=-2))

            # assert the manager is no longer registered
            assert not self.confirm_is_registered(n4js, compute_manager_id)

            # the compute services still exist, even though the manager was
            # removed
            records = n4js.execute_query(
                """
                MATCH (csr:ComputeServiceRegistration {manager_name: $manager_name})
                RETURN csr
                """,
                manager_name=compute_manager_id.name,
            ).records
            assert len(records) == 3

        @staticmethod
        def record(job_name, kind, **kwargs):
            return ComputeManagerJobRecord(
                job_name=job_name,
                kind=kind,
                at=datetime.datetime.now(tz=datetime.UTC),
                **kwargs,
            )

        def test_state_compare_and_set(self, n4js: Neo4jStore):
            cmr = self.compute_manager_registration_from_name("testmanager")
            compute_manager_id = n4js.register_computemanager(cmr)
            version = n4js.get_compute_manager_state(
                compute_manager_id
            ).registration.version

            # two instances decide a transition from the same version
            now = datetime.datetime.now(tz=datetime.UTC)
            applied, state = n4js.update_compute_manager_status(
                compute_manager_id,
                ComputeManagerStatus.DEGRADED,
                detail="too many failures",
                saturation=0.5,
                state_update=ComputeManagerStateUpdate(
                    transition={
                        "pause_cause": "workload",
                        "backoff_seconds": 60,
                        "backoff_until": now + timedelta(seconds=60),
                    },
                    expected_version=version,
                ),
            )
            assert applied
            assert state.registration.status == ComputeManagerStatus.DEGRADED
            assert state.registration.pause_cause == "workload"
            assert state.registration.version == version + 1

            # the other loses: its status is not applied, but its renewal,
            # saturation and records are
            applied, state = n4js.update_compute_manager_status(
                compute_manager_id,
                ComputeManagerStatus.OK,
                saturation=0.25,
                state_update=ComputeManagerStateUpdate(
                    records=[
                        self.record(
                            "testmanager.a",
                            JobRecordKind.FAILURE,
                            ended_at=now,
                            failure_kind="WORKLOAD",
                        )
                    ],
                    expected_version=version,
                ),
            )
            assert not applied
            assert state.registration.status == ComputeManagerStatus.DEGRADED
            assert state.registration.saturation == 0.25
            assert "testmanager.a" in state.records_of(JobRecordKind.FAILURE)

            # an update that changes nothing doesn't increment the version
            applied, state_2 = n4js.update_compute_manager_status(
                compute_manager_id,
                ComputeManagerStatus.DEGRADED,
                detail="too many failures",
                saturation=0.25,
                state_update=ComputeManagerStateUpdate(
                    expected_version=state.registration.version
                ),
            )
            assert applied
            assert state_2.registration.version == state.registration.version

            # only transition fields may be set by a transition
            with pytest.raises(ValueError, match="Not transition fields"):
                n4js.update_compute_manager_status(
                    compute_manager_id,
                    ComputeManagerStatus.OK,
                    saturation=0,
                    state_update=ComputeManagerStateUpdate(
                        transition={"last_healthy_at": now}
                    ),
                )

        def test_state_compare_and_set_replaced(self, n4js: Neo4jStore):
            # a transition decided from a registration since replaced isn't
            # applied, though the new registration has the same version
            cmr_1 = self.compute_manager_registration_from_name("testmanager")
            id_1 = n4js.register_computemanager(cmr_1)
            cmr_2 = self.compute_manager_registration_from_name("testmanager")
            id_2 = n4js.register_computemanager(
                cmr_2,
                expire_time=datetime.datetime.now(tz=datetime.UTC)
                + timedelta(seconds=1),
            )
            assert id_2 != id_1

            applied, state = n4js.update_compute_manager_status(
                id_1,
                ComputeManagerStatus.DEGRADED,
                detail="too many failures",
                saturation=0.5,
                state_update=ComputeManagerStateUpdate(expected_version=0),
            )
            assert not applied
            assert state.registration.uuid == cmr_2.uuid
            assert state.registration.status == ComputeManagerStatus.OK

        def test_expire_after_renewal(self, n4js: Neo4jStore):
            # a registration renewed since it was found stale isn't expired
            cmr = self.compute_manager_registration_from_name("testmanager")
            compute_manager_id = n4js.register_computemanager(cmr)
            n4js.expire_computemanager_registrations(
                datetime.datetime.now(tz=datetime.UTC) - timedelta(hours=1)
            )
            assert self.confirm_is_registered(n4js, compute_manager_id)

        def test_error_history(self, n4js: Neo4jStore):
            cmr = self.compute_manager_registration_from_name("testmanager")
            compute_manager_id = n4js.register_computemanager(cmr)

            def update(status, detail=None, saturation=None):
                n4js.update_compute_manager_status(
                    compute_manager_id,
                    status,
                    detail=detail,
                    saturation=saturation,
                    error_history=3,
                )

            # errors are recorded when the status or detail changes, not on
            # every update
            update(ComputeManagerStatus.DEGRADED, "paused 1", 0)
            update(ComputeManagerStatus.DEGRADED, "paused 1", 0)
            update(ComputeManagerStatus.OK, saturation=0)
            update(ComputeManagerStatus.DEGRADED, "paused 2", 0)
            update(ComputeManagerStatus.DEGRADED, "paused 3", 0)
            update(ComputeManagerStatus.ERROR, "exited")

            # only the most recent are kept, most recent first
            errors = n4js.get_compute_manager_errors("testmanager")
            assert [(e.status, e.detail) for e in errors] == [
                ("ERROR", "exited"),
                ("DEGRADED", "paused 3"),
                ("DEGRADED", "paused 2"),
            ]

            # errors outlive the registration
            n4js.register_computemanager(
                self.compute_manager_registration_from_name("testmanager"),
                expire_time=datetime.datetime.now(tz=datetime.UTC)
                + timedelta(seconds=1),
            )
            assert len(n4js.get_compute_manager_errors("testmanager")) == 3

            overview = n4js.get_compute_manager_overview("testmanager")
            assert overview["state"]["registration"]["status"] == "OK"
            assert not overview["expired"]
            assert len(overview["errors"]) == 3

            n4js.expire_computemanager_registrations(
                datetime.datetime.now(tz=datetime.UTC) + timedelta(seconds=1)
            )
            overview = n4js.get_compute_manager_overview("testmanager")
            assert overview["state"] is None
            assert len(overview["errors"]) == 3

        def test_error_history_retention(self, n4js: Neo4jStore):
            now = datetime.datetime.now(tz=datetime.UTC)
            ids = {}
            for name in ("old", "recent", "live", "partly"):
                ids[name] = n4js.register_computemanager(
                    self.compute_manager_registration_from_name(name)
                )
                for i in range(2):
                    n4js.update_compute_manager_status(
                        ids[name], ComputeManagerStatus.DEGRADED, f"paused {i}", 0
                    )

            def age(name, days, seq=None):
                n4js.execute_query(
                    """
                    MATCH (e:ComputeManagerError {name: $name})
                    WHERE $seq IS NULL OR e.seq = $seq
                    SET e.time = datetime($time)
                    """,
                    name=name,
                    seq=seq,
                    time=(now - timedelta(days=days)).isoformat(),
                )

            age("old", 31)
            age("recent", 29)
            age("live", 31)
            # a history is kept while its most recent entry is
            age("partly", 31, seq=1)
            age("partly", 2, seq=2)

            # expire all but the live registration
            for name in ("old", "recent", "partly"):
                n4js.update_compute_manager_status(
                    ids[name],
                    ComputeManagerStatus.OK,
                    saturation=0,
                    update_time=now - timedelta(hours=2),
                )
            n4js.expire_computemanager_registrations(now - timedelta(hours=1))
            assert self.confirm_is_registered(n4js, ids["live"])

            assert n4js.get_compute_manager_errors("old") == []
            for name in ("recent", "live", "partly"):
                assert len(n4js.get_compute_manager_errors(name)) == 2

            # the retention period is configurable
            n4js.expire_computemanager_registrations(
                now - timedelta(hours=1), error_history_retention=timedelta(days=1)
            )
            assert n4js.get_compute_manager_errors("recent") == []
            assert n4js.get_compute_manager_errors("partly") == []
            assert len(n4js.get_compute_manager_errors("live")) == 2

        def test_events(self, n4js: Neo4jStore):
            cmr = self.compute_manager_registration_from_name("testmanager")
            compute_manager_id = n4js.register_computemanager(cmr)

            def update(event, expected_version):
                return n4js.update_compute_manager_status(
                    compute_manager_id,
                    ComputeManagerStatus.OK,
                    saturation=0,
                    state_update=ComputeManagerStateUpdate(
                        transition={"probation_started_at": None},
                        expected_version=expected_version,
                        events=[event],
                    ),
                )[0]

            # events are recorded only with a transition that applies, so
            # instances racing on one transition record it once
            assert update("Probe passed", 0)
            assert not update("Probe passed", 99)
            errors = n4js.get_compute_manager_errors("testmanager")
            assert [(e.status, e.detail) for e in errors] == [("OK", "Probe passed")]

            # entries recorded together keep their order, and are trimmed in it
            n4js.update_compute_manager_status(
                compute_manager_id,
                ComputeManagerStatus.DEGRADED,
                detail="paused",
                saturation=0,
                state_update=ComputeManagerStateUpdate(events=["first", "second"]),
                error_history=3,
            )
            errors = n4js.get_compute_manager_errors("testmanager")
            assert [e.detail for e in errors] == ["second", "first", "paused"]

        def test_error_history_order(self, n4js: Neo4jStore):
            # an update's time is taken before it waits for the lock, so
            # entries are ordered and trimmed in the order they were recorded,
            # whatever their times
            cmr = self.compute_manager_registration_from_name("testmanager")
            compute_manager_id = n4js.register_computemanager(cmr)
            now = datetime.datetime.now(tz=datetime.UTC)
            for i in range(4):
                n4js.update_compute_manager_status(
                    compute_manager_id,
                    ComputeManagerStatus.DEGRADED,
                    f"paused {i}",
                    0,
                    update_time=now - timedelta(seconds=i),
                    error_history=3,
                )
            errors = n4js.get_compute_manager_errors("testmanager")
            assert [e.detail for e in errors] == ["paused 3", "paused 2", "paused 1"]

        def test_concurrent_error_history(self, n4js: Neo4jStore):
            # writers to one name record in commit order, which the
            # registration's version gives, and trim to the most recent
            cmr = self.compute_manager_registration_from_name("testmanager")
            compute_manager_id = n4js.register_computemanager(cmr)
            now = datetime.datetime.now(tz=datetime.UTC)
            writers = 6
            results = run_concurrently(
                *(
                    lambda i=i: n4js.update_compute_manager_status(
                        compute_manager_id,
                        ComputeManagerStatus.DEGRADED,
                        f"paused {i}",
                        0,
                        update_time=now - timedelta(seconds=i),
                        error_history=4,
                    )
                    for i in range(writers)
                )
            )
            assert not [r for r in results if isinstance(r, Exception)]
            committed = sorted(
                range(writers), key=lambda i: results[i][1].registration.version
            )

            errors = n4js.get_compute_manager_errors("testmanager")
            assert [e.detail for e in errors] == [
                f"paused {i}" for i in reversed(committed[-4:])
            ]
            seqs = n4js.execute_query("""
                MATCH (e:ComputeManagerError {name: "testmanager"})
                RETURN e.seq AS seq ORDER BY seq
                """).records
            assert [r["seq"] for r in seqs] == list(range(writers - 3, writers + 1))

        def test_error_history_none_kept(self, n4js: Neo4jStore):
            cmr = self.compute_manager_registration_from_name("testmanager")
            compute_manager_id = n4js.register_computemanager(cmr)
            n4js.update_compute_manager_status(
                compute_manager_id, ComputeManagerStatus.DEGRADED, "paused 1", 0
            )
            assert len(n4js.get_compute_manager_errors("testmanager")) == 1

            # with no history kept, entries are trimmed as they are recorded
            applied, _ = n4js.update_compute_manager_status(
                compute_manager_id,
                ComputeManagerStatus.DEGRADED,
                "paused 2",
                0,
                state_update=ComputeManagerStateUpdate(events=["an event"]),
                error_history=0,
            )
            assert applied
            assert n4js.get_compute_manager_errors("testmanager") == []

        def test_degraded_expiry_not_noted(self, n4js: Neo4jStore):
            # a manager that reports DEGRADED, as 0.8 managers do when slow,
            # isn't paused, so its expiry resets no pause state
            cmr = self.compute_manager_registration_from_name("testmanager")
            compute_manager_id = n4js.register_computemanager(cmr)
            n4js.update_compute_manager_status(
                compute_manager_id, ComputeManagerStatus.DEGRADED, "slow", 0
            )
            n4js.expire_computemanager_registrations(
                datetime.datetime.now(tz=datetime.UTC) + timedelta(seconds=1)
            )
            errors = n4js.get_compute_manager_errors("testmanager")
            assert [e.detail for e in errors] == ["slow"]

        def test_clear_error_pause_reset_noted(self, n4js: Neo4jStore):
            cmr = self.compute_manager_registration_from_name("testmanager")
            compute_manager_id = n4js.register_computemanager(cmr)
            n4js.update_compute_manager_status(
                compute_manager_id,
                ComputeManagerStatus.ERROR,
                "exited",
                state_update=ComputeManagerStateUpdate(
                    transition={"pause_cause": "permanent", "backoff_seconds": 60}
                ),
            )
            n4js.clear_errored_computemanager(compute_manager_id, error_history=5)

            latest = n4js.get_compute_manager_errors("testmanager")[0]
            assert latest.status == "ERROR"
            assert latest.detail == (
                "The registration was cleared, and its pause state was reset; "
                "it was paused (permanent)"
            )

        @pytest.mark.parametrize("by", ["expiry", "register"])
        def test_pause_reset_noted(self, n4js: Neo4jStore, by):
            cmr = self.compute_manager_registration_from_name("testmanager")
            compute_manager_id = n4js.register_computemanager(cmr)
            n4js.update_compute_manager_status(
                compute_manager_id,
                ComputeManagerStatus.DEGRADED,
                "paused",
                0,
                state_update=ComputeManagerStateUpdate(
                    transition={"pause_cause": "workload", "backoff_seconds": 60}
                ),
            )
            later = datetime.datetime.now(tz=datetime.UTC) + timedelta(seconds=1)
            if by == "expiry":
                n4js.expire_computemanager_registrations(later)
            else:
                n4js.register_computemanager(
                    self.compute_manager_registration_from_name("testmanager"),
                    expire_time=later,
                )

            latest = n4js.get_compute_manager_errors("testmanager")[0]
            assert latest.status == "DEGRADED"
            assert latest.detail == (
                "The registration expired, and its pause state was reset; "
                "it was paused (workload): paused"
            )

            # an OK registration expiring isn't noted
            n4js.expire_computemanager_registrations(
                datetime.datetime.now(tz=datetime.UTC) + timedelta(seconds=1)
            )
            assert n4js.get_compute_manager_errors("testmanager")[0] == latest

        def test_overview_failure_count(self, n4js: Neo4jStore):
            cmr = self.compute_manager_registration_from_name("testmanager")
            compute_manager_id = n4js.register_computemanager(cmr)
            assert (
                n4js.get_compute_manager_overview("othermanager")["failure_count"]
                is None
            )
            assert (
                n4js.get_compute_manager_overview("testmanager")["failure_count"] == 0
            )

            now = datetime.datetime.now(tz=datetime.UTC)
            records = [
                self.record(
                    f"testmanager.{name}",
                    JobRecordKind.FAILURE,
                    ended_at=now - timedelta(minutes=minutes),
                    failure_kind=kind,
                )
                for name, minutes, kind in [
                    ("old", 30, "WORKLOAD"),
                    ("a", 5, "WORKLOAD"),
                    ("b", 4, "WORKLOAD"),
                    ("infra", 3, "INFRASTRUCTURE"),
                ]
            ]
            n4js.update_compute_manager_status(
                compute_manager_id,
                ComputeManagerStatus.OK,
                saturation=0,
                state_update=ComputeManagerStateUpdate(
                    records=records, last_healthy_at=now - timedelta(minutes=10)
                ),
            )
            assert (
                n4js.get_compute_manager_overview("testmanager")["failure_count"] == 2
            )

        def test_overview_expired(self, n4js: Neo4jStore):
            cmr = self.compute_manager_registration_from_name("testmanager")
            n4js.register_computemanager(cmr)
            overview = n4js.get_compute_manager_overview(
                "testmanager",
                expire_time=datetime.datetime.now(tz=datetime.UTC)
                + timedelta(seconds=1),
            )
            assert overview["expired"]

        def test_state_merge(self, n4js: Neo4jStore):
            cmr = self.compute_manager_registration_from_name("testmanager")
            compute_manager_id = n4js.register_computemanager(cmr)
            now = datetime.datetime.now(tz=datetime.UTC)

            def update(**kwargs):
                return n4js.update_compute_manager_status(
                    compute_manager_id,
                    ComputeManagerStatus.OK,
                    saturation=0,
                    state_update=ComputeManagerStateUpdate(**kwargs),
                )[1]

            # records merge by union; the first write of a record wins
            first = self.record(
                "testmanager.a",
                JobRecordKind.FAILURE,
                ended_at=now - timedelta(minutes=5),
                failure_kind="WORKLOAD",
                reason="first",
            )
            again = first.model_copy(update={"reason": "second"})
            update(records=[first])
            state = update(records=[again])
            failures = [r for r in state.records if r.kind == JobRecordKind.FAILURE]
            assert len(failures) == 1 and failures[0].reason == "first"

            # last_healthy_at merges by maximum, and removes failures before it
            state = update(last_healthy_at=now - timedelta(minutes=1))
            assert state.registration.last_healthy_at == now - timedelta(minutes=1)
            assert not state.records_of(JobRecordKind.FAILURE)
            state = update(last_healthy_at=now - timedelta(minutes=10))
            assert state.registration.last_healthy_at == now - timedelta(minutes=1)

            # a handled job's transient records are replaced, and not re-added
            update(
                records=[
                    self.record("testmanager.b", JobRecordKind.ACTIVE),
                    self.record("testmanager.b", JobRecordKind.REGISTERED),
                ]
            )
            state = update(
                records=[
                    self.record("testmanager.b", JobRecordKind.HANDLED, ended_at=now)
                ]
            )
            assert [r.kind for r in state.records] == [JobRecordKind.HANDLED]
            state = update(
                records=[self.record("testmanager.b", JobRecordKind.REGISTERED)]
            )
            assert [r.kind for r in state.records] == [JobRecordKind.HANDLED]

            # forget removes specific records
            update(records=[self.record("testmanager.c", JobRecordKind.UNREGISTERED)])
            state = update(
                forget=[
                    ("testmanager.b", JobRecordKind.HANDLED),
                    ("testmanager.c", JobRecordKind.UNREGISTERED),
                ]
            )
            assert not state.records

            # an outage starts once, and clears
            state = update(outage="start")
            started = state.registration.outage_started_at
            assert started is not None
            state = update(outage="start")
            assert state.registration.outage_started_at == started
            state = update(outage="clear")
            assert state.registration.outage_started_at is None

            # replacing the registration removes its records
            update(records=[self.record("testmanager.d", JobRecordKind.ACTIVE)])
            cmr_2 = self.compute_manager_registration_from_name("testmanager")
            id_2 = n4js.register_computemanager(
                cmr_2,
                expire_time=datetime.datetime.now(tz=datetime.UTC)
                + timedelta(seconds=1),
            )
            assert not n4js.get_compute_manager_state(id_2).records
            assert not n4js.execute_query(
                "MATCH (r:ComputeManagerJobRecord) RETURN r"
            ).records

        def test_register_service_records_registered(self, n4js: Neo4jStore):
            cmr = self.compute_manager_registration_from_name("testmanager")
            compute_manager_id = n4js.register_computemanager(cmr)
            job_name = make_job_name("testmanager")

            def registered():
                state = n4js.get_compute_manager_state(compute_manager_id)
                return set(state.records_of(JobRecordKind.REGISTERED))

            # a service named for one of the manager's jobs is recorded
            self.create_compute_service(n4js, compute_manager_id, name=job_name)
            assert registered() == {job_name}

            # others, such as a service started by hand, or one of a manager
            # whose name extends this one's, are not
            for name in [
                "compute_service",
                "testmanager",
                make_job_name("testmanager.other"),
            ]:
                self.create_compute_service(n4js, compute_manager_id, name=name)
            assert registered() == {job_name}

            # nor is a service of a job that is already handled
            handled = make_job_name("testmanager")
            n4js.update_compute_manager_status(
                compute_manager_id,
                ComputeManagerStatus.OK,
                saturation=0,
                state_update=ComputeManagerStateUpdate(
                    records=[
                        self.record(
                            handled,
                            JobRecordKind.HANDLED,
                            ended_at=datetime.datetime.now(tz=datetime.UTC),
                        )
                    ]
                ),
            )
            self.create_compute_service(n4js, compute_manager_id, name=handled)
            assert registered() == {job_name}
            state = n4js.get_compute_manager_state(compute_manager_id)
            assert set(state.records_of(JobRecordKind.HANDLED)) == {handled}

        def test_state_merge_forget_and_record(self, n4js: Neo4jStore):
            cmr = self.compute_manager_registration_from_name("testmanager")
            compute_manager_id = n4js.register_computemanager(cmr)
            now = datetime.datetime.now(tz=datetime.UTC)

            def update(**kwargs):
                return n4js.update_compute_manager_status(
                    compute_manager_id,
                    ComputeManagerStatus.OK,
                    saturation=0,
                    state_update=ComputeManagerStateUpdate(**kwargs),
                )[1]

            # a record forgotten and recorded again in one update is kept
            update(
                records=[
                    self.record("testmanager.a", JobRecordKind.HANDLED, ended_at=now)
                ]
            )
            state = update(
                forget=[("testmanager.a", JobRecordKind.HANDLED)],
                records=[self.record("testmanager.a", JobRecordKind.ACTIVE)],
            )
            assert [r.kind for r in state.records] == [JobRecordKind.ACTIVE]

            # a failure without an end is removed once healthy after it was
            # written
            update(
                forget=[("testmanager.a", JobRecordKind.ACTIVE)],
                records=[
                    self.record(
                        "testmanager.b",
                        JobRecordKind.FAILURE,
                        failure_kind="INFRASTRUCTURE",
                    )
                ],
            )
            state = update(last_healthy_at=datetime.datetime.now(tz=datetime.UTC))
            assert not state.records

        def make_stale(self, n4js: Neo4jStore, name: str = "testmanager"):
            """Register a manager whose registration is two hours old, and
            return its ID with an expire time that makes it stale."""
            now = datetime.datetime.now(tz=datetime.UTC)
            compute_manager_id = n4js.register_computemanager(
                self.compute_manager_registration_from_name(name)
            )
            n4js.update_compute_manager_status(
                compute_manager_id,
                ComputeManagerStatus.OK,
                saturation=0,
                update_time=now - timedelta(hours=2),
            )
            return compute_manager_id, now - timedelta(hours=1)

        @pytest.mark.parametrize("instances", [2, 4])
        def test_concurrent_register_stale(self, n4js: Neo4jStore, instances):
            # instances replacing a stale registration at once all join one
            for _ in range(3):
                stale_id, expire_time = self.make_stale(n4js)
                registrations = [
                    self.compute_manager_registration_from_name("testmanager")
                    for _ in range(instances)
                ]
                results = run_concurrently(
                    *(
                        lambda cmr=cmr: n4js.register_computemanager(
                            cmr, expire_time=expire_time
                        )
                        for cmr in registrations
                    )
                )
                assert not [r for r in results if isinstance(r, Exception)]
                assert len(set(results)) == 1
                assert results[0] != stale_id
                assert self.confirm_is_registered(n4js, results[0])
                n4js._delete_computemanager_registration("testmanager")

        def test_concurrent_expire(self, n4js: Neo4jStore):
            # concurrent expiry, alone and racing a replacing registration,
            # removes the stale registration without errors
            for _ in range(3):
                stale_id, expire_time = self.make_stale(n4js)
                results = run_concurrently(
                    lambda: n4js.expire_computemanager_registrations(expire_time),
                    lambda: n4js.expire_computemanager_registrations(expire_time),
                )
                assert results == [None, None]
                assert not self.confirm_is_registered(n4js, stale_id)

                stale_id, expire_time = self.make_stale(n4js)
                cmr = self.compute_manager_registration_from_name("testmanager")
                results = run_concurrently(
                    lambda: n4js.expire_computemanager_registrations(expire_time),
                    lambda: n4js.register_computemanager(cmr, expire_time=expire_time),
                )
                assert results == [None, cmr.to_compute_manager_id()]
                assert self.confirm_is_registered(n4js, cmr.to_compute_manager_id())
                n4js._delete_computemanager_registration("testmanager")

        def test_concurrent_update_replaced(self, n4js: Neo4jStore):
            # an update of a stale registration being replaced finds it
            # missing, or, once replaced, updates the replacement
            for _ in range(3):
                stale_id, expire_time = self.make_stale(n4js)
                cmr = self.compute_manager_registration_from_name("testmanager")
                results = run_concurrently(
                    lambda: n4js.update_compute_manager_status(
                        stale_id,
                        ComputeManagerStatus.OK,
                        saturation=0,
                        expire_time=expire_time,
                    ),
                    lambda: n4js.register_computemanager(cmr, expire_time=expire_time),
                )
                assert isinstance(results[0], (ComputeManagerNotFoundError, tuple))
                assert results[1] == cmr.to_compute_manager_id()
                n4js._delete_computemanager_registration("testmanager")

        def test_concurrent_register_service(self, n4js: Neo4jStore):
            # a compute service registering while its manager's stale
            # registration is replaced or expired registers without errors,
            # and its record goes with the stale registration or is on the
            # replacement
            job_name = make_job_name("testmanager")
            for _ in range(5):
                for replace in (True, False):
                    stale_id, expire_time = self.make_stale(n4js)
                    cmr = self.compute_manager_registration_from_name("testmanager")
                    results = run_concurrently(
                        lambda: self.create_compute_service(
                            n4js, stale_id, name=job_name
                        ),
                        (
                            (
                                lambda: n4js.register_computemanager(
                                    cmr, expire_time=expire_time
                                )
                            )
                            if replace
                            else (
                                lambda: n4js.expire_computemanager_registrations(
                                    expire_time
                                )
                            )
                        ),
                    )
                    assert not [r for r in results if isinstance(r, Exception)]

                    records = n4js.execute_query("""
                        MATCH (r:ComputeManagerJobRecord)
                        OPTIONAL MATCH (cmr:ComputeManagerRegistration)
                            -[:RECORDS]->(r)
                        RETURN r.job_name AS job_name, r.kind AS kind,
                            cmr.uuid AS uuid
                        """).records
                    if replace:
                        assert [dict(r) for r in records] in (
                            [],
                            [
                                {
                                    "job_name": job_name,
                                    "kind": JobRecordKind.REGISTERED.value,
                                    "uuid": cmr.uuid,
                                }
                            ],
                        )
                    else:
                        assert not records

                    n4js._delete_computemanager_registration("testmanager")
                    n4js.execute_query(
                        "MATCH (n:ComputeServiceRegistration) DETACH DELETE n"
                    )
