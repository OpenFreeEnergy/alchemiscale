import datetime

from alchemiscale.migrations import v08_to_v09
from alchemiscale.storage.models import ComputeManagerError
from alchemiscale.storage.statestore import Neo4jStore


def test_v08_to_v09(n4jstore_settings):
    n4js = Neo4jStore(n4jstore_settings)
    try:
        n4js.reset()

        # a v0.8 database: no constraint on manager names, registrations
        # without a version, an ERROR leftover, and a duplicate name
        now = datetime.datetime.now(tz=datetime.UTC)
        create = """
        CREATE (:ComputeManagerRegistration {
            name: $name, uuid: $uuid, status: $status, detail: $detail,
            saturation: 0.0, registered: datetime($time),
            last_status_update: datetime($time)
        })
        """
        for name, uuid, status, age in [
            ("errored", "a" * 32, "ERROR", 10),
            ("duplicated", "b" * 32, "OK", 60),
            ("duplicated", "c" * 32, "OK", 5),
        ]:
            n4js.execute_query(
                create,
                name=name,
                uuid=uuid,
                status=status,
                detail="broken" if status == "ERROR" else "",
                time=(now - datetime.timedelta(minutes=age)).isoformat(),
            )
        n4js.execute_query(
            """
            CREATE (:ComputeServiceRegistration {
                identifier: $identifier, manager_name: "duplicated",
                registered: datetime(), heartbeat: datetime(), failure_times: []
            })
            """,
            identifier="duplicated.x-" + "d" * 32,
        )
        # v0.8 attached compute services through MANAGES
        n4js.execute_query(
            """
            MATCH (cmr:ComputeManagerRegistration {uuid: $uuid}),
                  (csr:ComputeServiceRegistration)
            CREATE (cmr)-[:MANAGES]->(csr)
            """,
            uuid="b" * 32,
        )

        v08_to_v09.migrate(n4js)

        records = n4js.execute_query("""
            MATCH (cmr:ComputeManagerRegistration)
            OPTIONAL MATCH (csr:ComputeServiceRegistration {manager_name: cmr.name})
            RETURN cmr.name AS name, cmr.uuid AS uuid, cmr.status AS status,
                   cmr.version AS version, count(csr) AS services
            ORDER BY name
            """).records
        assert [dict(r) for r in records] == [
            # the most recently updated duplicate is kept, with its services
            {
                "name": "duplicated",
                "uuid": "c" * 32,
                "status": "OK",
                "version": 0,
                "services": 1,
            },
            # ERROR registrations are kept, and no longer block registration
            {
                "name": "errored",
                "uuid": "a" * 32,
                "status": "ERROR",
                "version": 0,
                "services": 0,
            },
        ]

        assert not n4js.execute_query("MATCH ()-[rel:MANAGES]->() RETURN rel").records
        assert n4js.check() is None

        # the ERROR registration's detail is in the error history
        errors = n4js.get_compute_manager_errors("errored")
        assert [(e.status, e.detail) for e in errors] == [("ERROR", "broken")]

        # running it again changes nothing
        v08_to_v09.migrate(n4js)
        assert len(n4js.get_compute_manager_errors("errored")) == 1
        assert (
            len(
                n4js.execute_query(
                    "MATCH (cmr:ComputeManagerRegistration) RETURN cmr"
                ).records
            )
            == 2
        )
    finally:
        n4js.reset()
        n4js.initialize()
        n4js.close()


def test_v08_to_v09_error_history(n4jstore_settings):
    n4js = Neo4jStore(n4jstore_settings)
    try:
        n4js.reset()

        now = datetime.datetime.now(tz=datetime.UTC)
        create = """
        CREATE (:ComputeManagerRegistration {
            name: $name, uuid: $uuid, status: "ERROR", detail: $detail,
            saturation: 0.0, registered: datetime($time),
            last_status_update: datetime($time)
        })
        """
        for name, uuid, detail, age in [
            ("nodetail", "a" * 32, None, 10),
            ("twice", "b" * 32, "first", 20),
            ("twice", "c" * 32, "second", 10),
            ("trimmed", "d" * 32, "broken", 10),
        ]:
            n4js.execute_query(
                create,
                name=name,
                uuid=uuid,
                detail=detail,
                time=(now - datetime.timedelta(minutes=age)).isoformat(),
            )

        v08_to_v09.migrate(n4js)

        def history(name):
            return [e.detail for e in n4js.get_compute_manager_errors(name)]

        # an ERROR registration without a detail is recorded with an empty
        # one, and duplicates under one name in the order they were updated
        assert history("nodetail") == [""]
        assert history("twice") == ["second", "first"]
        assert history("trimmed") == ["broken"]

        # the server records more, trimming the migrated entry
        n4js._record_compute_manager_error(
            ComputeManagerError(
                name="trimmed", time=now, status="DEGRADED", detail="later"
            ),
            keep=1,
        )
        assert history("trimmed") == ["later"]

        # running it again adds nothing, even back
        v08_to_v09.migrate(n4js)
        assert history("nodetail") == [""]
        assert history("twice") == ["second", "first"]
        assert history("trimmed") == ["later"]
    finally:
        n4js.reset()
        n4js.initialize()
        n4js.close()
