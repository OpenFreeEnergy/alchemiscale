"""
:mod:`alchemiscale.compute.api` --- compute API components
==========================================================

"""

from importlib.metadata import version
import json
import datetime
import logging
from datetime import timedelta
import random

from fastapi import FastAPI, APIRouter, Body, Depends, Header, HTTPException, Request
from fastapi import status as http_status
from fastapi.middleware.gzip import GZipMiddleware
from pydantic import ValidationError
from gufe.tokenization import JSON_HANDLER
from gufe.protocols import ProtocolDAGResult
from starlette.concurrency import run_in_threadpool

from ..base.api import (
    QueryGUFEHandler,
    scope_params,
    get_token_data_depends,
    get_n4js_depends,
    get_s3os_depends,
    base_router,
    get_cred_entity,
    validate_scopes,
    validate_scopes_query,
    minimize_scope_space,
    _check_store_connectivity,
    GzipRoute,
    JSONHandlerResponse,
)
from ..compression import decompress_gufe_zstd
from ..settings import (
    get_base_api_settings,
    get_compute_api_settings,
    ComputeAPISettings,
)
from ..storage.statestore import (
    Neo4jStore,
    ComputeManagerNotFoundError,
    ComputeManagerStateError,
)
from ..storage.objectstore import S3ObjectStore
from ..storage.models import (
    ProtocolDAGResultRef,
    ComputeServiceID,
    ComputeManagerID,
    ComputeManagerRegistration,
    ComputeServiceRegistration,
    ComputeManagerStatus,
    ComputeManagerState,
    ComputeManagerStateUpdate,
)
from ..models import Scope, ScopedKey
from ..security.models import (
    TokenData,
    CredentialedComputeIdentity,
)

logger = logging.getLogger(__name__)

app = FastAPI(title="AlchemiscaleComputeAPI")
app.dependency_overrides[get_base_api_settings] = get_compute_api_settings
app.include_router(base_router)
app.add_middleware(GZipMiddleware, minimum_size=1000, compresslevel=5)


def get_cred_compute():
    return CredentialedComputeIdentity


app.dependency_overrides[get_cred_entity] = get_cred_compute


router = APIRouter(
    dependencies=[Depends(get_token_data_depends)],
)
router.route_class = GzipRoute


@app.get("/ping")
def ping():
    return {"api": "AlchemiscaleComputeAPI"}


@router.get("/info")
def info():
    return {"version": version("alchemiscale")}


@router.get("/check")
def check(
    n4js: Neo4jStore = Depends(get_n4js_depends),
    s3os: S3ObjectStore = Depends(get_s3os_depends),
):
    # check connectivity of storage components
    # if no exception raised, all good
    _check_store_connectivity(n4js, s3os)


@router.get("/identities/{identity_identifier}/scopes")
def list_scopes(
    *,
    identity_identifier,
    n4js: Neo4jStore = Depends(get_n4js_depends),
    token: TokenData = Depends(get_token_data_depends),
) -> list[str]:
    scopes = n4js.list_scopes(identity_identifier, CredentialedComputeIdentity)
    return [str(scope) for scope in scopes]


@router.post("/computeservice/{compute_service_id}/register")
def register_computeservice(
    compute_service_id,
    *,
    compute_manager_id: str | None = Body(None, embed=True),
    n4js: Neo4jStore = Depends(get_n4js_depends),
):
    now = datetime.datetime.now(tz=datetime.UTC)
    if compute_manager_id:
        manager_name = process_compute_manager_id_string(compute_manager_id).name
    else:
        manager_name = None

    csreg = ComputeServiceRegistration(
        identifier=ComputeServiceID(compute_service_id),
        registered=now,
        heartbeat=now,
        failure_times=[],
        manager_name=manager_name,
    )

    try:
        compute_service_id_ = n4js.register_computeservice(csreg)
    except ValueError as e:
        raise HTTPException(
            status_code=http_status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e),
        )

    return compute_service_id_


@router.post("/computeservice/{compute_service_id}/deregister")
def deregister_computeservice(
    compute_service_id,
    n4js: Neo4jStore = Depends(get_n4js_depends),
):
    compute_service_id_ = n4js.deregister_computeservice(
        ComputeServiceID(compute_service_id)
    )

    return compute_service_id_


@router.post("/computeservice/{compute_service_id}/heartbeat")
def heartbeat_computeservice(
    compute_service_id,
    n4js: Neo4jStore = Depends(get_n4js_depends),
    settings: ComputeAPISettings = Depends(get_base_api_settings),
):
    now = datetime.datetime.now(tz=datetime.UTC)

    # expire any stale registrations, along with their claims
    expire_delta = timedelta(
        seconds=settings.ALCHEMISCALE_COMPUTE_API_REGISTRATION_EXPIRE_SECONDS
    )
    expire_time = now - expire_delta
    n4js.expire_registrations(expire_time)

    compute_service_id_ = n4js.heartbeat_computeservice(compute_service_id, now)

    return compute_service_id_


@router.get("/taskhubs")
def query_taskhubs(
    *,
    return_gufe: bool = False,
    scope: Scope = Depends(scope_params),
    n4js: Neo4jStore = Depends(get_n4js_depends),
    token: TokenData = Depends(get_token_data_depends),
):
    # intersect query scopes with accessible scopes in the token
    query_scopes = validate_scopes_query(scope, token)
    taskhubs_handler = QueryGUFEHandler(return_gufe)

    # query each scope
    # loop might be more removable in the future with a Union like operator on scopes
    for single_query_scope in query_scopes:
        # add new task hubs
        taskhubs_handler.update_results(
            n4js.query_taskhubs(
                scope=single_query_scope, return_gufe=taskhubs_handler.return_gufe
            )
        )

    return taskhubs_handler.format_return()


@router.post("/taskhubs/{taskhub_scoped_key}/claim")
def claim_taskhub_tasks(
    taskhub_scoped_key,
    *,
    compute_service_id: str = Body(),
    count: int = Body(),
    protocols: list[str] | None = Body(None, embed=True),
    n4js: Neo4jStore = Depends(get_n4js_depends),
    token: TokenData = Depends(get_token_data_depends),
):
    sk = ScopedKey.from_str(taskhub_scoped_key)
    validate_scopes(sk.scope, token)

    tasks = n4js.claim_taskhub_tasks(
        taskhub=taskhub_scoped_key,
        compute_service_id=ComputeServiceID(compute_service_id),
        count=count,
        protocols=protocols,
    )

    return [str(t) if t is not None else None for t in tasks]


@router.post("/claim")
def claim_tasks(
    scopes: list[Scope] = Body(),
    scopes_exclude: list[Scope] | None = Body(None, embed=True),
    compute_service_id: str = Body(),
    count: int = Body(),
    protocols: list[str] | None = Body(None, embed=True),
    n4js: Neo4jStore = Depends(get_n4js_depends),
    settings: ComputeAPISettings = Depends(get_base_api_settings),
    token: TokenData = Depends(get_token_data_depends),
):
    """Claim ``count`` ``Tasks`` for a given compute service.

    This method returns ``None`` if the compute service request has
    been denied. Otherwise, it returns a list with ``count`` elements.
    These elements are either the string representation of a claimed
    ``Task`` ``ScopedKey``, or ``None``.

    """
    # check if the compute service can claim tasks
    now = datetime.datetime.now(tz=datetime.UTC)
    if not n4js.compute_service_can_claim(
        compute_service_id,
        now - timedelta(seconds=settings.ALCHEMISCALE_COMPUTE_API_FORGIVE_TIME_SECONDS),
        settings.ALCHEMISCALE_COMPUTE_API_MAX_FAILURES,
    ):
        # differs from list[str | None], this shows that the service was
        # actively denied
        return None

    # intersect query scopes with accessible scopes in the token
    scopes_reduced = minimize_scope_space(scopes)
    query_scopes = []
    for scope in scopes_reduced:
        query_scopes.extend(validate_scopes_query(scope, token))

    taskhubs = dict()
    # query each scope for available taskhubs
    # loop might be more removable in the future with a Union like operator on scopes
    for single_query_scope in set(query_scopes):
        taskhubs.update(n4js.query_taskhubs(scope=single_query_scope, return_gufe=True))

    # filter out taskhubs whose scope is covered by any excluded scope
    if scopes_exclude:
        scopes_exclude_reduced = minimize_scope_space(scopes_exclude)

        def is_excluded(taskhub_scope: Scope) -> bool:
            return any(
                excluded.is_superset(taskhub_scope)
                for excluded in scopes_exclude_reduced
            )

        taskhubs = {sk: th for sk, th in taskhubs.items() if not is_excluded(sk.scope)}

    # list of tasks to return
    tasks = []

    if len(taskhubs) == 0:
        # match the pad-with-``None`` behavior of the normal return path below
        return [None] * count

    # claim tasks from taskhubs based on weight; keep going till we hit our
    # total desired task count, or we run out of taskhubs to draw from
    while len(tasks) < count and len(taskhubs) > 0:
        weights = [th.weight for th in taskhubs.values()]

        if sum(weights) == 0:
            break

        # based on weights, choose taskhub to draw from
        taskhub: ScopedKey = random.choices(list(taskhubs.keys()), weights=weights)[0]

        # claim tasks from the taskhub
        claimed_tasks = n4js.claim_taskhub_tasks(
            taskhub,
            compute_service_id=ComputeServiceID(compute_service_id),
            count=(count - len(tasks)),
            protocols=protocols,
        )

        # gather up claimed tasks, if present
        for t in claimed_tasks:
            if t is not None:
                tasks.append(t)

        # remove this taskhub from the options available; repeat
        taskhubs.pop(taskhub)

    return [str(t) for t in tasks] + [None] * (count - len(tasks))


@router.get("/tasks/{task_scoped_key}/transformation")
def get_task_transformation(
    task_scoped_key,
    *,
    n4js: Neo4jStore = Depends(get_n4js_depends),
    token: TokenData = Depends(get_token_data_depends),
):
    sk = ScopedKey.from_str(task_scoped_key)
    validate_scopes(sk.scope, token)

    transformation: ScopedKey

    transformation, _ = n4js.get_task_transformation(
        task=task_scoped_key,
        return_gufe=False,
    )

    return str(transformation)


@router.get("/tasks/{task_scoped_key}/transformation/gufe")
def retrieve_task_transformation(
    task_scoped_key,
    *,
    n4js: Neo4jStore = Depends(get_n4js_depends),
    s3os: S3ObjectStore = Depends(get_s3os_depends),
    token: TokenData = Depends(get_token_data_depends),
):
    sk = ScopedKey.from_str(task_scoped_key)
    validate_scopes(sk.scope, token)

    transformation_sk, protocoldagresultref_sk = n4js.get_task_transformation(
        task=task_scoped_key, return_gufe=False
    )

    # the keyed chain is served as-is: it is the deduplicated form the compute
    # service wants anyway, so there is no reason to pay for building the
    # `Transformation` here only to take it apart again. Doing so with
    # `get_gufe` + `to_dict` costs ~380 MB per request for a `ChemicalSystem`
    # with a large `ProteinComponent`, and emits both of its `ChemicalSystem`s
    # in full, protein and all.
    transformation = list(n4js.get_keyed_chain(transformation_sk))

    if protocoldagresultref_sk:
        protocoldagresultref = n4js.get_gufe(protocoldagresultref_sk)
        pdr_sk = ScopedKey(gufe_key=protocoldagresultref.obj_key, **sk.scope.to_dict())

        # we keep this as a string to avoid useless deserialization/reserialization here
        try:
            pdr_bytes: bytes = s3os.pull_protocoldagresult(
                pdr_sk, transformation_sk, ok=True
            )
        except Exception:
            # if we fail to get the object with the above, fall back to
            # location-based retrieval
            pdr_bytes: bytes = s3os.pull_protocoldagresult(
                location=protocoldagresultref.location,
                ok=True,
            )
        pdr = pdr_bytes.decode("latin-1")
    else:
        pdr = None

    return JSONHandlerResponse((transformation, pdr))


@router.post("/tasks/{task_scoped_key}/results", response_model=ScopedKey)
async def set_task_result(
    task_scoped_key,
    *,
    request: Request,
    n4js: Neo4jStore = Depends(get_n4js_depends),
    s3os: S3ObjectStore = Depends(get_s3os_depends),
    token: TokenData = Depends(get_token_data_depends),
):
    body = await request.body()

    # everything past reading the body is blocking and can take a while for a
    # large result --- parsing a multi-megabyte body, talking to S3, several
    # round trips to neo4j. Run it in the threadpool so a result submission
    # doesn't stall every other request this worker is serving.
    return await run_in_threadpool(
        _set_task_result, body, task_scoped_key, n4js, s3os, token
    )


def _set_task_result(
    body: bytes,
    task_scoped_key: str,
    n4js: Neo4jStore,
    s3os: S3ObjectStore,
    token: TokenData,
) -> ScopedKey:
    body_ = json.loads(body.decode("utf-8"), cls=JSON_HANDLER.decoder)

    protocoldagresult_ = body_["protocoldagresult"]
    compute_service_id = body_["compute_service_id"]

    task_sk = ScopedKey.from_str(task_scoped_key)
    validate_scopes(task_sk.scope, token)

    pdr: ProtocolDAGResult = decompress_gufe_zstd(protocoldagresult_)

    tf_sk, _ = n4js.get_task_transformation(
        task=task_scoped_key,
        return_gufe=False,
    )

    # push the ProtocolDAGResult to the object store
    protocoldagresultref: ProtocolDAGResultRef = s3os.push_protocoldagresult(
        protocoldagresult=protocoldagresult_,
        protocoldagresult_ok=pdr.ok(),
        protocoldagresult_gufekey=pdr.key,
        transformation=tf_sk,
        creator=compute_service_id,
    )

    # push the reference to the state store
    result_sk: ScopedKey = n4js.set_task_result(
        task=task_sk, protocoldagresultref=protocoldagresultref
    )

    # if success, set task complete, remove from all hubs
    # otherwise, set as errored, leave in hubs
    if protocoldagresultref.ok:
        n4js.set_task_complete(tasks=[task_sk])
    else:
        n4js.add_protocol_dag_result_ref_tracebacks(
            pdr.protocol_unit_failures, result_sk
        )
        n4js.set_task_error(tasks=[task_sk])

        # report that the compute service experienced a failure
        now = datetime.datetime.now(tz=datetime.UTC)
        n4js.log_failure_compute_service(compute_service_id, now)
        n4js.resolve_task_restarts(task_scoped_keys=[task_sk])

    return result_sk


def process_compute_manager_id_string(
    compute_manager_id_string: str,
) -> ComputeManagerID:
    """Try creating a ComputeManagerID from a string representation. Raise HTTPException."""
    try:
        compute_manager_id = ComputeManagerID(compute_manager_id_string)
    except Exception as e:
        raise HTTPException(
            status_code=http_status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e),
        )

    return compute_manager_id


def _compute_manager_http_exception(e: Exception) -> HTTPException:
    """Translate a statestore error about a compute manager into an HTTPException."""
    match e:
        case ComputeManagerNotFoundError():
            status_code = http_status.HTTP_404_NOT_FOUND
        case ComputeManagerStateError():
            status_code = http_status.HTTP_422_UNPROCESSABLE_ENTITY
        case _:
            status_code = http_status.HTTP_400_BAD_REQUEST
    return HTTPException(status_code=status_code, detail=str(e))


def _manager_expire_time(settings: ComputeAPISettings) -> datetime.datetime:
    """Return the time before which a compute manager registration's last
    status update makes it stale."""
    return datetime.datetime.now(tz=datetime.UTC) - timedelta(
        seconds=settings.ALCHEMISCALE_COMPUTE_API_MANAGER_EXPIRE_SECONDS
    )


@router.post("/computemanager/{compute_manager_id}/register")
def register_computemanager(
    compute_manager_id,
    *,
    steal: bool = Body(False, embed=True),
    client_version: str | None = Header(None, alias="X-Alchemiscale-Version"),
    n4js: Neo4jStore = Depends(get_n4js_depends),
    settings: ComputeAPISettings = Depends(get_base_api_settings),
    token: TokenData = Depends(get_token_data_depends),
):
    """Register a compute manager instance, joining the registration under
    its name if there is a live one.

    Returns the ID of the registration, which is the ID to use for all other
    requests; it differs from the requested ID if a registration was joined.

    """
    compute_manager_id = process_compute_manager_id_string(compute_manager_id)

    # clients before 0.9 send no version
    if client_version is None:
        logger.warning(
            f"Compute manager '{compute_manager_id}' registered by "
            f"'{token.entity}' is older than 0.9; upgrade it"
        )
    if steal:
        logger.warning(
            f"Compute manager '{compute_manager_id}' registered by "
            f"'{token.entity}' asked to steal its registration, which is "
            "deprecated and ignored: registering always succeeds"
        )

    now = datetime.datetime.now(tz=datetime.UTC)
    cm_registration = ComputeManagerRegistration(
        name=compute_manager_id.name,
        uuid=compute_manager_id.uuid,
        registered=now,
        last_status_update=now,
        status=ComputeManagerStatus.OK,
        detail=None,
        saturation=0,
    )

    return n4js.register_computemanager(
        cm_registration,
        expire_time=_manager_expire_time(settings),
        identity=token.entity,
        error_history=settings.ALCHEMISCALE_COMPUTE_API_MANAGER_ERROR_HISTORY,
    )


@router.post("/computemanager/{compute_manager_id}/deregister")
def deregister_computemanager(
    compute_manager_id,
    n4js: Neo4jStore = Depends(get_n4js_depends),
):
    """Confirm that a compute manager instance is leaving.

    The shared registration is left in place, and expires once no instance
    updates it, so this succeeds whether or not the registration exists.

    """
    compute_manager_id = process_compute_manager_id_string(compute_manager_id)
    n4js.deregister_computemanager(compute_manager_id)
    return compute_manager_id


@router.post("/computemanager/{compute_manager_id}/instruction")
def get_instruction_computemanager(
    compute_manager_id,
    *,
    scopes: list[Scope] = Body([], embed=True),
    protocols: list[str] = Body([], embed=True),
    n4js: Neo4jStore = Depends(get_n4js_depends),
    settings: ComputeAPISettings = Depends(get_base_api_settings),
    token: TokenData = Depends(get_token_data_depends),
):
    scopes = scopes or [Scope()]
    scopes_reduced = minimize_scope_space(scopes)
    query_scopes = []
    for scope in scopes_reduced:
        query_scopes.extend(validate_scopes_query(scope, token))

    compute_manager_id = process_compute_manager_id_string(compute_manager_id)
    now = datetime.datetime.now(tz=datetime.UTC)
    try:
        instruction, payload = n4js.get_computemanager_instruction(
            compute_manager_id,
            now
            - timedelta(seconds=settings.ALCHEMISCALE_COMPUTE_API_FORGIVE_TIME_SECONDS),
            settings.ALCHEMISCALE_COMPUTE_API_MAX_FAILURES,
            query_scopes,
            protocols,
            expire_time=_manager_expire_time(settings),
        )
    except ComputeManagerNotFoundError as e:
        raise _compute_manager_http_exception(e)
    payload["instruction"] = str(instruction)
    return payload


def _update_compute_manager_status(
    n4js: Neo4jStore,
    settings: ComputeAPISettings,
    compute_manager_id: ComputeManagerID,
    status: str,
    detail: str | None,
    saturation: float | None,
    state_update: ComputeManagerStateUpdate | None = None,
) -> tuple[bool, ComputeManagerState]:
    expire_time = _manager_expire_time(settings)
    try:
        result = n4js.update_compute_manager_status(
            compute_manager_id,
            status,
            detail,
            saturation,
            expire_time=expire_time,
            state_update=state_update,
            error_history=settings.ALCHEMISCALE_COMPUTE_API_MANAGER_ERROR_HISTORY,
        )
    except (ValueError, ComputeManagerNotFoundError) as e:
        raise _compute_manager_http_exception(e)

    # remove registrations no instance has renewed, including this one's
    # predecessors under other names, and long-abandoned error histories
    n4js.expire_computemanager_registrations(
        expire_time,
        error_history=settings.ALCHEMISCALE_COMPUTE_API_MANAGER_ERROR_HISTORY,
        error_history_retention=timedelta(
            days=settings.ALCHEMISCALE_COMPUTE_API_MANAGER_ERROR_HISTORY_RETENTION_DAYS
        ),
    )

    return result


@router.post("/computemanager/{compute_manager_id}/status")
def update_status_computemanager(
    compute_manager_id,
    *,
    status: str = Body(),
    detail: str | None = Body(None),
    saturation: float | None = Body(None),
    n4js: Neo4jStore = Depends(get_n4js_depends),
    settings: ComputeAPISettings = Depends(get_base_api_settings),
):
    """Update a compute manager's status unconditionally, renewing its
    registration."""
    compute_manager_id = process_compute_manager_id_string(compute_manager_id)
    _update_compute_manager_status(
        n4js, settings, compute_manager_id, status, detail, saturation
    )
    return compute_manager_id


@router.post("/computemanager/{compute_manager_id}/state")
def update_state_computemanager(
    compute_manager_id,
    *,
    status: str = Body(),
    detail: str | None = Body(None),
    saturation: float | None = Body(None),
    state_update: dict = Body({}),
    n4js: Neo4jStore = Depends(get_n4js_depends),
    settings: ComputeAPISettings = Depends(get_base_api_settings),
):
    """Update a compute manager's status, renewing its registration, and
    merge changes into its shared state.

    The status, detail and ``state_update["transition"]`` are applied only if
    ``state_update["expected_version"]`` matches the registration's version.
    Returns whether they were applied, as ``"applied"``, and the manager's
    state after the update, as ``"state"``.

    """
    compute_manager_id = process_compute_manager_id_string(compute_manager_id)
    try:
        state_update_ = ComputeManagerStateUpdate.from_dict(state_update)
    except ValidationError as e:
        raise HTTPException(
            status_code=http_status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e)
        )

    applied, state = _update_compute_manager_status(
        n4js, settings, compute_manager_id, status, detail, saturation, state_update_
    )
    return {"applied": applied, "state": state.to_dict()}


@router.get("/computemanager/{compute_manager_name}")
def get_computemanager(
    compute_manager_name: str,
    n4js: Neo4jStore = Depends(get_n4js_depends),
    settings: ComputeAPISettings = Depends(get_base_api_settings),
):
    """Return a compute manager's registration and shared state, whether the
    registration has expired, and its recent errors.

    ``"state"`` is ``None`` if no registration exists under the name. Errors
    are kept by name, so they are returned even then.

    """
    try:
        ComputeManagerID.new_from_name(compute_manager_name)
    except ValueError as e:
        raise HTTPException(
            status_code=http_status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e),
        )

    return n4js.get_compute_manager_overview(
        compute_manager_name, expire_time=_manager_expire_time(settings)
    )


@router.post("/computemanager/{compute_manager_name}/probe")
def probe_computemanager(
    compute_manager_name: str,
    n4js: Neo4jStore = Depends(get_n4js_depends),
    settings: ComputeAPISettings = Depends(get_base_api_settings),
):
    """Have a paused (``DEGRADED``) compute manager probe on its next cycle,
    rather than waiting for its backoff to expire."""
    try:
        return n4js.request_compute_manager_probe(
            compute_manager_name, expire_time=_manager_expire_time(settings)
        )
    except (ComputeManagerNotFoundError, ComputeManagerStateError) as e:
        raise _compute_manager_http_exception(e)


@router.post("/computemanager/{compute_manager_name}/clear_error")
def clear_error_computemanager(
    compute_manager_name: str,
    n4js: Neo4jStore = Depends(get_n4js_depends),
    settings: ComputeAPISettings = Depends(get_base_api_settings),
):
    # validate that compute_manager_name is valid
    try:
        ComputeManagerID.new_from_name(compute_manager_name)
    except ValueError as e:
        raise HTTPException(
            status_code=http_status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e),
        )

    try:
        with n4js.transaction() as tx:
            compute_manager_id = n4js.get_compute_manager_id(
                name=compute_manager_name, tx=tx
            )
            logger.warning(
                f"Clearing the ERROR registration of compute manager "
                f"'{compute_manager_name}', which is deprecated: an ERROR "
                "registration no longer prevents registering"
            )
            n4js.clear_errored_computemanager(
                compute_manager_id,
                error_history=settings.ALCHEMISCALE_COMPUTE_API_MANAGER_ERROR_HISTORY,
                tx=tx,
            )
    except (ComputeManagerNotFoundError, ComputeManagerStateError) as e:
        raise _compute_manager_http_exception(e)


### add router

app.include_router(router)
