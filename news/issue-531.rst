**Added:**

* Compute managers keep a history of their recent errors by name, independent of their registration. An error is recorded whenever a manager's status changes to ``DEGRADED`` or ``ERROR``, or its detail changes. ``ALCHEMISCALE_COMPUTE_API_MANAGER_ERROR_HISTORY`` sets how many are kept (default 20). The history of a name with no registration is deleted once its most recent entry is older than ``ALCHEMISCALE_COMPUTE_API_MANAGER_ERROR_HISTORY_RETENTION_DAYS`` (default 30).
* ``GET /computemanager/{name}`` on the compute API, ``AlchemiscaleComputeManagerClient.get_status``, and the ``alchemiscale compute manager status`` command, which return a compute manager's registration, shared state, and recent errors.
* The error history also records events sent with an applied state transition, through ``ComputeManagerStateUpdate.events`` (at most 20 per update), and notes when a registration holding pause state expires, is replaced, or is cleared, resetting that state.
* ``GET /computemanager/{name}`` and ``get_status`` also return ``failure_count``, the number of jobs that failed with a WORKLOAD failure since the manager's last sign of health.
* ``alchemiscale database migrate v08-to-v09`` copies the detail of each ``ERROR`` registration into the error history, and adds an index on ``ComputeManagerError`` names.
