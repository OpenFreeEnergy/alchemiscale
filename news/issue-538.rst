**Added:**

* ``alchemiscale.compute.backend``, with the ``ComputeBackend`` interface that compute managers run on: ``validate()``, ``list_jobs()``, ``submit(name)`` and ``remove(job)``, the ``Job``, ``JobState`` and ``FailureKind`` types it reports, the ``TransientBackendError`` and ``PermanentBackendError`` exceptions it raises, and ``make_job_name`` and ``is_own_job_name``.
* ``alchemiscale.compute.testing.FakeComputeBackend``, an in-memory backend for testing compute managers without a cluster.
* ``ComputeManagerSettings.registration_grace_period``, the time a running job's compute service may take to register, counted from when the job started running.

**Changed:**

* ``ComputeManager`` takes a ``ComputeBackend`` and runs the whole autoscaling cycle. Every cycle, whatever the instruction, it lists jobs, handles each terminal job once, checks that running jobs have registered, and submits if there is work and capacity. Facts about jobs are kept on the shared registration, so instances under one name store and count each job's outcome once, and count each other's jobs; submission isn't coordinated, so instances submitting at once can exceed ``max_compute_services`` by up to ``max_submit_per_cycle`` for each instance beyond the first.
* Capacity counts distinct names across pending and running jobs and registered compute services.
* A job failure's recorded reason says whether it failed before or after its compute service registered. A failure the backend can't classify counts as ``WORKLOAD``.
* A job that disappears without a final state counts as neither a failure nor a sign of health; if it is listed again, as when the batch system's accounting lags, it is handled as if it had never disappeared, though without a ``finished_job_lookback`` one missing for two or more cycles is handled as a new job.
* With a ``finished_job_lookback``, a terminal job that ended before the shared registration was created, such as one SLURM still lists after the registration expired and was replaced, counts as neither a failure nor a sign of health.
* A compute service registering under one of its compute manager's job names is recorded on the manager's shared registration, so a short-lived service is still seen by the manager.
* A ``ComputeManager`` whose registration expires during a cycle registers again, and handles that cycle's jobs on the next, except that, with a ``finished_job_lookback``, those that ended before the new registration was created count as neither a failure nor a sign of health; one whose registration was replaced by another instance uses the new registration's ID.

**Removed:**

* ``ComputeManager.create_compute_services``; implement a ``ComputeBackend`` instead.
