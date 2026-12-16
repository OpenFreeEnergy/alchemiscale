**Fixed:**

* A compute manager whose compute services claim more than one task at a time (``claim_limit`` above 1) no longer divides ``max_submit_per_cycle`` and its remaining capacity by ``claim_limit``, which held it to a fraction of the compute services it should create each cycle. Tasks left over after dividing by ``claim_limit`` now also get a compute service in the same cycle.
