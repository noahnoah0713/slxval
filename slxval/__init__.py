"""slxval - external validation tooling for synthetic-lethality predictors.

Three pieces, matching the three things that have to be right before any
benchmark number means anything:

* :mod:`slxval.idmap`    - symbols to benchmark node ids, with a verification
                           step that catches id-space mismatches.
* :mod:`slxval.audit`    - how much of the external screen the models were
                           already trained on.
* :mod:`slxval.external` - packaging a screen into the pickle the SL_benchmark
                           harness expects.
"""

__version__ = "0.1.0"

from . import audit, external, idmap  # noqa: F401
