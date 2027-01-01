"""Engine import path for the supervisor-owned registry client."""

import sys

from dinkster_registry_plan import registry
from dinkster_registry_plan.registry import *  # noqa: F403
from dinkster_registry_plan.registry import __all__ as __all__

sys.modules[__name__] = registry
