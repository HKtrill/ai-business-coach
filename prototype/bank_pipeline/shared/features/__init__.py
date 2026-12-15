"""
shared.features
===============
The production-owned feature contract of the corrected PR 47 cascades: one
implementation of every target-derived feature, computed as of each contact
from its permitted fitting context, and the versioned Stage 1, Stage 2
router-bin and Stage 3 schemas built from it for training and serving.

``asof``     contact days, the immutable dated reference, states, eligibility,
             fallbacks and the as-of encoders (``CONSTRUCTION``).
``schemas``  ``stage1-features`` 3.0.0, ``stage2-sources`` / ``stage2-router-bins``
             2.0.0, ``stage3-features`` 2.0.0 and their builders.

The historical modules (``shared.stage1|2|3.feature_engineering``, the research
DAG) are unchanged and keep replaying PR 39-46 artifacts. Production code here
never imports ``feature_research``.
"""

from .asof import (
    ASOF_KEY, CONSTRUCTION, STATUS, AsOfEncoding, AsOfError, AsOfReference, IneligibleRowsError,
    attach_contact_day, construction_digest, contact_day_index, encode, timeline_identity,
)
from .schemas import (
    STAGE1_CONTRACT, STAGE1_FEATURES, STAGE2_BINS, STAGE2_ROUTER_SCHEMA, STAGE2_SOURCE_CONTRACT,
    STAGE2_SOURCES, STAGE3_CONTRACT, STAGE3_FEATURES, Stage1AsOfEngineer, Stage2AsOfEngineer,
    Stage3AsOfPipeline, check_frame, corrected_contract, schema_record,
)

__all__ = [
    "ASOF_KEY", "CONSTRUCTION", "STATUS", "AsOfEncoding", "AsOfError", "AsOfReference", "IneligibleRowsError",
    "attach_contact_day", "construction_digest", "contact_day_index", "encode", "timeline_identity",
    "STAGE1_CONTRACT", "STAGE1_FEATURES", "STAGE2_BINS", "STAGE2_ROUTER_SCHEMA", "STAGE2_SOURCE_CONTRACT",
    "STAGE2_SOURCES", "STAGE3_CONTRACT", "STAGE3_FEATURES", "Stage1AsOfEngineer", "Stage2AsOfEngineer",
    "Stage3AsOfPipeline", "check_frame", "corrected_contract", "schema_record",
]
