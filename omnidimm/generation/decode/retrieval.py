# Copyright 2026 EPFL VILAB
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Decode DINOv2 and ULIP tokens into retrieval results."""

from __future__ import annotations

import os
from typing import Any, Mapping

from .base import Context, Decoded, _register


def decode_retrieval(modality: str, entry: Mapping[str, Any], ctx: Context) -> Decoded:
    """Tokens -> `(hits, contact sheet)`."""
    from .. import retrieval

    out = Decoded(modality=modality)
    try:
        index = retrieval.load(modality)
    except Exception as exc:  # noqa: BLE001
        out.degraded = (
            f"no {modality} retrieval index: {type(exc).__name__}: {exc}. Set "
            f"OMNIDIMM_RETRIEVAL_INDEX_DIR, or OMNIDIMM_{retrieval.ENV_PREFIX[modality]}_RETRIEVAL_"
            f"{{LISTS,INDEX}}, or allow the download from EPFL-VILAB/OmniDiMM-tokenizers."
        )
        return out

    top_k = int(os.environ.get("OMNIDIMM_RETRIEVAL_TOP_K", "4"))
    cache_dir = os.path.join(ctx.temp_folder, "retrieval_renders")
    hits_by_query = []
    for query in retrieval.queries(modality, ctx.tokenizer, entry):
        hits = index.search(query, k=top_k, one_per_object=True)
        hits_by_query.append([hit.as_dict() for hit in hits])
        out.images.append(retrieval.contact_sheet(hits, cache_dir))

    out.raw = {"hits": hits_by_query, "index_rows": len(index), "metric": index.metric}
    missing = sum(1 for group in hits_by_query if not group)
    if missing:
        out.degraded = f"{missing} of {len(hits_by_query)} quer(ies) matched nothing in the index"
    return out


_register("DINOv2-B14-global", decode_retrieval)
_register("ulip", decode_retrieval)
