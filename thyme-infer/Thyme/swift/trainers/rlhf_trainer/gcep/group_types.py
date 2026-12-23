from __future__ import annotations

from enum import Enum
from typing import List, Sequence


class GCEPGroupType(str, Enum):
    ALL_CORRECT = "all_correct"
    MIXED = "mixed"
    ALL_WRONG = "all_wrong"


def classify_group_types(vqa_bin: Sequence[int], num_generations: int) -> List[GCEPGroupType]:
    ng = int(num_generations)
    types: List[GCEPGroupType] = []
    for g in range(len(vqa_bin) // ng):
        s = sum(int(v) for v in vqa_bin[g * ng:(g + 1) * ng])
        if s == ng:
            types.append(GCEPGroupType.ALL_CORRECT)
        elif s > 0:
            types.append(GCEPGroupType.MIXED)
        else:
            types.append(GCEPGroupType.ALL_WRONG)
    return types
