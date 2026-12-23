# Copyright (c) Alibaba, Inc. and its affiliates.
# Modified for ReVuE.
from dataclasses import dataclass

from swift.utils import get_logger

logger = get_logger()


@dataclass
class MergeArguments:
    merge_lora: bool = False
    safe_serialization: bool = True
    max_shard_size: str = '5GB'
