# Copyright (c) Alibaba, Inc. and its affiliates.
# Modified for ReVuE.
from dataclasses import dataclass


@dataclass
class WebUIArguments:
    server_name: str = '0.0.0.0'
    server_port: int = 7860
    share: bool = False
    lang: str = 'zh'
