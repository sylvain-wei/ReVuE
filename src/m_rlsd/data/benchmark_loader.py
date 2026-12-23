import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Any, Union

import numpy as np


@dataclass
class BenchmarkExample:
    example_id: str
    question: str
    image_path: str
    ground_truth_answer: str
    benchmark: str
    metadata: Optional[Dict[str, Any]] = None

    def validate(self) -> Dict[str, bool]:
        checks = {
            "has_id": bool(self.example_id),
            "has_question": bool(self.question),
            "has_image_path": bool(self.image_path),
            "has_answer": bool(self.ground_truth_answer),
            "image_exists": Path(self.image_path).exists() if self.image_path else False,
        }
        return checks


class BenchmarkDataset(ABC):
    def __init__(self, data_path: Union[str, Path], image_root: Optional[Union[str, Path]] = None):
        self.data_path = Path(data_path)
        self.image_root = Path(image_root) if image_root else None
        self.examples: List[BenchmarkExample] = []
        self.benchmark_name = self.__class__.__name__

    @abstractmethod
    def load(self) -> None:
        pass

    def validate_all(self) -> Dict[str, Any]:
        if not self.examples:
            return {
                "total_examples": 0,
                "valid_examples": 0,
                "all_valid": False,
                "failed_examples": [],
            }

        valid_count = 0
        failed = []

        for ex in self.examples:
            checks = ex.validate()
            if all(checks.values()):
                valid_count += 1
            else:
                failed.append({
                    "example_id": ex.example_id,
                    "failures": [k for k, v in checks.items() if not v]
                })

        return {
            "total_examples": len(self.examples),
            "valid_examples": valid_count,
            "all_valid": valid_count == len(self.examples),
            "failed_examples": failed,
        }

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> BenchmarkExample:
        return self.examples[idx]

    def __iter__(self):
        return iter(self.examples)


class MathVistaDataset(BenchmarkDataset):
    def load(self) -> None:
        if self.data_path.suffix == ".jsonl":
            self._load_jsonl()
        elif self.data_path.suffix == ".json":
            self._load_json()
        else:
            raise ValueError(f"Unsupported format: {self.data_path.suffix}")

    def _load_jsonl(self) -> None:
        with open(self.data_path, "r") as f:
            for line_idx, line in enumerate(f):
                if not line.strip():
                    continue
                data = json.loads(line)
                example = self._parse_record(data, line_idx)
                if example:
                    self.examples.append(example)

    def _load_json(self) -> None:
        with open(self.data_path, "r") as f:
            data = json.load(f)
        
        if isinstance(data, dict):
            data = data.get("data", [])
        
        if not isinstance(data, list):
            raise ValueError("JSON must contain list of records or {\"data\": [...]}")

        for idx, record in enumerate(data):
            example = self._parse_record(record, idx)
            if example:
                self.examples.append(example)

    def _parse_record(self, record: Dict, idx: int) -> Optional[BenchmarkExample]:
        try:
            image_path = record.get("image") or record.get("image_path")
            question = record.get("question") or record.get("text")
            answer = record.get("answer") or record.get("ground_truth")

            if not all([image_path, question, answer]):
                return None

            if self.image_root and not Path(image_path).is_absolute():
                image_path = str(self.image_root / image_path)

            example_id = record.get("id") or f"mathvista_{idx:06d}"

            return BenchmarkExample(
                example_id=example_id,
                question=question,
                image_path=str(image_path),
                ground_truth_answer=str(answer),
                benchmark="MathVista",
                metadata=record,
            )
        except Exception as e:
            print(f"Warning: Failed to parse MathVista record {idx}: {e}")
            return None


class MMERealWorldDataset(BenchmarkDataset):
    def load(self) -> None:
        if self.data_path.suffix == ".jsonl":
            self._load_jsonl()
        elif self.data_path.suffix == ".json":
            self._load_json()
        else:
            raise ValueError(f"Unsupported format: {self.data_path.suffix}")

    def _load_jsonl(self) -> None:
        with open(self.data_path, "r") as f:
            for line_idx, line in enumerate(f):
                if not line.strip():
                    continue
                data = json.loads(line)
                example = self._parse_record(data, line_idx)
                if example:
                    self.examples.append(example)

    def _load_json(self) -> None:
        with open(self.data_path, "r") as f:
            data = json.load(f)
        
        if isinstance(data, dict):
            data = data.get("data", [])
        
        if not isinstance(data, list):
            raise ValueError("JSON must contain list of records or {\"data\": [...]}")

        for idx, record in enumerate(data):
            example = self._parse_record(record, idx)
            if example:
                self.examples.append(example)

    def _parse_record(self, record: Dict, idx: int) -> Optional[BenchmarkExample]:
        try:
            image_path = record.get("image") or record.get("image_path")
            question = record.get("question") or record.get("text")
            answer = record.get("answer") or record.get("ground_truth")

            if not all([image_path, question, answer]):
                return None

            if self.image_root and not Path(image_path).is_absolute():
                image_path = str(self.image_root / image_path)

            example_id = record.get("id") or f"mme_{idx:06d}"

            return BenchmarkExample(
                example_id=example_id,
                question=question,
                image_path=str(image_path),
                ground_truth_answer=str(answer),
                benchmark="MME-RealWorld",
                metadata=record,
            )
        except Exception as e:
            print(f"Warning: Failed to parse MME record {idx}: {e}")
            return None


class BenchmarkFactory:
    _registry: Dict[str, type] = {
        "mathvista": MathVistaDataset,
        "mme": MMERealWorldDataset,
        "mme-realworld": MMERealWorldDataset,
    }

    @classmethod
    def create(
        cls,
        benchmark_name: str,
        data_path: Union[str, Path],
        image_root: Optional[Union[str, Path]] = None,
    ) -> BenchmarkDataset:
        name_lower = benchmark_name.lower().replace("-", "").replace("_", "")
        
        for key, loader_cls in cls._registry.items():
            if key in name_lower or name_lower.startswith(key):
                dataset = loader_cls(data_path, image_root)
                dataset.load()
                return dataset

        available = ", ".join(cls._registry.keys())
        raise ValueError(
            f"Unknown benchmark: {benchmark_name}\n"
            f"Available benchmarks: {available}"
        )

    @classmethod
    def register(cls, name: str, loader_class: type) -> None:
        cls._registry[name.lower()] = loader_class

    @classmethod
    def list_benchmarks(cls) -> List[str]:
        return list(cls._registry.keys())
