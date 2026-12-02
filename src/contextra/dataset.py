"""Validated immutable datasets; annotations never belong to execution inputs."""

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.resources import as_file, files
from pathlib import Path

from .jsonio import (
    MAX_DATASET_JSONL_BYTES,
    MAX_DATASET_MANIFEST_BYTES,
    MAX_ECONOMIC_ID_CHARS,
    MAX_JSON_DEPTH,
    MAX_LEDGER_ENTRIES,
    ContextraError,
    EconomicsError,
    Json,
    _check_canonical_budget,
    _check_economic_id,
    _loads_bounded_economics_json,
    _read_bounded_bytes,
    _validate_json_tree,
    as_array,
    as_object,
    as_string,
    canonical,
    fields,
    fingerprint,
    loads,
    nonempty,
)
from .passages import segment

BUILTIN_DATASETS = ("reference-v1", "semantic-v1")


class DatasetError(ContextraError):
    """Invalid dataset or contained file reference."""


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    parts = []
    for i, char in enumerate(text):
        joiner = (
            char in "-_."
            and 0 < i < len(text) - 1
            and text[i - 1].isalnum()
            and text[i + 1].isalnum()
        )
        parts.append(char if char.isalnum() or joiner else " ")
    return " ".join("".join(parts).split())


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    title: str | None = None
    metadata_json: str = "{}"
    _metadata_supplied: bool = True

    def __post_init__(self) -> None:
        nonempty(self.id)
        nonempty(self.text)
        if self.title is not None:
            as_string(self.title)
        metadata = as_object(loads(self.metadata_json))
        if type(self._metadata_supplied) is not bool or (not self._metadata_supplied and metadata):
            raise ValueError("metadata presence does not match record contents")
        for key, value in metadata.items():
            if key in {"answer", "expected_answers", "evidence", "answerable"}:
                raise ValueError("evaluator metadata forbidden")
            if not isinstance(value, (str, int, float, bool)):
                raise ValueError("metadata values must be scalar")
        canonical(metadata)

    @property
    def metadata(self) -> dict[str, Json]:
        return as_object(loads(self.metadata_json))

    def to_dict(self) -> dict[str, Json]:
        result: dict[str, Json] = {"id": self.id, "text": self.text}
        if self._metadata_supplied:
            result["metadata"] = self.metadata
        if self.title is not None:
            result["title"] = self.title
        return result


@dataclass(frozen=True)
class ExecutionQuestion:
    id: str
    text: str

    def __post_init__(self) -> None:
        nonempty(self.id)
        nonempty(self.text)


Corpus = tuple[Document, ...]


@dataclass(frozen=True)
class Evidence:
    document_id: str
    quote: str
    passage_id: str | None = None

    def to_dict(self) -> dict[str, Json]:
        data: dict[str, Json] = {"document_id": self.document_id, "quote": self.quote}
        if self.passage_id is not None:
            data["passage_id"] = self.passage_id
        return data


@dataclass(frozen=True)
class QuestionAnnotation:
    question_id: str
    answerable: bool
    expected_answers: tuple[str, ...]
    evidence: tuple[Evidence, ...]
    category: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "expected_answers", tuple(self.expected_answers))
        object.__setattr__(self, "evidence", tuple(self.evidence))
        nonempty(self.question_id)
        if self.category is not None:
            nonempty(self.category)
        for answer in self.expected_answers:
            nonempty(answer)
        if type(self.answerable) is not bool:
            raise ValueError("answerable must be boolean")
        if bool(self.expected_answers) != self.answerable or bool(self.evidence) != self.answerable:
            raise ValueError("answerability/annotations inconsistent")
        if any(not normalize(a) for a in self.expected_answers):
            raise ValueError("empty normalized answer variant")
        if any(not e.quote.strip() for e in self.evidence):
            raise ValueError("empty evidence quote")

    def to_dict(self) -> dict[str, Json]:
        data: dict[str, Json] = {
            "question_id": self.question_id,
            "answerable": self.answerable,
            "expected_answers": list(self.expected_answers),
            "evidence": [e.to_dict() for e in self.evidence],
        }
        if self.category is not None:
            data["category"] = self.category
        return data


Annotations = tuple[QuestionAnnotation, ...]


@dataclass(frozen=True)
class DatasetManifest:
    snapshot: str

    def to_dict(self) -> dict[str, Json]:
        return as_object(loads(self.snapshot))


@dataclass(frozen=True)
class Dataset:
    manifest: DatasetManifest
    corpus: Corpus
    questions: tuple[ExecutionQuestion, ...]
    annotations: Annotations

    def __post_init__(self) -> None:
        for name in ("corpus", "questions", "annotations"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        self.validate()

    def validate(self) -> None:
        if not self.corpus or not self.questions:
            raise DatasetError("empty corpus or question set")
        ids = [d.id for d in self.corpus]
        questions = [q.id for q in self.questions]
        annotation_ids = [a.question_id for a in self.annotations]
        if len(set(ids)) != len(ids) or len(set(questions)) != len(questions):
            raise DatasetError("duplicate document/question identifiers")
        if len(set(annotation_ids)) != len(annotation_ids) or set(annotation_ids) != set(questions):
            raise DatasetError("missing, duplicate or unknown question annotations")
        schema = self.manifest.to_dict()["schema_version"]
        if type(schema) is not int or schema not in (1, 2):
            raise DatasetError("unsupported schema_version")
        passages = {p.passage_id: p for p in segment(self.corpus)} if schema == 2 else {}
        documents = {d.id: d.text for d in self.corpus}
        for annotation in self.annotations:
            if schema == 2 and annotation.category is None:
                raise DatasetError("schema-2 annotation requires category")
            if schema == 1 and annotation.category is not None:
                raise DatasetError("category requires dataset schema 2")
            for e in annotation.evidence:
                if schema == 2:
                    passage = passages.get(e.passage_id or "")
                    if passage is None or passage.document_id != e.document_id:
                        raise DatasetError("invalid evidence passage reference")
                    text = passage.text
                else:
                    if e.passage_id is not None:
                        raise DatasetError("passage_id requires dataset schema 2")
                    text = documents.get(e.document_id, "")
                if " ".join(e.quote.split()) not in " ".join(text.split()):
                    raise DatasetError("missing evidence document or quote not found")

    @property
    def fingerprint(self) -> str:
        manifest = self.manifest.to_dict()
        identity = {
            k: manifest[k]
            for k in ("dataset_id", "version", "schema_version", "language", "license")
        }
        return fingerprint(
            {
                "manifest": identity,
                "documents": [d.to_dict() for d in self.corpus],
                "questions": [{"id": q.id, "text": q.text} for q in self.questions],
                "annotations": [a.to_dict() for a in self.annotations],
            }
        )


def _read_records(path: Path) -> list[dict[str, Json]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as error:
        raise DatasetError(f"{path.name}: unreadable UTF-8 file") from error
    if not lines:
        raise DatasetError(f"{path.name}: empty file")
    records = []
    for line, text in enumerate(lines, 1):
        try:
            records.append(as_object(loads(text)))
        except ValueError as error:
            raise DatasetError(f"{path.name}:{line}: {error}") from error
    return records


def _parse_manifest_object(manifest: dict[str, Json], root: Path) -> dict[str, Path]:
    fields(
        manifest,
        {
            "schema_version",
            "dataset_id",
            "version",
            "title",
            "description",
            "license",
            "provenance",
            "language",
            "files",
        },
    )
    schema = manifest["schema_version"]
    if type(schema) is not int or schema not in (1, 2):
        raise ValueError("unsupported schema_version")
    for key in manifest.keys() - {"schema_version", "files"}:
        nonempty(manifest[key])
    file_map = as_object(manifest["files"])
    fields(file_map, {"documents", "questions", "annotations"})
    paths: dict[str, Path] = {}
    for key, name in file_map.items():
        name = nonempty(name)
        if re.search(r"[/\\]", name) or ".." in name or Path(name).is_absolute():
            raise ValueError("file must be a plain relative filename")
        resolved = (root / name).resolve()
        if not resolved.is_relative_to(root):
            raise ValueError("file escapes dataset directory")
        paths[key] = resolved
    return paths


def _build_dataset_from_records(
    manifest: dict[str, Json],
    paths: dict[str, Path],
    records_by_kind: Mapping[str, list[dict[str, Json]]],
) -> Dataset:
    schema = manifest["schema_version"]
    documents: list[Document] = []
    questions: list[ExecutionQuestion] = []
    annotations: list[QuestionAnnotation] = []
    document_ids: set[str] = set()
    question_ids: set[str] = set()
    annotation_ids: set[str] = set()
    for kind, data_path in paths.items():
        for line, record in enumerate(records_by_kind[kind], 1):
            try:
                if kind == "documents":
                    fields(record, {"id", "text"}, {"title", "metadata"})
                    doc = Document(
                        nonempty(record["id"]),
                        nonempty(record["text"]),
                        as_string(record["title"]) if "title" in record else None,
                        canonical(record.get("metadata", {})),
                        "metadata" in record,
                    )
                    if doc.id in document_ids:
                        raise ValueError("duplicate document identifier")
                    document_ids.add(doc.id)
                    documents.append(doc)
                elif kind == "questions":
                    fields(record, {"id", "text"})
                    q = ExecutionQuestion(nonempty(record["id"]), nonempty(record["text"]))
                    if q.id in question_ids:
                        raise ValueError("duplicate question identifier")
                    question_ids.add(q.id)
                    questions.append(q)
                else:
                    required = {"question_id", "answerable", "expected_answers", "evidence"}
                    if schema == 2:
                        required.add("category")
                    fields(record, required)
                    evidence = []
                    for raw in as_array(record["evidence"]):
                        e = as_object(raw)
                        fields(
                            e,
                            {"document_id", "quote", "passage_id"}
                            if schema == 2
                            else {"document_id", "quote"},
                        )
                        evidence.append(
                            Evidence(
                                nonempty(e["document_id"]),
                                nonempty(e["quote"]),
                                nonempty(e["passage_id"]) if schema == 2 else None,
                            )
                        )
                    answerable = record["answerable"]
                    if type(answerable) is not bool:
                        raise ValueError("answerable must be boolean")
                    annotation = QuestionAnnotation(
                        nonempty(record["question_id"]),
                        answerable,
                        tuple(as_string(v) for v in as_array(record["expected_answers"])),
                        tuple(evidence),
                        nonempty(record["category"]) if schema == 2 else None,
                    )
                    if annotation.question_id in annotation_ids:
                        raise ValueError("duplicate annotation")
                    annotation_ids.add(annotation.question_id)
                    annotations.append(annotation)
            except ValueError as error:
                raise DatasetError(f"{data_path.name}:{line}: {error}") from error
    texts = {d.id: d.text for d in documents}
    for line, annotation in enumerate(annotations, 1):
        if annotation.question_id not in question_ids:
            raise DatasetError(f"{paths['annotations'].name}:{line}: unknown question reference")
        for span in annotation.evidence:
            if span.document_id not in texts or " ".join(span.quote.split()) not in " ".join(
                texts[span.document_id].split()
            ):
                raise DatasetError(
                    f"{paths['annotations'].name}:{line}: "
                    "missing evidence document or quote not found"
                )
    for line, question in enumerate(questions, 1):
        if question.id not in annotation_ids:
            raise DatasetError(f"{paths['questions'].name}:{line}: question missing annotation")
    try:
        return Dataset(
            DatasetManifest(canonical(manifest)),
            tuple(documents),
            tuple(questions),
            tuple(annotations),
        )
    except DatasetError as error:
        raise DatasetError(f"documents.jsonl/questions.jsonl/annotations.jsonl: {error}") from error


def load_dataset(path: str | Path) -> Dataset:
    root = Path(path).resolve()
    try:
        manifest_path = (root / "manifest.json").resolve()
        if not manifest_path.is_relative_to(root):
            raise ValueError("manifest escapes dataset directory")
        manifest = as_object(loads(manifest_path.read_text(encoding="utf-8")))
        paths = _parse_manifest_object(manifest, root)
    except (OSError, UnicodeError, ValueError, RuntimeError) as error:
        raise DatasetError(f"manifest.json: {error}") from error
    records_by_kind = {kind: _read_records(data_path) for kind, data_path in paths.items()}
    return _build_dataset_from_records(manifest, paths, records_by_kind)


def load_builtin_dataset(name: str = "reference-v1") -> Dataset:
    if name not in BUILTIN_DATASETS:
        raise DatasetError("unknown builtin dataset; available: " + ", ".join(BUILTIN_DATASETS))
    with as_file(files("contextra").joinpath("data", name)) as path:
        return load_dataset(path)


def _read_bounded_dataset(
    path: str | Path,
    *,
    max_manifest_bytes: int = MAX_DATASET_MANIFEST_BYTES,
    max_jsonl_bytes: int = MAX_DATASET_JSONL_BYTES,
    max_depth: int = MAX_JSON_DEPTH,
    max_records: int = MAX_LEDGER_ENTRIES,
    max_id_chars: int = MAX_ECONOMIC_ID_CHARS,
) -> Dataset:
    try:
        root = Path(path).resolve()
        manifest_path = (root / "manifest.json").resolve()
        if not manifest_path.is_relative_to(root):
            raise EconomicsError("dataset: invalid input")
    except EconomicsError:
        raise
    except (OSError, RuntimeError, ValueError):
        raise EconomicsError("dataset: cannot read input") from None
    manifest_raw = _read_bounded_bytes(
        manifest_path, "dataset", max_manifest_bytes, error_cls=EconomicsError
    )
    manifest_json = _loads_bounded_economics_json(manifest_raw, "dataset", max_depth=max_depth)
    try:
        manifest = as_object(manifest_json)
        paths = _parse_manifest_object(manifest, root)
    except (ValueError, RuntimeError):
        raise EconomicsError("dataset: invalid input") from None
    _check_economic_id(manifest["dataset_id"], "dataset", max_chars=max_id_chars)
    _check_economic_id(manifest["version"], "dataset", max_chars=max_id_chars)

    remaining = max_jsonl_bytes
    records_by_kind: dict[str, list[dict[str, Json]]] = {}
    for kind in ("documents", "questions", "annotations"):
        data_path = paths[kind]
        raw = _read_bounded_bytes(data_path, "dataset", remaining, error_cls=EconomicsError)
        remaining -= len(raw)
        try:
            lines = raw.decode("utf-8").splitlines()
        except UnicodeDecodeError:
            raise EconomicsError("dataset: invalid input") from None
        if not lines or len(lines) > max_records:
            raise EconomicsError("dataset: invalid input")
        kind_records: list[dict[str, Json]] = []
        for line_text in lines:
            parsed = _loads_bounded_economics_json(
                line_text.encode("utf-8"), "dataset", max_depth=max_depth
            )
            try:
                kind_records.append(as_object(parsed))
            except ValueError:
                raise EconomicsError("dataset: invalid input") from None
        records_by_kind[kind] = kind_records

    try:
        dataset = _build_dataset_from_records(manifest, paths, records_by_kind)
    except (DatasetError, ValueError):
        raise EconomicsError("dataset: invalid input") from None
    for question in dataset.questions:
        _check_economic_id(question.id, "dataset", max_chars=max_id_chars)
    return dataset


def _read_bounded_builtin_dataset(
    name: str = "reference-v1",
    *,
    max_manifest_bytes: int = MAX_DATASET_MANIFEST_BYTES,
    max_jsonl_bytes: int = MAX_DATASET_JSONL_BYTES,
    max_depth: int = MAX_JSON_DEPTH,
    max_records: int = MAX_LEDGER_ENTRIES,
    max_id_chars: int = MAX_ECONOMIC_ID_CHARS,
) -> Dataset:
    if name not in BUILTIN_DATASETS:
        raise EconomicsError("dataset: unknown builtin dataset")
    with as_file(files("contextra").joinpath("data", name)) as path:
        return _read_bounded_dataset(
            path,
            max_manifest_bytes=max_manifest_bytes,
            max_jsonl_bytes=max_jsonl_bytes,
            max_depth=max_depth,
            max_records=max_records,
            max_id_chars=max_id_chars,
        )


def _validate_economics_dataset(
    dataset: Dataset,
    *,
    max_manifest_bytes: int = MAX_DATASET_MANIFEST_BYTES,
    max_jsonl_bytes: int = MAX_DATASET_JSONL_BYTES,
    max_depth: int = MAX_JSON_DEPTH,
    max_records: int = MAX_LEDGER_ENTRIES,
    max_id_chars: int = MAX_ECONOMIC_ID_CHARS,
) -> None:
    if type(dataset) is not Dataset:
        raise EconomicsError("dataset: expected a Dataset")
    try:
        dataset.validate()
        manifest = dataset.manifest.to_dict()
    except (DatasetError, ValueError, TypeError, AttributeError):
        raise EconomicsError("dataset: invalid input") from None
    if (
        len(dataset.corpus) > max_records
        or len(dataset.questions) > max_records
        or len(dataset.annotations) > max_records
    ):
        raise EconomicsError("dataset: invalid input")
    _check_canonical_budget(
        manifest,
        "dataset",
        max_bytes=max_manifest_bytes,
        max_depth=max_depth,
        include_lf=True,
    )
    _check_economic_id(manifest.get("dataset_id"), "dataset", max_chars=max_id_chars)
    _check_economic_id(manifest.get("version"), "dataset", max_chars=max_id_chars)
    remaining = max_jsonl_bytes
    for doc in dataset.corpus:
        try:
            doc_obj = as_object(doc.to_dict())
            _validate_json_tree(doc_obj, max_depth=max_depth)
        except ValueError:
            raise EconomicsError("dataset: invalid input") from None
        encoded = _check_canonical_budget(
            doc_obj, "dataset", max_bytes=remaining, max_depth=max_depth, include_lf=True
        )
        remaining -= len(encoded)
    for question in dataset.questions:
        _check_economic_id(question.id, "dataset", max_chars=max_id_chars)
        encoded = _check_canonical_budget(
            {"id": question.id, "text": question.text},
            "dataset",
            max_bytes=remaining,
            max_depth=max_depth,
            include_lf=True,
        )
        remaining -= len(encoded)
    for annotation in dataset.annotations:
        encoded = _check_canonical_budget(
            annotation.to_dict(),
            "dataset",
            max_bytes=remaining,
            max_depth=max_depth,
            include_lf=True,
        )
        remaining -= len(encoded)
