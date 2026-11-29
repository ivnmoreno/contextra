"""Validated immutable datasets; annotations never belong to execution inputs."""

import re
import unicodedata
from dataclasses import dataclass
from importlib.resources import as_file, files
from pathlib import Path

from .jsonio import (
    ContextraError,
    Json,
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


def load_dataset(path: str | Path) -> Dataset:
    root = Path(path).resolve()
    try:
        manifest_path = (root / "manifest.json").resolve()
        if not manifest_path.is_relative_to(root):
            raise ValueError("manifest escapes dataset directory")
        manifest = as_object(loads(manifest_path.read_text(encoding="utf-8")))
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
        paths = {}
        for key, name in file_map.items():
            name = nonempty(name)
            if re.search(r"[/\\]", name) or ".." in name or Path(name).is_absolute():
                raise ValueError("file must be a plain relative filename")
            resolved = (root / name).resolve()
            if not resolved.is_relative_to(root):
                raise ValueError("file escapes dataset directory")
            paths[key] = resolved
    except (OSError, UnicodeError, ValueError, RuntimeError) as error:
        raise DatasetError(f"manifest.json: {error}") from error
    documents = []
    questions = []
    annotations = []
    document_ids: set[str] = set()
    question_ids: set[str] = set()
    annotation_ids: set[str] = set()
    for kind, data_path in paths.items():
        for line, record in enumerate(_read_records(data_path), 1):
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


def load_builtin_dataset(name: str = "reference-v1") -> Dataset:
    if name not in BUILTIN_DATASETS:
        raise DatasetError("unknown builtin dataset; available: " + ", ".join(BUILTIN_DATASETS))
    with as_file(files("contextra").joinpath("data", name)) as path:
        return load_dataset(path)
