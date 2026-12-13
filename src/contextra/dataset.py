"""Validated immutable datasets; annotations never belong to execution inputs."""

import re
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib.resources import as_file, files
from pathlib import Path

from .catalogue_workload import CATALOGUE_DATASETS
from .code_workload import CODE_DATASETS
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
    _open_directory,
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
from .multilingual import CONDITIONS, LanguageProfile, parse_language_profile
from .passages import segment

REF013_DATASETS = ("ref013-epoch1-v1", "ref013-epoch2-v1")
BUILTIN_DATASETS = (
    "reference-v1",
    "semantic-v1",
    *CONDITIONS,
    *CODE_DATASETS,
    *REF013_DATASETS,
    *CATALOGUE_DATASETS,
)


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
        # Check the character count before encoding to bound the intermediate UTF-8 bytes.
        if not isinstance(self.snapshot, str) or len(self.snapshot) > MAX_DATASET_MANIFEST_BYTES:
            raise DatasetError("manifest.json: invalid input or byte limit exceeded")
        try:
            raw = self.snapshot.encode("utf-8")
        except UnicodeError:
            raise DatasetError("manifest.json: invalid input") from None
        if len(raw) > MAX_DATASET_MANIFEST_BYTES:
            raise DatasetError("manifest.json: input exceeds byte limit")
        return _decode_dataset_manifest(raw)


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
        manifest = self.manifest.to_dict()
        schema = manifest.get("schema_version")
        if type(schema) is not int or schema not in (1, 2, 3):
            raise DatasetError("unsupported schema_version")
        if schema == 3:
            try:
                _manifest_files(manifest)
                _check_dataset_budget(self, manifest)
            except (ValueError, TypeError, RecursionError, OverflowError):
                raise DatasetError(
                    "invalid schema-3 manifest, language profile or dataset bounds"
                ) from None
        elif "language_profile" in manifest:
            raise DatasetError("language_profile requires dataset schema 3")
        passages = {p.passage_id: p for p in segment(self.corpus)} if schema >= 2 else {}
        documents = {d.id: d.text for d in self.corpus}
        for annotation in self.annotations:
            if schema in (2, 3) and annotation.category is None:
                raise DatasetError("passage annotation requires category")
            if schema == 1 and annotation.category is not None:
                raise DatasetError("category requires dataset schema 2")
            for e in annotation.evidence:
                if schema in (2, 3):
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
    def language_profile(self) -> LanguageProfile | None:
        manifest = self.manifest.to_dict()
        if manifest.get("schema_version") != 3:
            return None
        return parse_language_profile(
            manifest.get("language_profile"),
            manifest.get("language"),
            [doc.id for doc in self.corpus],
            [question.id for question in self.questions],
        )

    @property
    def fingerprint(self) -> str:
        manifest = self.manifest.to_dict()
        identity = {
            k: manifest[k]
            for k in ("dataset_id", "version", "schema_version", "language", "license")
        }
        if manifest["schema_version"] == 3:
            identity["language_profile"] = manifest["language_profile"]
        return fingerprint(
            {
                "manifest": identity,
                "documents": [d.to_dict() for d in self.corpus],
                "questions": [{"id": q.id, "text": q.text} for q in self.questions],
                "annotations": [a.to_dict() for a in self.annotations],
            }
        )


def _read_records(raw: bytes, name: str) -> list[dict[str, Json]]:
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeError:
        raise DatasetError(f"{name}: unreadable UTF-8 file") from None
    if not lines:
        raise DatasetError(f"{name}: empty file")
    records = []
    for line, text in enumerate(lines, 1):
        try:
            records.append(as_object(loads(text)))
        except (ValueError, RecursionError, OverflowError):
            raise DatasetError(f"{name}:{line}: invalid JSON record") from None
    return records


def _manifest_files(manifest: dict[str, Json]) -> dict[str, str]:
    schema = manifest.get("schema_version")
    if type(schema) is not int or schema not in (1, 2, 3):
        raise ValueError("unsupported schema_version")
    required = {
        "schema_version",
        "dataset_id",
        "version",
        "title",
        "description",
        "license",
        "provenance",
        "language",
        "files",
    }
    if schema == 3:
        required.add("language_profile")
        if set(manifest) != required:
            raise ValueError("schema-3 manifest fields are incomplete or unknown")
    else:
        fields(manifest, required)
    for key in required - {"schema_version", "files", "language_profile"}:
        nonempty(manifest[key])
    file_map = as_object(manifest["files"])
    file_fields = {"documents", "questions", "annotations"}
    if schema == 3:
        if set(file_map) != file_fields:
            raise ValueError("schema-3 manifest file fields are incomplete or unknown")
    else:
        fields(file_map, file_fields)
    names = {key: nonempty(value) for key, value in file_map.items()}
    for name in names.values():
        if re.search(r"[/\\]", name) or ".." in name or Path(name).is_absolute():
            raise ValueError("file must be a plain relative filename")
        if schema == 3 and (not name.isprintable() or len(name) > 255 or name == "."):
            raise ValueError("schema-3 file must be a bounded plain relative filename")
    if schema == 3 and len(set(names.values())) != len(names):
        raise ValueError("schema-3 record filenames must be distinct")
    return names


def _contained_path(root: Path, candidate: Path) -> Path:
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("file escapes dataset directory")
    return resolved


def _parse_manifest_object(manifest: dict[str, Json], root: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for key, name in _manifest_files(manifest).items():
        candidate = root / name
        resolved = _contained_path(root, candidate)
        if manifest["schema_version"] == 3 and resolved != candidate:
            raise ValueError("schema-3 dataset records require regular files without symlinks")
        paths[key] = resolved
    return paths


def _decode_dataset_manifest(
    raw: bytes,
    *,
    max_depth: int = MAX_JSON_DEPTH,
    stage: str = "manifest.json",
    error_cls: type[ContextraError] = DatasetError,
) -> dict[str, Json]:
    try:
        manifest = as_object(loads(raw.decode("utf-8")))
        _validate_json_tree(manifest, max_depth=max_depth)
    except (ValueError, TypeError, RecursionError, OverflowError):
        raise error_cls(f"{stage}: invalid input") from None
    return manifest


def _dataset_root(path: str | Path, error_cls: type[ContextraError]) -> Path:
    try:
        return Path(path).resolve()
    except (OSError, RuntimeError, ValueError):
        raise error_cls("dataset: invalid directory") from None


def _read_dataset_member(
    root: Path,
    root_fd: int,
    resolved: Path,
    stage: str,
    max_bytes: int,
    error_cls: type[ContextraError],
) -> bytes:
    relative = resolved.relative_to(root)
    with _open_directory(relative.parent, stage, error_cls, dir_fd=root_fd) as parent:
        return _read_bounded_bytes(relative.name, stage, max_bytes, error_cls, dir_fd=parent)


def _read_manifest_and_paths(
    root: Path,
    root_fd: int,
    max_bytes: int,
    max_depth: int,
    error_cls: type[ContextraError],
) -> tuple[dict[str, Json], dict[str, Path]]:
    stage = "manifest.json" if error_cls is DatasetError else "dataset"
    try:
        candidate = root / "manifest.json"
        resolved = _contained_path(root, candidate)
        raw = _read_dataset_member(root, root_fd, resolved, stage, max_bytes, error_cls)
        manifest = _decode_dataset_manifest(
            raw, max_depth=max_depth, stage=stage, error_cls=error_cls
        )
        if manifest.get("schema_version") == 3 and resolved != candidate:
            raise ValueError("schema-3 manifest cannot be a symlink")
        paths = _parse_manifest_object(manifest, root)
    except ContextraError:
        raise
    except ValueError as error:
        # Keep actionable containment diagnostics for local dataset inspection.
        if error_cls is DatasetError:
            raise DatasetError(f"manifest.json: {error}") from None
        raise error_cls("dataset: invalid input") from None
    except (OSError, RuntimeError):
        raise error_cls(f"{stage}: cannot read input") from None
    return manifest, paths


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
                    if schema in (2, 3):
                        required.add("category")
                    fields(record, required)
                    evidence = []
                    for raw in as_array(record["evidence"]):
                        e = as_object(raw)
                        fields(
                            e,
                            {"document_id", "quote", "passage_id"}
                            if schema in (2, 3)
                            else {"document_id", "quote"},
                        )
                        evidence.append(
                            Evidence(
                                nonempty(e["document_id"]),
                                nonempty(e["quote"]),
                                nonempty(e["passage_id"]) if schema in (2, 3) else None,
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
                        nonempty(record["category"]) if schema in (2, 3) else None,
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
    root = _dataset_root(path, DatasetError)
    with _open_directory(root, "dataset", DatasetError) as root_fd:
        manifest, paths = _read_manifest_and_paths(
            root, root_fd, MAX_DATASET_MANIFEST_BYTES, MAX_JSON_DEPTH, DatasetError
        )
        if manifest["schema_version"] == 3:
            try:
                return _read_bounded_records(manifest, paths, root, root_fd)
            except EconomicsError:
                raise DatasetError("invalid schema-3 dataset records or language profile") from None
        remaining = MAX_DATASET_JSONL_BYTES
        records_by_kind = {}
        for kind, data_path in paths.items():
            raw = _read_dataset_member(
                root, root_fd, data_path, data_path.name, remaining, DatasetError
            )
            remaining -= len(raw)
            records_by_kind[kind] = _read_records(raw, data_path.name)
    return _build_dataset_from_records(manifest, paths, records_by_kind)


def _load_dataset_from_member_bytes(
    manifest_bytes: bytes,
    read_member_fn: Callable[[str, int], bytes],
    *,
    max_jsonl_bytes: int = MAX_DATASET_JSONL_BYTES,
    max_depth: int = MAX_JSON_DEPTH,
    max_records: int = MAX_LEDGER_ENTRIES,
) -> tuple[Dataset, int]:
    """Decode and validate a dataset directly from pre-admitted bytes without reopening paths."""
    manifest = _decode_dataset_manifest(
        manifest_bytes, max_depth=max_depth, stage="manifest.json", error_cls=DatasetError
    )
    try:
        file_names = _manifest_files(manifest)
    except (ValueError, KeyError, TypeError) as exc:
        raise DatasetError(f"manifest.json: {exc}") from None

    remaining = max_jsonl_bytes
    virtual_paths: dict[str, Path] = {}
    records_by_kind: dict[str, list[dict[str, Json]]] = {}
    used_bytes = len(manifest_bytes)
    for kind in ("documents", "questions", "annotations"):
        fname = file_names[kind]
        vpath = Path(fname)
        virtual_paths[kind] = vpath
        raw = read_member_fn(fname, remaining)
        used_bytes += len(raw)
        remaining -= len(raw)
        if remaining < 0:
            raise DatasetError(f"{fname}: dataset exceeds byte limit")
        if manifest["schema_version"] == 3:
            try:
                text = raw.decode("utf-8")
                lines = text.removesuffix("\n").split("\n")
            except UnicodeDecodeError:
                raise DatasetError(f"{fname}: unreadable UTF-8 file") from None
            if not lines or len(lines) > max_records:
                raise DatasetError(f"{fname}: invalid record count")
            parsed_rows: list[dict[str, Json]] = []
            for line, line_text in enumerate(lines, 1):
                try:
                    obj = as_object(loads(line_text))
                    _validate_json_tree(obj, max_depth=max_depth)
                except (ValueError, RecursionError, OverflowError):
                    raise DatasetError(f"{fname}:{line}: invalid JSON record") from None
                parsed_rows.append(obj)
            records_by_kind[kind] = parsed_rows
        else:
            parsed_rows = _read_records(raw, fname)
            if len(parsed_rows) > max_records:
                raise DatasetError(f"{fname}: invalid record count")
            for line, obj in enumerate(parsed_rows, 1):
                try:
                    _validate_json_tree(obj, max_depth=max_depth)
                except (ValueError, RecursionError, OverflowError):
                    raise DatasetError(f"{fname}:{line}: nested JSON bound exceeded") from None
            records_by_kind[kind] = parsed_rows

    dataset = _build_dataset_from_records(manifest, virtual_paths, records_by_kind)
    if manifest["schema_version"] == 3:
        _check_language_ids(dataset, MAX_ECONOMIC_ID_CHARS)
    dataset.validate()
    return dataset, used_bytes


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
    allow_directory_symlinks: bool = True,
) -> Dataset:
    root = (
        _dataset_root(path, EconomicsError) if allow_directory_symlinks else Path(path).absolute()
    )
    with _open_directory(root, "dataset", EconomicsError) as root_fd:
        manifest, paths = _read_manifest_and_paths(
            root, root_fd, max_manifest_bytes, max_depth, EconomicsError
        )
        _check_economic_id(manifest["dataset_id"], "dataset", max_chars=max_id_chars)
        _check_economic_id(manifest["version"], "dataset", max_chars=max_id_chars)
        return _read_bounded_records(
            manifest,
            paths,
            root,
            root_fd,
            max_jsonl_bytes=max_jsonl_bytes,
            max_depth=max_depth,
            max_records=max_records,
            max_id_chars=max_id_chars,
        )


def _read_bounded_records(
    manifest: dict[str, Json],
    paths: dict[str, Path],
    root: Path,
    root_fd: int,
    *,
    max_jsonl_bytes: int = MAX_DATASET_JSONL_BYTES,
    max_depth: int = MAX_JSON_DEPTH,
    max_records: int = MAX_LEDGER_ENTRIES,
    max_id_chars: int = MAX_ECONOMIC_ID_CHARS,
) -> Dataset:
    remaining = max_jsonl_bytes
    records_by_kind: dict[str, list[dict[str, Json]]] = {}
    for kind in ("documents", "questions", "annotations"):
        data_path = paths[kind]
        raw = _read_dataset_member(root, root_fd, data_path, "dataset", remaining, EconomicsError)
        remaining -= len(raw)
        try:
            text = raw.decode("utf-8")
            lines = (
                text.removesuffix("\n").split("\n")
                if manifest["schema_version"] == 3
                else text.splitlines()
            )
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
    if manifest["schema_version"] == 3:
        _check_language_ids(dataset, max_id_chars)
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
    _check_dataset_budget(
        dataset,
        manifest,
        max_manifest_bytes=max_manifest_bytes,
        max_jsonl_bytes=max_jsonl_bytes,
        max_depth=max_depth,
        max_records=max_records,
        max_id_chars=max_id_chars,
    )


def _check_language_ids(dataset: Dataset, max_id_chars: int) -> None:
    profile = dataset.language_profile
    assert profile is not None
    for identifier in (*profile.document_languages, *profile.case_ids.values()):
        _check_economic_id(identifier, "dataset", max_chars=max_id_chars)


def _check_dataset_budget(
    dataset: Dataset,
    manifest: dict[str, Json],
    *,
    max_manifest_bytes: int = MAX_DATASET_MANIFEST_BYTES,
    max_jsonl_bytes: int = MAX_DATASET_JSONL_BYTES,
    max_depth: int = MAX_JSON_DEPTH,
    max_records: int = MAX_LEDGER_ENTRIES,
    max_id_chars: int = MAX_ECONOMIC_ID_CHARS,
) -> None:
    if manifest["schema_version"] == 3:
        _check_language_ids(dataset, max_id_chars)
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
