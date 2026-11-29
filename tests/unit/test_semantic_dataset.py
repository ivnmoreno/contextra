from dataclasses import replace

import pytest

from contextra import DatasetError, load_builtin_dataset
from contextra.dataset import Evidence


def test_schema_two_does_not_infer_a_passage_from_the_quote() -> None:
    dataset = load_builtin_dataset("semantic-v1")
    annotation = dataset.annotations[0]
    evidence = annotation.evidence[0]
    for invalid in (None, f"{evidence.document_id}#999", "wrong-document#1"):
        with pytest.raises(DatasetError):
            replace(
                dataset,
                annotations=(
                    replace(annotation, evidence=(replace(evidence, passage_id=invalid),)),
                    *dataset.annotations[1:],
                ),
            )
    with pytest.raises(DatasetError):
        replace(dataset, annotations=(replace(annotation, category=None), *dataset.annotations[1:]))


def test_schema_one_keeps_legacy_optional_fields_omitted() -> None:
    annotation = next(a for a in load_builtin_dataset().annotations if a.answerable)
    assert "category" not in annotation.to_dict()
    assert "passage_id" not in repr(annotation.to_dict())
    assert Evidence("document", "quote").passage_id is None
