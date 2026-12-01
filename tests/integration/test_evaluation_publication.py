import os
from pathlib import Path
from typing import cast

import pytest

from contextra import EvaluationArtifact, evaluate_result, load_builtin_dataset, write_evaluation
from contextra.cli import main
from contextra.jsonio import EvaluationError
from contextra.reference_profile import load_reference_profile

ROOT = Path(__file__).parents[2]
PROFILE = ROOT / "examples/evaluation-demo/reference-v1-profile.json"
SOURCE = ROOT / "tests/fixtures/results/m1-offline-v1.json"


def evaluate() -> EvaluationArtifact:
    d = load_builtin_dataset()
    p = load_reference_profile(PROFILE, dataset=d)
    return evaluate_result(SOURCE, dataset=d, profile=p, evaluator="eval-v2")


def test_guarded_publication_and_inert_copies(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        EvaluationArtifact()
    for payload in ({}, object(), object.__new__(EvaluationArtifact)):
        with pytest.raises(EvaluationError):
            write_evaluation(cast(EvaluationArtifact, payload), tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()
    artifact = evaluate()
    detached = artifact.to_dict()
    detached["rows"] = []
    assert artifact.to_dict()["rows"]
    p = write_evaluation(artifact, tmp_path / "published")
    assert p.name == "evaluation.json"
    original = p.read_bytes()
    alias = tmp_path / "alias"
    alias.symlink_to(p.parent, target_is_directory=True)
    for existing in (p.parent, alias, SOURCE):
        with pytest.raises(EvaluationError):
            write_evaluation(artifact, existing)
    assert p.read_bytes() == original


@pytest.mark.parametrize(
    ("phase", "committed"),
    [
        ("before-reservation", False),
        ("after-reservation", False),
        ("before-link", False),
        ("after-link", True),
        ("success-report", True),
        ("report-write", False),
        ("json-write", False),
        ("link-write", False),
        ("cleanup", True),
        ("cancel-cleanup", True),
        ("foreign-link", False),
    ],
)
def test_cli_commit_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str, committed: bool
) -> None:
    destination = tmp_path / "output"
    before = SOURCE.read_bytes()
    link, mkdir, open_fd, unlink = os.link, Path.mkdir, os.open, os.unlink

    def change_link(
        src: str,
        dst: str,
        *,
        src_dir_fd: int,
        dst_dir_fd: int,
        follow_symlinks: bool,
    ) -> None:
        if phase == "before-link":
            raise KeyboardInterrupt
        if phase == "link-write":
            raise OSError("private publication failure")
        if phase == "foreign-link":
            (destination / "evaluation.json").write_text("foreign")
            raise KeyboardInterrupt
        link(
            src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd, follow_symlinks=follow_symlinks
        )
        if phase == "after-link":
            raise KeyboardInterrupt

    def change_mkdir(
        self: Path, mode: int = 0o777, parents: bool = False, exist_ok: bool = False
    ) -> None:
        if phase == "before-reservation" and self == destination:
            raise KeyboardInterrupt
        mkdir(self, mode, parents, exist_ok)

    def change_open(
        path: str | Path, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        if phase == "after-reservation" and path == "evaluation.md":
            raise KeyboardInterrupt
        if (phase, path) in {
            ("report-write", "evaluation.md"),
            ("json-write", ".evaluation.json.tmp"),
        }:
            raise OSError("private write failure")
        return open_fd(path, flags, mode, dir_fd=dir_fd)

    def change_unlink(path: str, *, dir_fd: int | None = None) -> None:
        if phase == "cleanup":
            raise OSError("private cleanup failure")
        if phase == "cancel-cleanup":
            raise KeyboardInterrupt
        unlink(path, dir_fd=dir_fd)

    def cancelled_print(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as scoped:
        scoped.setattr("contextra.replay.os.link", change_link)
        scoped.setattr("contextra.replay.os.open", change_open)
        scoped.setattr("contextra.replay.os.unlink", change_unlink)
        scoped.setattr(Path, "mkdir", change_mkdir)
        if phase == "success-report":
            scoped.setattr("contextra.cli.print", cancelled_print, raising=False)
        observed = main(
            [
                "evaluate",
                str(SOURCE),
                "--builtin",
                "reference-v1",
                "--evaluator",
                "eval-v2",
                "--reference-profile",
                str(PROFILE),
                "--output-dir",
                str(destination),
            ]
        )
    expected = 0 if committed else 2 if phase.endswith("write") else 130
    assert observed == expected
    if phase == "before-reservation":
        assert not destination.exists()
    elif phase == "after-reservation":
        assert destination.is_dir()
    output = destination / "evaluation.json"
    if phase == "foreign-link":
        assert output.read_text() == "foreign"
    else:
        assert output.exists() is committed
    if committed:
        assert output.read_text().startswith("{")
    assert SOURCE.read_bytes() == before


def test_python_returns_committed_path_after_link_interrupt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    link = os.link

    def link_then_interrupt(
        src: str,
        dst: str,
        *,
        src_dir_fd: int,
        dst_dir_fd: int,
        follow_symlinks: bool,
    ) -> None:
        link(
            src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd, follow_symlinks=follow_symlinks
        )
        raise KeyboardInterrupt

    monkeypatch.setattr("contextra.replay.os.link", link_then_interrupt)
    result = write_evaluation(evaluate(), tmp_path / "out")
    assert result == tmp_path / "out" / "evaluation.json"
    assert result.is_file()


def test_cli_cancellation_after_publisher_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextra import load_evaluation, replay

    finish = replay._finish_publication

    def cancel_after_cleanup(
        directory: int, staged: tuple[int, int] | None, committed: bool
    ) -> None:
        finish(directory, staged, committed)
        raise KeyboardInterrupt

    monkeypatch.setattr(replay, "_finish_publication", cancel_after_cleanup)
    dest = tmp_path / "late"
    dataset = load_builtin_dataset()
    profile = load_reference_profile(PROFILE, dataset=dataset)
    original = SOURCE.read_bytes()
    exit_code = main(
        [
            "evaluate",
            str(SOURCE),
            "--builtin",
            "reference-v1",
            "--evaluator",
            "eval-v2",
            "--reference-profile",
            str(PROFILE),
            "--output-dir",
            str(dest),
        ]
    )
    load_evaluation(
        dest / "evaluation.json",
        source=SOURCE,
        dataset=dataset,
        profile=profile,
        evaluator="eval-v2",
    )
    assert SOURCE.read_bytes() == original
    assert exit_code == 0


@pytest.mark.parametrize("entry", ["cli", "python"])
def test_cancellation_at_publisher_handoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    from contextra import cli, load_evaluation, replay

    module = cli if entry == "cli" else replay
    publisher = module._publish_evaluation

    def publish_then_interrupt(
        artifact: EvaluationArtifact, destination: str | Path, publication: replay._Publication
    ) -> Path:
        published = publisher(artifact, destination, publication)
        assert published.is_file()
        assert not (published.parent / ".evaluation.json.tmp").exists()
        raise KeyboardInterrupt

    monkeypatch.setattr(module, "_publish_evaluation", publish_then_interrupt)
    dest = tmp_path / "handoff"
    dataset = load_builtin_dataset()
    profile = load_reference_profile(PROFILE, dataset=dataset)
    before = SOURCE.read_bytes()
    if entry == "cli":
        outcome = main(
            [
                "evaluate",
                str(SOURCE),
                "--builtin",
                "reference-v1",
                "--evaluator",
                "eval-v2",
                "--reference-profile",
                str(PROFILE),
                "--output-dir",
                str(dest),
            ]
        )
        assert outcome == 0
    else:
        assert write_evaluation(evaluate(), dest) == dest / "evaluation.json"
    assert SOURCE.read_bytes() == before
    load_evaluation(
        dest / "evaluation.json",
        source=SOURCE,
        dataset=dataset,
        profile=profile,
        evaluator="eval-v2",
    )
