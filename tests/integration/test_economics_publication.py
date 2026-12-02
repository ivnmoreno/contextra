import os
from pathlib import Path
from typing import Any

import pytest

import contextra.economics as econ_mod
from contextra.config import load_config
from contextra.dataset import load_dataset
from contextra.economics import (
    _Publication,
    _PublicationCancelled,
    _publish_economics,
    derive_economics,
    write_economics,
)
from contextra.jsonio import EconomicsError, canonical
from contextra.pricing import load_pricing
from contextra.report import render_economics_report
from contextra.runner import run_experiment

ROOT = Path(__file__).parents[2]
DEMO = ROOT / "examples/evaluation-demo"
PRICING_DEMO = ROOT / "examples/economics-demo/pricing.json"


def _sample_artifact(tmp_path: Path, *, unicode_id: bool = False) -> Any:
    ds = load_dataset(DEMO / "dataset")
    src = tmp_path / "source.json"
    src.write_text(
        canonical(run_experiment(load_config(DEMO / "config.toml")).to_dict()), encoding="utf-8"
    )
    if unicode_id:
        p_path = tmp_path / "u_pricing.json"
        import json

        raw = json.loads(PRICING_DEMO.read_text(encoding="utf-8"))
        raw["pricing_id"] = 'id-\u00e9-\u2603-"q"'
        p_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        pricing = load_pricing(p_path)
    else:
        pricing = load_pricing(PRICING_DEMO)
    return derive_economics(src, dataset=ds, pricing=pricing, evaluator="eval-v1")


def test_destination_collision_and_prereservation_byte_bounds(tmp_path: Path) -> None:
    art = _sample_artifact(tmp_path, unicode_id=True)
    snap_bytes = len((econ_mod._snapshot(art) + "\n").encode("utf-8"))
    report_bytes = len(render_economics_report(art).encode("utf-8"))

    # Existing file / directory / symlink / dangling symlink / alias rejection without clobbering
    existing_file = tmp_path / "existing_file"
    existing_file.write_text("KEEP", encoding="utf-8")
    existing_dir = tmp_path / "existing_dir"
    existing_dir.mkdir()
    (existing_dir / "keep.txt").write_text("KEEP", encoding="utf-8")
    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(existing_dir)
    dangling = tmp_path / "dangling"
    dangling.symlink_to(tmp_path / "missing_target")
    alias = tmp_path / "alias_file"
    alias.symlink_to(existing_file)

    for target in (existing_file, existing_dir, sym_dir, dangling, alias):
        with pytest.raises(EconomicsError):
            write_economics(art, target)
    assert existing_file.read_text(encoding="utf-8") == "KEEP"
    assert (existing_dir / "keep.txt").read_text(encoding="utf-8") == "KEEP"

    # Pre-reservation exact vs one-over JSON + LF AND report UTF-8 caps (no directory created!)
    over_json_dest = tmp_path / "over_json"
    with pytest.raises(EconomicsError, match="^economics: output exceeds byte limit$"):
        _publish_economics(art, over_json_dest, max_economics_bytes=snap_bytes - 1)
    assert not over_json_dest.exists()

    over_rep_dest = tmp_path / "over_report"
    with pytest.raises(EconomicsError, match="^report: output exceeds byte limit$"):
        _publish_economics(
            art,
            over_rep_dest,
            max_economics_bytes=snap_bytes + 10_000,
            max_report_bytes=report_bytes - 1,
        )
    assert not over_rep_dest.exists()

    exact_dest = tmp_path / "exact_ok"
    committed = _publish_economics(
        art, exact_dest, max_economics_bytes=snap_bytes, max_report_bytes=report_bytes
    )
    assert committed == exact_dest / "economics.json"
    assert len(committed.read_bytes()) == snap_bytes
    assert len((exact_dest / "economics.md").read_bytes()) == report_bytes


@pytest.mark.parametrize("exc_cls", [OSError, NotImplementedError])
@pytest.mark.parametrize(
    "stage",
    [
        "before-reservation",
        "after-reservation",
        "report-write",
        "json-write",
        "before-link",
        "link-write",
    ],
)
def test_precommit_faults_raise_economicserror_and_preserve_foreign(
    tmp_path: Path, stage: str, exc_cls: type[BaseException]
) -> None:
    art = _sample_artifact(tmp_path)
    dest = tmp_path / f"fault_{stage}_{exc_cls.__name__}"
    foreign = tmp_path / "foreign.txt"
    foreign.write_text("KEEP", encoding="utf-8")

    def hook(current: str) -> None:
        if current == stage:
            raise exc_cls(f"injected {stage}")

    with pytest.raises(EconomicsError):
        _publish_economics(art, dest, _stage_hook=hook)
    assert foreign.read_text(encoding="utf-8") == "KEEP"
    if stage == "before-reservation":
        assert not dest.exists()
    assert not (dest / "economics.json").exists()


@pytest.mark.parametrize(
    "stage",
    [
        "before-reservation",
        "after-reservation",
        "report-write",
        "json-write",
        "before-link",
        "link-write",
    ],
)
def test_precommit_interrupts_cancel_cleanly_without_claiming_commit(
    tmp_path: Path, stage: str
) -> None:
    art = _sample_artifact(tmp_path)
    dest = tmp_path / f"int_{stage}"
    pub = _Publication()

    def hook(current: str) -> None:
        if current == stage:
            raise KeyboardInterrupt

    expected_exc: type[BaseException] = (
        KeyboardInterrupt if stage == "before-reservation" else _PublicationCancelled
    )
    with pytest.raises(expected_exc):
        _publish_economics(art, dest, pub, _stage_hook=hook)
    assert pub.committed_path is None
    assert not (dest / "economics.json").exists()


def test_postcommit_ownership_check_and_foreign_link_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    art = _sample_artifact(tmp_path)

    # 1. Fault AFTER os.link committed our own inode -> returns path & records committed_path
    for stage in ("link-write", "after-link", "cleanup"):
        for exc in (
            OSError("disk glitch"),
            NotImplementedError("unsupported"),
            KeyboardInterrupt(),
        ):
            dest = tmp_path / f"post_{stage}_{type(exc).__name__}"
            pub = _Publication()

            def post_hook(current: str, target: str = stage, err: BaseException = exc) -> None:
                if current == target:
                    raise err

            if stage == "link-write":
                real_link = os.link

                def link_then_fail(
                    src: str,
                    dst: str,
                    *,
                    src_dir_fd: int | None = None,
                    dst_dir_fd: int | None = None,
                    follow_symlinks: bool = True,
                    orig: Any = real_link,
                    err: BaseException = exc,
                ) -> None:
                    orig(
                        src,
                        dst,
                        src_dir_fd=src_dir_fd,
                        dst_dir_fd=dst_dir_fd,
                        follow_symlinks=follow_symlinks,
                    )
                    raise err

                with monkeypatch.context() as m:
                    m.setattr("contextra.economics.os.link", link_then_fail)
                    out = _publish_economics(art, dest, pub)
            else:
                out = _publish_economics(art, dest, pub, _stage_hook=post_hook)
            assert out == dest / "economics.json"
            assert pub.committed_path == out
            assert out.is_file()

    # 2. Foreign file linked at economics.json while os.link raises EEXIST/OSError ->
    # NEVER claimed and owned temp file cleaned up!
    dest_f = tmp_path / "foreign_collision"
    pub_f = _Publication()

    def inject_foreign_then_fail(
        src: str,
        dst: str,
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> None:
        (dest_f / "economics.json").write_text("FOREIGN", encoding="utf-8")
        raise FileExistsError("foreign link created first")

    with monkeypatch.context() as m:
        m.setattr("contextra.economics.os.link", inject_foreign_then_fail)
        with pytest.raises(EconomicsError):
            _publish_economics(art, dest_f, pub_f)
    assert pub_f.committed_path is None
    assert (dest_f / "economics.json").read_text(encoding="utf-8") == "FOREIGN"
    assert not (dest_f / ".economics.json.tmp").exists()


def test_ir005_06_replay_grade_dirfd_publication_and_cancellation_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import stat

    assert issubclass(_PublicationCancelled, KeyboardInterrupt)
    art = _sample_artifact(tmp_path)

    # 1. Committed files are 0o600; directory opened with O_RDONLY | O_DIRECTORY | O_NOFOLLOW;
    #    temp/report files opened with dir_fd and O_CREAT | O_EXCL | O_WRONLY;
    #    os.link called with src_dir_fd, dst_dir_fd, follow_symlinks=False.
    dest_perm = tmp_path / "perm_check"
    real_open = os.open
    real_link = os.link
    seen_dir_flags: list[int] = []
    seen_file_fds: list[tuple[str | Path, int, int | None]] = []
    seen_links: list[dict[str, Any]] = []

    def spy_open(
        path: str | Path, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        if dir_fd is None and path == dest_perm:
            seen_dir_flags.append(flags)
        elif dir_fd is not None and path in ("economics.md", ".economics.json.tmp"):
            seen_file_fds.append((path, flags, dir_fd))
        return real_open(path, flags, mode, dir_fd=dir_fd)

    def spy_link(
        src: str,
        dst: str,
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> None:
        seen_links.append(
            {
                "src": src,
                "dst": dst,
                "src_dir_fd": src_dir_fd,
                "dst_dir_fd": dst_dir_fd,
                "follow_symlinks": follow_symlinks,
            }
        )
        real_link(
            src,
            dst,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
            follow_symlinks=follow_symlinks,
        )

    with monkeypatch.context() as m:
        m.setattr("contextra.economics.os.open", spy_open)
        m.setattr("contextra.economics.os.link", spy_link)
        committed = write_economics(art, dest_perm)

    expected_dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    assert seen_dir_flags == [expected_dir_flags]
    assert {name for name, _, _ in seen_file_fds} == {"economics.md", ".economics.json.tmp"}
    assert len(seen_links) == 1
    assert seen_links[0]["src"] == ".economics.json.tmp"
    assert seen_links[0]["dst"] == "economics.json"
    assert seen_links[0]["src_dir_fd"] is not None
    assert seen_links[0]["src_dir_fd"] == seen_links[0]["dst_dir_fd"]
    assert seen_links[0]["follow_symlinks"] is False
    assert stat.S_IMODE(committed.stat().st_mode) == 0o600
    assert stat.S_IMODE((dest_perm / "economics.md").stat().st_mode) == 0o600
    assert not (dest_perm / ".economics.json.tmp").exists()

    # 2. write_economics direct KeyboardInterrupt after os.link committed returns committed path
    def link_then_interrupt(
        src: str,
        dst: str,
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> None:
        real_link(
            src,
            dst,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
            follow_symlinks=follow_symlinks,
        )
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr("contextra.economics.os.link", link_then_interrupt)
        res_post = write_economics(art, tmp_path / "py_post_int")
    assert res_post == tmp_path / "py_post_int" / "economics.json"
    assert res_post.is_file()

    # 3. Precommit KeyboardInterrupt caught cleanly as KeyboardInterrupt by write_economics caller
    def link_pre_interrupt(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    dest_pre = tmp_path / "py_pre_int"
    with monkeypatch.context() as m:
        m.setattr("contextra.economics.os.link", link_pre_interrupt)
        with pytest.raises(KeyboardInterrupt):
            write_economics(art, dest_pre)
    assert not (dest_pre / "economics.json").exists()
    assert not (dest_pre / ".economics.json.tmp").exists()

    # 4. Replaced foreign temp file must NEVER be unlinked by _finish_publication
    dest_foreign_tmp = tmp_path / "foreign_tmp"

    def swap_foreign_tmp(
        src: str,
        dst: str,
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> None:
        foreign_src = tmp_path / "foreign_src"
        foreign_src.write_text("FOREIGN_TMP", encoding="utf-8")
        foreign_src.replace(dest_foreign_tmp / ".economics.json.tmp")
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr("contextra.economics.os.link", swap_foreign_tmp)
        with pytest.raises(_PublicationCancelled):
            write_economics(art, dest_foreign_tmp)
    assert (dest_foreign_tmp / ".economics.json.tmp").read_text(encoding="utf-8") == "FOREIGN_TMP"

    # 5. Postcommit interrupt inside _finish_publication preserves committed output
    real_finish = econ_mod._finish_publication

    def finish_then_interrupt(
        directory: int, staged: tuple[int, int] | None, committed: bool
    ) -> None:
        real_finish(directory, staged, committed)
        raise KeyboardInterrupt

    dest_finish_int = tmp_path / "post_finish_int"
    with monkeypatch.context() as m:
        m.setattr("contextra.economics._finish_publication", finish_then_interrupt)
        assert write_economics(art, dest_finish_int) == dest_finish_int / "economics.json"
    assert (dest_finish_int / "economics.json").is_file()

    # 6. Unexpected AssertionError is NEVER swallowed
    with pytest.raises(AssertionError):
        _publish_economics(
            art,
            tmp_path / "unexpected_bug",
            _stage_hook=lambda s: (
                (_ for _ in ()).throw(AssertionError("bug")) if s == "before-link" else None
            ),
        )
