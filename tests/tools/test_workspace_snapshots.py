from __future__ import annotations

import os
from pathlib import Path

import pytest

from tools.workspace_snapshots import (
    DEFAULT_EXCLUDE_DIRS,
    WorkspaceSnapshotConflict,
    WorkspaceSnapshotError,
    WorkspaceSnapshotPolicy,
    capture_workspace_snapshot,
    list_workspace_snapshots,
    materialize_workspace_snapshot,
)


@pytest.fixture
def snapshot_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    hermes_home = tmp_path / "hermes-home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    policy = WorkspaceSnapshotPolicy(
        enabled=True,
        keep_snapshots=3,
        timeout_seconds=30,
    )
    return hermes_home, workspace, policy


def _capture(workspace: Path, policy: WorkspaceSnapshotPolicy, task: str):
    return capture_workspace_snapshot(
        workspace_root=str(workspace),
        project="reg-watch",
        session_id="session-1",
        task_id=task,
        policy=policy,
    )


def test_incremental_snapshot_preserves_deleted_and_changed_files(snapshot_env):
    _home, workspace, policy = snapshot_env
    unchanged = workspace / "unchanged.txt"
    removed = workspace / "removed.txt"
    changed = workspace / "changed.txt"
    unchanged.write_text("same\n", encoding="utf-8")
    removed.write_text("recover me\n", encoding="utf-8")
    changed.write_text("before\n", encoding="utf-8")

    first = _capture(workspace, policy, "turn-1")
    assert first is not None
    removed.unlink()
    changed.write_text("after\n", encoding="utf-8")
    second = _capture(workspace, policy, "turn-2")
    assert second is not None

    first_payload = Path(first.path) / "payload"
    second_payload = Path(second.path) / "payload"
    assert (first_payload / "removed.txt").read_text(encoding="utf-8") == "recover me\n"
    assert (first_payload / "changed.txt").read_text(encoding="utf-8") == "before\n"
    assert not (second_payload / "removed.txt").exists()
    assert (second_payload / "changed.txt").read_text(encoding="utf-8") == "after\n"
    assert os.stat(first_payload / "unchanged.txt").st_ino == os.stat(
        second_payload / "unchanged.txt"
    ).st_ino


def test_materialize_restores_to_new_destination_and_refuses_overwrite(snapshot_env):
    _home, workspace, policy = snapshot_env
    (workspace / "evidence.json").write_text('{"done": false}\n', encoding="utf-8")
    snapshot = _capture(workspace, policy, "turn-1")
    assert snapshot is not None

    destination = workspace.parent / "recovered"
    result = materialize_workspace_snapshot(
        snapshot.snapshot_id,
        project="reg-watch",
        destination=str(destination),
        timeout_seconds=30,
    )
    assert result == str(destination)
    assert (destination / "evidence.json").read_text(encoding="utf-8") == '{"done": false}\n'
    with pytest.raises(WorkspaceSnapshotConflict, match="occupied"):
        materialize_workspace_snapshot(
            snapshot.snapshot_id,
            project="reg-watch",
            destination=str(destination),
        )


def test_retention_keeps_only_the_newest_complete_snapshots(snapshot_env):
    _home, workspace, _policy = snapshot_env
    policy = WorkspaceSnapshotPolicy(enabled=True, keep_snapshots=2, timeout_seconds=30)
    for index in range(3):
        (workspace / "value.txt").write_text(str(index), encoding="utf-8")
        _capture(workspace, policy, f"turn-{index}")

    snapshots = list_workspace_snapshots("reg-watch")
    assert len(snapshots) == 2
    assert snapshots[0]["task_id"] == "turn-2"
    assert snapshots[1]["task_id"] == "turn-1"


def test_snapshot_failure_is_explicit_and_leaves_no_partial(snapshot_env, monkeypatch):
    home, workspace, policy = snapshot_env
    (workspace / "file.txt").write_text("data", encoding="utf-8")
    monkeypatch.setattr("tools.workspace_snapshots.shutil.which", lambda _name: None)

    with pytest.raises(WorkspaceSnapshotError, match="rsync is required"):
        _capture(workspace, policy, "turn-1")

    store = home / "workspace-snapshots"
    pending = (
        [path for path in store.rglob("*") if path.name.endswith(".pending")]
        if store.exists()
        else []
    )
    assert pending == []


def test_scratch_workspaces_are_never_snapshotted(snapshot_env):
    hermes_home, _workspace, policy = snapshot_env
    scratch = hermes_home / "scratch" / "general"
    scratch.mkdir(parents=True)
    (scratch / "note.txt").write_text("nothing here predates the conversation", encoding="utf-8")

    assert (
        capture_workspace_snapshot(
            workspace_root=str(scratch),
            project="general",
            session_id="session-1",
            task_id="task-1",
            policy=policy,
        )
        is None
    )
    assert not (hermes_home / "workspace-snapshots").exists()


def test_disabled_policy_has_no_filesystem_effect(snapshot_env):
    home, workspace, _policy = snapshot_env
    assert capture_workspace_snapshot(
        workspace_root=str(workspace),
        project="reg-watch",
        session_id="session-1",
        task_id="turn-1",
        policy=WorkspaceSnapshotPolicy(enabled=False),
    ) is None
    assert not (home / "workspace-snapshots").exists()


def test_vanished_source_files_are_a_warning_not_a_failure(
    snapshot_env, monkeypatch
):
    """rsync exit 24 (files vanished mid-transfer) must not abort the turn.

    Workspaces legitimately contain transient files (run media, temp dirs)
    that can disappear between rsync's directory scan and the copy. The
    snapshot is still a valid recovery point for everything that existed.
    """
    import subprocess as _subprocess

    home, workspace, policy = snapshot_env
    (workspace / "file.txt").write_text("data", encoding="utf-8")

    real_run = _subprocess.run
    from types import SimpleNamespace

    def fake_run(command, **kwargs):
        assert command[0].endswith("rsync") or "rsync" in command[0]
        return real_run(command, **kwargs)

    def fake_rsync(command, **kwargs):
        # Simulate exit 24: some files vanished before transfer.
        return SimpleNamespace(returncode=24, stderr="", stdout="")

    monkeypatch.setattr(
        "tools.workspace_snapshots.shutil.which", lambda _name: "/usr/bin/rsync"
    )
    monkeypatch.setattr(
        "tools.workspace_snapshots.subprocess.run", fake_rsync
    )

    snapshot = _capture(workspace, policy, "turn-vanished")
    assert snapshot is not None, "exit 24 must not fail the snapshot"

    # The manifest must exist and the snapshot dir must be complete (not
    # left pending) — the recovery point is usable.
    record = Path(snapshot.path)
    assert record.is_dir()
    assert (record / "manifest.json").is_file()


def test_a_workspace_containing_the_snapshot_store_is_skipped_not_failed(snapshot_env, tmp_path):
    # Hermes Chat's command-center project is the home directory, which holds
    # HERMES_HOME and so the snapshot store; every Codex turn there used to fail.
    hermes_home, _workspace, policy = snapshot_env
    home_like = tmp_path
    (home_like / "notes.txt").write_text("a file in the home directory", encoding="utf-8")

    assert (
        capture_workspace_snapshot(
            workspace_root=str(home_like),
            project="command-center",
            session_id="session-1",
            task_id="task-1",
            policy=policy,
        )
        is None
    )
    assert not (hermes_home / "workspace-snapshots").exists()


def test_scratch_and_build_directories_are_skipped_but_source_is_kept(snapshot_env):
    _home, workspace, policy = snapshot_env
    for rel in (
        ".codex-worktrees/feature/app.py",
        ".worktrees/fix/app.py",
        ".cache/local-ci/out.log",
        "node_modules/pkg/index.js",
        "apps/web/node_modules/pkg/index.js",
        "apps/web/.next/server/page.js",
        "apps/web/src/page.tsx",
        "src/.cache",  # a FILE that shares an excluded name stays protected
        "src/node_modules.md",
    ):
        path = workspace / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rel + "\n", encoding="utf-8")

    record = _capture(workspace, policy, "turn-1")
    assert record is not None
    payload = Path(record.path) / "payload"

    for kept in ("apps/web/src/page.tsx", "src/.cache", "src/node_modules.md"):
        assert (payload / kept).read_text(encoding="utf-8") == kept + "\n"
    for skipped in (
        ".codex-worktrees",
        ".worktrees",
        ".cache",
        "node_modules",
        "apps/web/node_modules",
        "apps/web/.next",
    ):
        assert not (payload / skipped).exists(), skipped


def test_exclude_dirs_config_accepts_plain_names_and_rejects_paths():
    assert (
        WorkspaceSnapshotPolicy.from_config({"enabled": True}).exclude_dirs
        == DEFAULT_EXCLUDE_DIRS
    )
    assert WorkspaceSnapshotPolicy.from_config(
        {"enabled": True, "exclude_dirs": ["dist", ".turbo"]}
    ).exclude_dirs == ("dist", ".turbo")
    assert WorkspaceSnapshotPolicy.from_config(
        {"enabled": True, "exclude_dirs": []}
    ).exclude_dirs == ()
    for bad in (["../src"], ["a/b"], [".."], [3], "node_modules"):
        assert (
            WorkspaceSnapshotPolicy.from_config(
                {"enabled": True, "exclude_dirs": bad}
            ).exclude_dirs
            == DEFAULT_EXCLUDE_DIRS
        ), bad


def test_pruning_does_not_make_the_turn_wait_for_deletion(snapshot_env, monkeypatch):
    import threading
    import time as _time

    import tools.workspace_snapshots as snapshots_module

    _home, workspace, _policy = snapshot_env
    policy = WorkspaceSnapshotPolicy(enabled=True, keep_snapshots=1, timeout_seconds=30)
    (workspace / "value.txt").write_text("0", encoding="utf-8")
    first = _capture(workspace, policy, "turn-0")
    assert first is not None

    release = threading.Event()
    real_rmtree = snapshots_module.shutil.rmtree

    def slow_rmtree(path, *args, **kwargs):
        release.wait(5)
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(snapshots_module.shutil, "rmtree", slow_rmtree)
    (workspace / "value.txt").write_text("1", encoding="utf-8")
    started = _time.monotonic()
    second = _capture(workspace, policy, "turn-1")
    assert _time.monotonic() - started < 2  # deletion is blocked, capture is not
    assert second is not None
    assert [s["task_id"] for s in list_workspace_snapshots("reg-watch")] == ["turn-1"]
    assert not Path(first.path).exists()  # retired out of recovery immediately

    release.set()
    store = Path(second.path).parent
    for _ in range(100):
        if not any(p.name.endswith(".expired") for p in store.iterdir()):
            break
        _time.sleep(0.05)
    assert not any(p.name.endswith(".expired") for p in store.iterdir())


def test_leftover_expired_snapshots_are_swept_by_the_next_prune(snapshot_env):
    import time as _time

    _home, workspace, _policy = snapshot_env
    policy = WorkspaceSnapshotPolicy(enabled=True, keep_snapshots=3, timeout_seconds=30)
    (workspace / "value.txt").write_text("0", encoding="utf-8")
    first = _capture(workspace, policy, "turn-0")
    store = Path(first.path).parent
    leftover = store / ".20000101T000000.000000Z-dead.expired"
    (leftover / "payload").mkdir(parents=True)
    pending = store / ".20000101T000000.000000Z-live.pending"
    pending.mkdir()
    _capture(workspace, policy, "turn-1")
    for _ in range(100):
        if not leftover.exists():
            break
        _time.sleep(0.05)
    assert not leftover.exists()
    assert pending.exists()  # an in-progress capture is never swept
