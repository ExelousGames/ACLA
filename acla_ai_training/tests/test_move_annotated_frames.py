from __future__ import annotations

import json
import sys

import pytest

from scripts import prepare_position_dataset as script


@pytest.fixture
def downloads(tmp_path, monkeypatch):
    root = tmp_path / "session_downloads" / "session_downloaded_by_prepare_position_dataset"
    monkeypatch.setattr(script, "SESSION_DOWNLOAD_DIR", root)
    return root


def annotated_frame(folder, *, position=True, name="frame_000001.jpg"):
    folder.mkdir(parents=True, exist_ok=True)
    image = folder / name
    image.write_bytes(b"frame image")
    annotation = image.with_suffix(".json")
    annotation.write_text(json.dumps({"imagePath": image.name, "shapes": []}))
    files = [image, annotation]
    if position:
        sidecar = image.with_suffix(".position.json")
        sidecar.write_text(json.dumps({"image": image.name, "target": [[1, 2, 3], [4, 5, 6]]}))
        files.append(sidecar)
    return files


def test_copies_only_annotated_frames_preserving_sessions_videos_and_position_files(downloads):
    originals = {}
    for session, video, position in [("a", 0, True), ("a", 1, False), ("b", 0, True)]:
        folder = downloads / (session * 24) / "frames" / f"video_{video:03d}"
        originals.update({path: path.read_bytes() for path in annotated_frame(folder, position=position)})
    remaining = {
        folder / "frame_000002.jpg": b"unannotated image",
        folder / "frame_000002.position.json": b'{"image": "frame_000002.jpg"}',
        folder.parent / "manifest.json": b'{"session": {}}',
        folder.parent.parent / "telemetry.json": b"[]",
        folder.parent.parent / "video_000.mp4": b"video",
    }
    for path, data in remaining.items():
        path.write_bytes(data)

    result = script.move_annotated_frames()

    destination = downloads.parent / "session image segmentation samples"
    assert result == {
        "frames": 3, "sessions": [{"id": "a" * 24, "frames": 2}, {"id": "b" * 24, "frames": 1}],
        "directory": str(destination), "overwritten_frames": 0,
    }
    for source, data in originals.items():
        target = destination / source.relative_to(downloads)
        assert target.read_bytes() == data
        assert source.read_bytes() == data
    assert {path: path.read_bytes() for path in remaining} == remaining
    result = script.move_annotated_frames()
    assert result["frames"] == result["overwritten_frames"] == 3
    assert len(list(destination.rglob("*.jpg"))) == 3


@pytest.mark.parametrize("suffix", [".jpg", ".json", ".position.json"])
def test_destination_conflicts_overwrite_matching_files_in_place(downloads, suffix):
    originals = {}
    for session in ("a", "b"):
        folder = downloads / (session * 24) / "frames/video_000"
        originals.update({path: path.read_bytes() for path in annotated_frame(folder)})
    destination = downloads.parent / "session image segmentation samples"
    conflict = destination / ("b" * 24) / "frames/video_000" / f"frame_000001{suffix}"
    conflict.parent.mkdir(parents=True)
    conflict.write_bytes(b"existing sample")

    result = script.move_annotated_frames()

    assert result["frames"] == 2
    assert result["overwritten_frames"] == 1
    assert {path: path.read_bytes() for path in originals} == originals
    assert not conflict.parent.with_name("video_000_1").exists()
    for source, data in originals.items():
        target = destination / source.relative_to(downloads)
        assert target.read_bytes() == data


def test_rerun_updates_annotations_and_adds_new_frames_to_the_same_folder(downloads):
    folder = downloads / ("a" * 24) / "frames/video_000"
    files = annotated_frame(folder)
    script.move_annotated_frames()
    files[1].write_text(json.dumps({"imagePath": files[0].name, "shapes": [{"label": "road"}]}))
    files += annotated_frame(folder, name="frame_000002.jpg")
    destination = downloads.parent / "session image segmentation samples"
    video = destination / folder.relative_to(downloads)
    previous = video.with_name("video_000_1")
    previous.mkdir()
    (previous / files[1].name).write_bytes(b"previous annotation")
    (video / "other.jpg").write_bytes(b"unrelated")

    result = script.move_annotated_frames()

    assert result["frames"] == 2
    assert result["overwritten_frames"] == 1
    assert set(video.parent.iterdir()) == {video, previous}
    for source in files:
        assert (video / source.name).read_bytes() == source.read_bytes()
    assert (previous / files[1].name).read_bytes() == b"previous annotation"
    assert (video / "other.jpg").read_bytes() == b"unrelated"


@pytest.mark.parametrize("subfolder", ["", "frames/video_000"])
def test_overwrite_does_not_follow_linked_sample_folders(downloads, subfolder):
    image, *_ = annotated_frame(downloads / ("a" * 24) / "frames/video_000")
    destination = downloads.parent / "session image segmentation samples"
    other = destination / ("b" * 24)
    existing = other / "frames/video_000" / image.name
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"another session")
    link = destination / ("a" * 24) / subfolder
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(other / subfolder, target_is_directory=True)

    with pytest.raises(ValueError, match="symlink"):
        script.move_annotated_frames()

    assert existing.read_bytes() == b"another session"


@pytest.mark.parametrize("invalid", ["missing", "outside", "absolute", "mismatch", "shapes", "json"])
def test_invalid_annotations_leave_all_source_files_in_place(downloads, invalid):
    annotated_frame(downloads / ("a" * 24) / "frames/video_000")
    image, annotation, _ = annotated_frame(downloads / ("b" * 24) / "frames/video_000")
    data = json.loads(annotation.read_text())
    if invalid == "missing":
        image.unlink()
    elif invalid == "outside":
        data["imagePath"] = "../frame_000001.jpg"
    elif invalid == "absolute":
        data["imagePath"] = str(image)
    elif invalid == "mismatch":
        data["imagePath"] = "frame_000002.jpg"
    elif invalid == "shapes":
        data["shapes"] = None
    annotation.write_text("{" if invalid == "json" else json.dumps(data))
    originals = {path: path.read_bytes() for path in downloads.rglob("*") if path.is_file()}

    with pytest.raises((ValueError, FileNotFoundError)):
        script.move_annotated_frames()

    assert {path: path.read_bytes() for path in downloads.rglob("*") if path.is_file()} == originals
    assert not (downloads.parent / "session image segmentation samples").exists()


@pytest.mark.parametrize("overwrite", [False, True])
def test_failed_copy_removes_partial_output_and_keeps_originals(downloads, monkeypatch, overwrite):
    files = annotated_frame(downloads / ("a" * 24) / "frames/video_000")
    if overwrite:
        script.move_annotated_frames()
        files[0].write_bytes(b"updated image")
    existing = {path: path.read_bytes() for path in downloads.parent.rglob("*") if path.is_file()}
    copy = script.shutil.copy2

    def fail_position_copy(source, target):
        if source == files[2]:
            target.write_bytes(b"partial copy")
            raise OSError("Cannot copy position file")
        return copy(source, target)

    monkeypatch.setattr(script.shutil, "copy2", fail_position_copy)
    with pytest.raises(OSError, match="Cannot copy position file"):
        script.move_annotated_frames()

    assert {path: path.read_bytes() for path in downloads.parent.rglob("*") if path.is_file()} == existing


def test_failed_replacement_restores_existing_files_and_removes_new_files(downloads):
    image, annotation, position = annotated_frame(downloads / ("a" * 24) / "frames/video_000")
    video = downloads.parent / "session image segmentation samples" / image.parent.relative_to(downloads)
    (video / position.name).mkdir(parents=True)
    (video / image.name).write_bytes(b"previous image")

    with pytest.raises(OSError):
        script.move_annotated_frames()

    assert (video / image.name).read_bytes() == b"previous image"
    assert not (video / annotation.name).exists()
    assert (video / position.name).is_dir()


@pytest.mark.parametrize("choice", ["2", "Copy annotated images"])
def test_menu_copies_without_backend_or_download_prompts(downloads, monkeypatch, capsys, choice):
    files = annotated_frame(downloads / ("a" * 24) / "frames/video_000")
    monkeypatch.setitem(sys.modules, "training.integrations.backend", None)
    answers = iter([choice])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))

    assert script.main([]) == 0

    output = capsys.readouterr().out
    assert '"frames": 1' in output
    assert "session image segmentation samples" in output
    assert all(path.exists() for path in files)
    assert "Download sessions" in output
    assert "Copy annotated images" in output


def test_empty_downloads_need_no_backend_and_create_no_output(downloads, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "training.integrations.backend", None)
    monkeypatch.setattr("builtins.input", lambda _: "2")
    assert script.main([]) == 0
    assert '"frames": 0' in capsys.readouterr().out
    assert not downloads.exists()


def test_main_menu_exit_needs_no_backend(downloads, monkeypatch):
    monkeypatch.setitem(sys.modules, "training.integrations.backend", None)
    monkeypatch.setattr("builtins.input", lambda _: "3")
    assert script.main([]) == 0
    assert not downloads.exists()


@pytest.mark.parametrize("options", [
    ["--sessions", "a" * 24], ["--fps", "2"], ["--max-delta-ms", "100"],
    ["--video-offset", f"{'a' * 24}=0"], ["--move-annotated"], ["--help"],
])
def test_cli_options_are_rejected_before_touching_files(downloads, options, capsys):
    assert script.main(options) == 2
    assert "Run without command-line options" in capsys.readouterr().err
    assert not downloads.exists()
