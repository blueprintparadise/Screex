from screex.cli import analyze
from screex.core.manifest import Manifest


def test_cli_rejects_invalid_numeric_flags(capsys):
    import pytest

    from screex.cli import main

    with pytest.raises(SystemExit):
        main(["index", "clip.mp4", "--fps", "0"])
    err = capsys.readouterr().err
    assert "fps must be greater than 0" in err


def test_capture_rejects_multiple_sources():
    import pytest

    from screex.cli import main

    with pytest.raises(SystemExit):
        main(["capture", "--screen", "--webcam"])


def test_capture_screen_passes_controls(monkeypatch, capsys):
    from screex.cli import main
    from screex.core import source

    calls = []
    monkeypatch.setattr(
        source,
        "capture_screen",
        lambda out, seconds, fps=10.0, monitor=1: calls.append(
            (out, seconds, fps, monitor)
        ) or out,
    )

    main(["capture", "--screen", "--seconds", "2.5", "--fps", "12", "--monitor", "2",
          "--out", "screen.mp4"])

    assert calls == [("screen.mp4", 2.5, 12.0, 2)]
    assert "captured: screen.mp4" in capsys.readouterr().out


def test_capture_reports_failure(monkeypatch, capsys):
    import pytest

    from screex.cli import main
    from screex.core import source

    def fail_capture(*args, **kwargs):
        raise RuntimeError("cannot open capture output: capture.mp4")

    monkeypatch.setattr(source, "capture_webcam", fail_capture)
    with pytest.raises(SystemExit) as exc:
        main(["capture", "--webcam"])

    captured = capsys.readouterr()
    assert exc.value.code == 2
    assert "cannot open capture output: capture.mp4" in captured.err
    assert captured.out == ""


def test_capture_webcam_passes_controls_by_default(monkeypatch):
    from screex.cli import main
    from screex.core import source

    calls = []
    monkeypatch.setattr(
        source,
        "capture_webcam",
        lambda out, seconds, fps=15.0, device=0: calls.append(
            (out, seconds, fps, device)
        ) or out,
    )

    main(["capture", "--seconds", "1", "--device", "3", "--out", "cam.mp4"])

    assert calls == [("cam.mp4", 1.0, 15.0, 3)]


def test_clean_frames_dir_refuses_user_files(tmp_path):
    import pytest

    from screex.cli import _clean_frames_dir

    frames = tmp_path / "frames"
    frames.mkdir()
    (frames / "notes.txt").write_text("user file", encoding="utf-8")

    with pytest.raises(RuntimeError, match="non-Screex files"):
        _clean_frames_dir(frames)
    assert (frames / "notes.txt").exists()


def test_clean_frames_dir_removes_legacy_generated_files(tmp_path):
    from screex.cli import _clean_frames_dir

    frames = tmp_path / "frames"
    frames.mkdir()
    (frames / "00000.png").write_bytes(b"x")
    (frames / "00000_thumb.jpg").write_bytes(b"x")
    (frames / "00000.txt").write_text("ascii", encoding="utf-8")

    _clean_frames_dir(frames)

    assert list(p.name for p in frames.iterdir()) == [".screex-generated"]


def test_analyze_exports_fractional_sampling_times(moving_square_video, tmp_path):
    from screex.cli import main

    out = tmp_path / "sampled"
    main(["analyze", str(moving_square_video), "--fps", "6", "--max-frames", "4",
          "--out", str(out)])
    manifest = Manifest.load(out / "manifest.json")
    assert manifest.sampled_fps == 6
    assert [f.t for f in manifest.frames] == [0.0, 0.133, 0.333, 0.533]


def test_analyze_produces_manifest_and_files(moving_square_video, tmp_path):
    out = tmp_path / "work"
    manifest_path = analyze(
        str(moving_square_video), fps=5.0, cols=40,
        sensitivity=0.01, edge=False, out=str(out),
    )
    assert manifest_path.exists()

    m = Manifest.load(manifest_path)
    assert m.video == moving_square_video.name
    assert len(m.frames) >= 1
    # the moving square creates motion -> at least one event
    assert len(m.events) >= 1

    # every referenced artifact exists on disk
    for fr in m.frames:
        assert (out / fr.png).exists()
        assert (out / fr.ascii).exists()
    # first frame has zero motion score by construction
    assert m.frames[0].score == 0.0


def test_analyze_events_have_type(moving_square_video, tmp_path):
    out = tmp_path / "work_typed"
    manifest_path = analyze(
        str(moving_square_video), fps=5.0, cols=40,
        sensitivity=0.01, edge=False, out=str(out),
    )
    m = Manifest.load(manifest_path)
    assert len(m.events) >= 1
    for e in m.events:
        assert e.type in {"cut", "motion"}
        assert 0.0 <= e.confidence <= 1.0


def test_index_builds_states_with_ocr(screencast_video, tmp_path):
    from screex.cli import index
    from screex.core.index import ScreenIndex

    out = tmp_path / "work_index"
    index_path = index(str(screencast_video), fps=4.0, change_threshold=0.03, out=str(out))
    assert index_path.exists()

    si = ScreenIndex.load(index_path)
    assert si.video == screencast_video.name
    assert len(si.states) >= 2

    for s in si.states:
        assert (out / s.thumbnail).exists()
        assert (out / s.keyframe).exists()

    all_text = " ".join(" ".join(s.ocr_text) for s in si.states).lower()
    assert any(word in all_text for word in ("settings", "save", "open", "changes"))
    # a later state registers newly-appeared text
    assert any(s.text_added for s in si.states[1:])
    # schema version is written
    assert si.schema_version >= 1


def test_index_keyframe_budget_scores_salience_and_curates(screencast_video, tmp_path):
    from screex.cli import index
    from screex.core.index import ScreenIndex

    out = tmp_path / "work_curated"
    index_path = index(str(screencast_video), fps=4.0, change_threshold=0.03,
                       out=str(out), audio=False, keyframe_budget=2)
    si = ScreenIndex.load(index_path)
    assert len(si.states) >= 2
    # salience was computed and persisted (a changed state should outscore a flat one).
    assert any(s.salience > 0 for s in si.states)
    curated = si.compact_dict(keyframe_budget=2)["curated_keyframes"]
    assert 1 <= len(curated) <= 2
    assert all((out / c["keyframe"]).exists() for c in curated)


def test_fast_index_keeps_textless_motion_states(screencast_video, tmp_path, monkeypatch, capsys):
    from screex.cli import index
    from screex.core import ocr
    from screex.core.index import ScreenIndex

    monkeypatch.setattr(ocr, "extract_text", lambda *args, **kwargs: [])
    path = index(screencast_video, fps=4, change_threshold=0.01, out=tmp_path / "fast",
                 fast=True, audio=False)
    states = ScreenIndex.load(path).states
    assert [state.ocr_text for state in states] == [[], []]
    assert states[0].t_end < states[1].t_start
    assert states[0].keyframe != states[1].keyframe
    diagnostics = capsys.readouterr().err
    assert "no on-screen text detected" in diagnostics
    assert "re-run with --fast" not in diagnostics


def test_index_merges_duplicate_text_states(dup_text_video, tmp_path):
    from screex.cli import index
    from screex.core.index import ScreenIndex

    for fast in (False, True):
        out = tmp_path / ("fast" if fast else "text")
        index_path = index(dup_text_video, fps=4.0, change_threshold=0.03, out=out,
                           fast=fast, audio=False)
        si = ScreenIndex.load(index_path)
        assert len(si.states) == 1
        assert si.states[0].ocr_text
        assert si.states[0].t_end >= si.states[0].t_start


def test_index_jpg_keyframes_and_clean_rerun(screencast_video, tmp_path):
    from screex.cli import index

    out = tmp_path / "work_jpg"
    index(str(screencast_video), fps=4.0, change_threshold=0.03, out=str(out),
          keyframe_format="jpg")
    jpgs = list((out / "frames").glob("*.jpg"))
    assert jpgs, "expected jpg keyframes"
    assert not list((out / "frames").glob("*.png"))

    # re-run must not leave stale files from the previous run behind
    index(str(screencast_video), fps=4.0, change_threshold=0.03, out=str(out),
          keyframe_format="png")
    assert not list((out / "frames").glob("*.jpg"))


def test_index_empty_video_raises(tmp_path):
    import pytest

    from screex.cli import index

    bogus = tmp_path / "empty.mp4"
    bogus.write_bytes(b"not a video")
    with pytest.raises((ValueError, FileNotFoundError)):
        index(str(bogus), out=str(tmp_path / "o"))


def test_index_with_boxes(screencast_video, tmp_path):
    from screex.cli import index
    from screex.core.index import ScreenIndex

    out = tmp_path / "work_boxes"
    index_path = index(str(screencast_video), fps=4.0, out=str(out), boxes=True, audio=False)
    si = ScreenIndex.load(index_path)
    assert any(s.boxes for s in si.states), "expected at least one state with boxes"
    for s in si.states:
        for b in s.boxes:
            assert "text" in b and "box" in b
            assert len(b["box"]) == 4


def test_index_events_populates_event(screencast_video, tmp_path):
    from screex.cli import index
    from screex.core.index import ScreenIndex
    out = tmp_path / "events_out"
    index(str(screencast_video), fps=4.0, out=str(out), quiet=True, audio=False, events=True)
    si = ScreenIndex.load(out / "index.json")
    assert si.schema_version == 2
    # At least one transition is classified (later states carry text_added -> an event).
    assert any(s.event for s in si.states[1:])
    # Boxes were computed only to classify; without --boxes they must not leak into output.
    assert all(s.boxes == [] for s in si.states)


def test_index_redacts_secret(secret_video, tmp_path):
    from screex.cli import index
    from screex.core.index import ScreenIndex

    out = tmp_path / "work_redact"
    index_path = index(str(secret_video), fps=4.0, out=str(out), redact=True, audio=False)
    si = ScreenIndex.load(index_path)
    all_text = " ".join(" ".join(s.ocr_text) for s in si.states)
    assert "rushi@acme.io" not in all_text
    assert "REDACTED" in all_text


def test_index_interactions_label(screencast_video, tmp_path):
    from screex.cli import index
    from screex.core.index import ScreenIndex

    out = tmp_path / "work_interactions"
    index_path = index(str(screencast_video), fps=4.0, out=str(out),
                       interactions=True, audio=False)
    si = ScreenIndex.load(index_path)
    # interactions are heuristic; assert the field is well-formed when present
    for s in si.states:
        for it in s.interactions:
            assert {"t", "x", "y", "label"} <= set(it.keys())


def test_transcript_cli_writes_markdown(screencast_video, tmp_path):
    from screex.cli import main

    out_md = tmp_path / "steps.md"
    main(["transcript", str(screencast_video), "--fps", "4", "-o", str(out_md)])
    text = out_md.read_text(encoding="utf-8")
    assert text.startswith("# Transcript")
    assert "State 1" in text


def test_transcript_cli_from_index_does_not_need_recording(tmp_path):
    from screex.cli import main
    from screex.core.index import ScreenIndex, ScreenState

    idx = tmp_path / "index.json"
    out_md = tmp_path / "steps.md"
    ScreenIndex(
        video="cast.mp4",
        duration=1.0,
        sampled_fps=2.0,
        states=[ScreenState(0, 0.0, 1.0, "t.png", "k.png", ocr_text=["Ready"])],
    ).save(idx)

    main(["transcript", "--from-index", str(idx), "-o", str(out_md)])

    assert "Ready" in out_md.read_text(encoding="utf-8")


def test_transcript_cli_requires_recording_without_index():
    import pytest

    from screex.cli import main

    with pytest.raises(SystemExit):
        main(["transcript"])


def test_slow_warning_logic():
    from screex.cli import _slow_warning

    assert _slow_warning(10, 2, fast=False, max_frames=None) is None      # ~20 frames: fine
    assert _slow_warning(200, 2, fast=False, max_frames=None) is not None  # ~400 frames: warn
    assert _slow_warning(200, 2, fast=True, max_frames=None) is None       # fast mode: never warn
    assert _slow_warning(200, 2, fast=False, max_frames=60) is None        # capped to 60: fine


def test_index_text_mode_catches_subtle_change(subtle_screencast_video, tmp_path):
    from screex.cli import index
    from screex.core.index import ScreenIndex

    # default = text mode -> the "Loading" -> "Ready" change becomes a 2nd state
    p_text = index(str(subtle_screencast_video), fps=4.0, out=str(tmp_path / "t"), quiet=True)
    assert len(ScreenIndex.load(p_text).states) >= 2

    # --fast = motion-only -> the subtle change is below --change-threshold -> 1 state
    p_fast = index(str(subtle_screencast_video), fps=4.0, fast=True,
                   out=str(tmp_path / "f"), quiet=True)
    assert len(ScreenIndex.load(p_fast).states) == 1


def test_index_has_text_helper():
    from screex.cli import _index_has_text
    from screex.core.index import ScreenState
    empty = ScreenState(0, 0.0, 1.0, "t.png", "k.png", ocr_text=[], text_added=[], text_removed=[])
    has = ScreenState(1, 1.0, 2.0, "t.png", "k.png", ocr_text=["Hi"], text_added=["Hi"], text_removed=[])
    assert _index_has_text([has]) is True
    assert _index_has_text([empty]) is False
    assert _index_has_text([]) is False


def test_index_skips_audio_when_unavailable(screencast_video, tmp_path, monkeypatch):
    import screex.core.audio as audio_mod
    from screex.cli import index
    from screex.core.index import ScreenIndex
    monkeypatch.setattr(audio_mod, "is_available", lambda: False)
    p = index(str(screencast_video), fps=4.0, out=str(tmp_path / "o"), quiet=True)  # audio default True
    assert ScreenIndex.load(p).narration == []


def test_index_populates_narration_when_available(screencast_video, tmp_path, monkeypatch):
    import screex.core.audio as audio_mod
    from screex.cli import index
    from screex.core.index import NarrationSegment, ScreenIndex
    monkeypatch.setattr(audio_mod, "is_available", lambda: True)
    monkeypatch.setattr(audio_mod, "transcribe",
                        lambda path, model="base": [NarrationSegment(0.0, 1.0, "hello there")])
    p = index(str(screencast_video), fps=4.0, out=str(tmp_path / "o2"), quiet=True)
    assert any(n.text == "hello there" for n in ScreenIndex.load(p).narration)


def test_index_persists_ocr_warnings(screencast_video, tmp_path, monkeypatch):
    from screex.cli import index
    from screex.core import ocr
    from screex.core.index import ScreenIndex

    def fail_text(*args, **kwargs):
        diagnostics = kwargs.get("diagnostics")
        if diagnostics is not None:
            diagnostics.append("OCR failed: RuntimeError: synthetic failure")
        return []

    monkeypatch.setattr(ocr, "extract_text", fail_text)
    p = index(str(screencast_video), fps=1.0, out=str(tmp_path / "warn"), quiet=True)
    assert "synthetic failure" in ScreenIndex.load(p).warnings[0]


def _save_index(tmp_path):
    from screex.core.index import ScreenIndex, ScreenState
    si = ScreenIndex(
        video="cast.mp4", duration=6.0, sampled_fps=2.0,
        states=[
            ScreenState(0, 0.0, 3.0, "t0.png", "k0.png", ocr_text=["Menu", "Open Settings"]),
            ScreenState(1, 3.0, 6.0, "t1.png", "k1.png", ocr_text=["Menu", "Error: bad key"],
                        event={"type": "error", "t": 3.0}),
        ],
    )
    path = tmp_path / "index.json"
    si.save(path)
    return path


def test_cli_info_json(tmp_path, capsys):
    import json

    from screex.cli import main
    main(["info", str(_save_index(tmp_path)), "--json"])
    out = json.loads(capsys.readouterr().out)
    assert out["states"] == 2
    assert out["events"] == {"error": 1}
    assert out["persistent_ui_lines"] == 1


def test_cli_search_text_and_event(tmp_path, capsys):
    from screex.cli import main
    main(["search", str(_save_index(tmp_path)), "error"])
    out = capsys.readouterr().out
    assert "state 1" in out and "Error: bad key" in out

    main(["search", str(_save_index(tmp_path)), "--event", "error", "--json"])
    import json
    hits = json.loads(capsys.readouterr().out)
    assert [h["idx"] for h in hits] == [1]


def test_cli_transcript_format_srt(tmp_path, capsys):
    from screex.cli import main
    main(["transcript", "--from-index", str(_save_index(tmp_path)), "--format", "srt"])
    out = capsys.readouterr().out
    assert "00:00:00,000 --> 00:00:03,000" in out
    assert "Open Settings" in out


def test_cli_mcp_without_extra_errors(capsys):
    import importlib.util

    import pytest

    from screex.cli import main
    if importlib.util.find_spec("mcp") is not None:
        pytest.skip("mcp installed — serve() would block")
    with pytest.raises(SystemExit):
        main(["mcp"])
    assert "screex[mcp]" in capsys.readouterr().err
