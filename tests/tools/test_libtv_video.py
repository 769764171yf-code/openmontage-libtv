from tools.base_tool import ToolStatus
from tools.video.libtv_video import LibTVVideo


def test_libtv_status_unavailable_when_cli_missing(monkeypatch):
    monkeypatch.setattr("tools.video.libtv_video.shutil.which", lambda _cmd: None)

    assert LibTVVideo().get_status() == ToolStatus.UNAVAILABLE


def test_libtv_dry_run_uses_text_to_video_by_default(monkeypatch):
    monkeypatch.setattr("tools.video.libtv_video.shutil.which", lambda _cmd: "libtv")

    result = LibTVVideo().dry_run({"prompt": "A calm cinematic sunrise"})

    assert result["status"] == "available"
    assert result["libtv_plan"]["mode_type"] == "text2video"
    assert result["libtv_plan"]["model"] == "Seedance 2.0 VIP"


def test_libtv_dry_run_uses_single_image_mode_for_one_image(monkeypatch):
    monkeypatch.setattr("tools.video.libtv_video.shutil.which", lambda _cmd: "libtv")

    result = LibTVVideo().dry_run(
        {
            "prompt": "Animate this product photo",
            "operation": "image_to_video",
            "reference_image_path": "refs/product.png",
        }
    )

    assert result["libtv_plan"]["mode_type"] == "singleImage2video"
    assert result["libtv_plan"]["reference_paths"] == [("image", "refs/product.png")]


def test_libtv_dry_run_uses_mixed_mode_for_multiple_references(monkeypatch):
    monkeypatch.setattr("tools.video.libtv_video.shutil.which", lambda _cmd: "libtv")

    result = LibTVVideo().dry_run(
        {
            "prompt": "Use the character and motion references",
            "reference_image_paths": ["refs/character.png"],
            "reference_video_paths": ["refs/motion.mp4"],
        }
    )

    assert result["libtv_plan"]["mode_type"] == "mixed2video"
    assert result["libtv_plan"]["reference_paths"] == [
        ("image", "refs/character.png"),
        ("video", "refs/motion.mp4"),
    ]
