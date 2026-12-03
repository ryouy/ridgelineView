from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from mountview.rendering import labeled


def test_japanese_font_is_found_and_draws_real_glyphs():
    name = labeled.ensure_japanese_font(verbose=False)
    assert name is not None
    path = labeled.japanese_font_path()
    assert path and Path(path).exists()
    # render two different CJK strings: if the glyphs were missing (tofu boxes) both would look identical
    def render(t):
        im = Image.new("L", (160, 40), 0); ImageDraw.Draw(im).text((4, 4), t, font=ImageFont.truetype(path, 24), fill=255); return im.tobytes()
    assert render("磐梯山") != render("猪苗代")


def test_font_download_falls_back_to_cache_and_survives_network_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(labeled, "_font_cache_file", lambda: tmp_path / "f.otf")
    import urllib.request
    def boom(*a, **k): raise OSError("offline")
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    assert labeled._download_font(verbose=False) is None               # no crash without network
    (tmp_path / "f.otf").write_bytes(b"x" * 1_500_000)
    assert labeled._download_font(verbose=False) == tmp_path / "f.otf"  # a cached file is reused without any request
