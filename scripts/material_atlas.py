"""Share one RTX colour texture across the room and garment render products."""

from pathlib import Path

from PIL import Image

TEXTURES = Path(__file__).resolve().parents[1] / "assets" / "textures"
# Origin at lower left in USD. Leave a gutter for bilinear filtering.
TILES = {"Oak": (0, 0), "Cotton": (0, 1), "Sky": (1, 1)}
SOURCES = {"Oak": "Oak.jpg", "Sky": "Daylight.jpg", "Cotton": "Cotton.png"}


def atlas_uv(name, u, v):
    i, j = TILES[name]
    return (i * 1024 + 8 + 1008 * u) / 2048, (j * 1024 + 8 + 1008 * v) / 2048


def bake_atlas():
    # Both builders update their individual source tiles. On a clean bootstrap
    # the second builder has all three and publishes the shared atlas.
    if not all((TEXTURES / file).is_file() for file in SOURCES.values()):
        return
    atlas = Image.new("RGB", (2048, 2048), (178, 175, 163))
    for name, file in SOURCES.items():
        i, j = TILES[name]
        with Image.open(TEXTURES / file) as image:
            tile = image.convert("RGB").resize((1008, 1008), Image.Resampling.LANCZOS)
        x, y = i * 1024, (1 - j) * 1024
        atlas.paste(tile.resize((1024, 1024)), (x, y))
        atlas.paste(tile, (x + 8, y + 8))
    atlas.save(TEXTURES / "StudioAtlas.png", compress_level=3)


def prepare_textures():
    """Recreate omitted textures on first launch or when the source tiles change."""
    if not (TEXTURES / SOURCES["Cotton"]).is_file():
        if __package__:
            from .cloth_builder import cotton_texture
        else:
            from cloth_builder import cotton_texture
        cotton_texture()
    atlas = TEXTURES / "StudioAtlas.png"
    newest = max((TEXTURES / tile).stat().st_mtime_ns for tile in SOURCES.values())
    if not atlas.is_file() or atlas.stat().st_mtime_ns < newest:
        bake_atlas()


if __name__ == "__main__":
    prepare_textures()
