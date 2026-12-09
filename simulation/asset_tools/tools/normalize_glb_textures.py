"""Replace embedded EXT_texture_webp images with embedded PNG images in a GLB.

Isaac Sim 4.5 imports the geometry from these GLBs but can omit texture links
that use EXT_texture_webp.  This preparation tool preserves all geometry and
material assignments, appends PNG copies of the images, rewrites only the image
and texture references, and leaves the licensed source GLB unchanged.
"""

from __future__ import annotations

import argparse
import io
import json
import struct
from pathlib import Path

from PIL import Image


JSON_CHUNK = 0x4E4F534A
BIN_CHUNK = 0x004E4942


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Original GLB")
    parser.add_argument("output", type=Path, help="Prepared GLB with PNG textures")
    return parser.parse_args()


def pad(data: bytes, fill: bytes) -> bytes:
    return data + fill * ((-len(data)) % 4)


def read_glb(path: Path) -> tuple[dict, bytearray]:
    data = path.read_bytes()
    magic, version, total_length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2 or total_length != len(data):
        raise ValueError(f"Not a valid GLB 2.0 file: {path}")

    offset = 12
    document = None
    binary = None
    while offset < len(data):
        length, chunk_type = struct.unpack_from("<II", data, offset)
        payload = data[offset + 8 : offset + 8 + length]
        if chunk_type == JSON_CHUNK:
            document = json.loads(payload.rstrip(b" \t\r\n\0"))
        elif chunk_type == BIN_CHUNK:
            binary = bytearray(payload)
        offset += 8 + length
    if document is None or binary is None:
        raise ValueError("GLB must contain JSON and BIN chunks")
    return document, binary


def normalize(document: dict, binary: bytearray) -> int:
    converted = 0
    buffer_views = document.setdefault("bufferViews", [])
    for image in document.get("images", []):
        if image.get("mimeType") != "image/webp" or "bufferView" not in image:
            continue
        source_view = buffer_views[image["bufferView"]]
        if source_view.get("buffer", 0) != 0:
            raise ValueError("Only the primary GLB buffer is supported")
        start = source_view.get("byteOffset", 0)
        end = start + source_view["byteLength"]
        with Image.open(io.BytesIO(bytes(binary[start:end]))) as texture:
            texture.load()
            output = io.BytesIO()
            texture.save(output, format="PNG", optimize=True)
        while len(binary) % 4:
            binary.append(0)
        png = output.getvalue()
        buffer_views.append(
            {"buffer": 0, "byteOffset": len(binary), "byteLength": len(png)}
        )
        binary.extend(png)
        image["bufferView"] = len(buffer_views) - 1
        image["mimeType"] = "image/png"
        converted += 1

    for texture in document.get("textures", []):
        extensions = texture.get("extensions", {})
        webp = extensions.pop("EXT_texture_webp", None)
        if webp is not None:
            texture["source"] = webp["source"]
        if not extensions:
            texture.pop("extensions", None)

    for key in ("extensionsUsed", "extensionsRequired"):
        if key in document:
            document[key] = [item for item in document[key] if item != "EXT_texture_webp"]
            if not document[key]:
                document.pop(key)
    document["buffers"][0]["byteLength"] = len(binary)
    return converted


def write_glb(path: Path, document: dict, binary: bytearray) -> None:
    json_data = pad(json.dumps(document, separators=(",", ":")).encode("utf-8"), b" ")
    bin_data = pad(bytes(binary), b"\0")
    total_length = 12 + 8 + len(json_data) + 8 + len(bin_data)
    header = struct.pack("<4sII", b"glTF", 2, total_length)
    json_header = struct.pack("<II", len(json_data), JSON_CHUNK)
    bin_header = struct.pack("<II", len(bin_data), BIN_CHUNK)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + json_header + json_data + bin_header + bin_data)


def main() -> None:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    document, binary = read_glb(input_path)
    converted = normalize(document, binary)
    if converted == 0:
        raise RuntimeError("No embedded WebP images were found")
    write_glb(output_path, document, binary)
    print(
        "GLB_TEXTURE_NORMALIZE_RESULT: SUCCESS "
        f"textures={converted} input={input_path} output={output_path}"
    )


if __name__ == "__main__":
    main()
