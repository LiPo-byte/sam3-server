"""Call the Hi-SAM API and write an SVG overlay for visual check (stdlib only).

Strokes are filled blue; points that hit a stroke are green, misses are red.

Usage:
    python request.py image.png 120,45 300,80 [--url http://<host>:32103] [--tolerance 2] [--patch-mode] [--out result.svg]
"""
import argparse
import base64
import json
import mimetypes
import urllib.request


def parse_point(text: str) -> list[float]:
    x, y = text.split(",")
    return [float(x), float(y)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("points", nargs="*", type=parse_point, help="x,y in image pixels")
    parser.add_argument("--url", default="http://localhost:32103")
    parser.add_argument("--tolerance", type=float, default=2)
    parser.add_argument("--patch-mode", action="store_true")
    parser.add_argument("--out", default="result.svg")
    args = parser.parse_args()

    with open(args.image, "rb") as f:
        image_bytes = f.read()

    payload = json.dumps({
        "image": base64.b64encode(image_bytes).decode(),
        "points": args.points,
        "tolerance": args.tolerance,
        "patch_mode": args.patch_mode,
    }).encode()
    req = urllib.request.Request(f"{args.url}/stroke_hit", data=payload,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read())

    print(f"{data['width']}x{data['height']}  {data['elapsed_ms']}ms  cached={data['cached']}  "
          f"path_len={len(data['path'])}")
    for (x, y), hit in zip(args.points, data["hits"]):
        print(f"  ({x:g}, {y:g}) -> {'HIT' if hit else 'miss'}")

    mime = mimetypes.guess_type(args.image)[0] or "image/png"
    href = f"data:{mime};base64,{base64.b64encode(image_bytes).decode()}"
    radius = max(4, round(max(data["width"], data["height"]) / 200))
    dots = "\n".join(
        f'  <circle cx="{x}" cy="{y}" r="{radius}" fill="{"#3cb44b" if hit else "#e6194b"}" '
        f'stroke="#fff" stroke-width="1"/>'
        for (x, y), hit in zip(args.points, data["hits"])
    )
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{data["width"]}" height="{data["height"]}" '
        f'viewBox="0 0 {data["width"]} {data["height"]}">\n'
        f'  <image href="{href}" width="{data["width"]}" height="{data["height"]}"/>\n'
        f'  <path d="{data["path"]}" fill="#4363d8" fill-opacity="0.5" fill-rule="evenodd"/>\n'
        f'{dots}\n</svg>\n'
    )
    with open(args.out, "w") as f:
        f.write(svg)
    print(f"overlay written to {args.out}")


if __name__ == "__main__":
    main()
