"""Call the BiRefNet API and write foreground / background PNGs (stdlib only).

Usage:
    python request.py image.png [--url http://localhost:32101] [--out result]
"""
import argparse
import base64
import json
import urllib.request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--url", default="http://localhost:32101")
    parser.add_argument("--out", default="result")
    args = parser.parse_args()

    with open(args.image, "rb") as f:
        payload = json.dumps({"image": base64.b64encode(f.read()).decode()}).encode()

    req = urllib.request.Request(
        f"{args.url.rstrip('/')}/matting",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read())

    print(f"{data['width']}x{data['height']}  {data['elapsed_ms']}ms")
    for name in ("foreground", "background"):
        path = f"{args.out}_{name}.png"
        with open(path, "wb") as f:
            f.write(base64.b64decode(data[name]))
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
