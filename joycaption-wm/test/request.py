"""Call the JoyCaption watermark API (stdlib only).

Usage:
    python request.py image.png [--url http://localhost:32104] [--no-boxes]
"""
import argparse
import base64
import json
import urllib.request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--url", default="http://localhost:32104")
    parser.add_argument("--no-boxes", action="store_true", help="skip the YOLO box detection")
    args = parser.parse_args()

    with open(args.image, "rb") as f:
        payload = json.dumps({
            "image": base64.b64encode(f.read()).decode(),
            "boxes": not args.no_boxes,
        }).encode()

    req = urllib.request.Request(f"{args.url.rstrip('/')}/detect", data=payload,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read())

    label = "watermarked" if data["watermarked"] else "clean"
    print(f"{data['width']}x{data['height']}  {label}  score={data['score']:.3f}  {data['elapsed_ms']}ms")
    for item in data["boxes"]:
        print(f"  box={item['box']}  score={item['score']:.3f}")


if __name__ == "__main__":
    main()
