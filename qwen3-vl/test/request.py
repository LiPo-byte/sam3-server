"""Call the Qwen3-VL object-list API (stdlib only).

Usage:
    python request.py image.png [--url http://<host>:32106]
"""
import argparse
import base64
import json
import urllib.request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--url", default="http://localhost:32106")
    args = parser.parse_args()

    with open(args.image, "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode()

    payload = json.dumps({"image": image_b64}).encode()
    req = urllib.request.Request(
        f"{args.url}/objects",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read())

    print(f"{data['width']}x{data['height']}  {data['elapsed_ms']}ms  type={data['type']}")
    print("subject:", ", ".join(data["subject"]) or "(none)")
    print("objects:", ", ".join(data["objects"]) or "(none)")
    print("raw:", data["raw"])


if __name__ == "__main__":
    main()
