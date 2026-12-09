"""Call /depth and save the PNG response. Uses only the standard library."""

import argparse
import base64
import json
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--url", default="http://localhost:32104")
    parser.add_argument("--out", type=Path, default=Path("depth.png"))
    parser.add_argument("--input-size", type=int, default=518, help="518, 770 or 1036; larger is finer but slower")
    args = parser.parse_args()

    payload = json.dumps({
        "image": base64.b64encode(args.image.read_bytes()).decode("ascii"),
        "input_size": args.input_size,
    })
    request = urllib.request.Request(
        f"{args.url.rstrip('/')}/depth",
        data=payload.encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        if response.headers.get_content_type() != "image/png":
            raise RuntimeError(f"expected image/png, got {response.headers.get_content_type()}")
        args.out.write_bytes(response.read())
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
