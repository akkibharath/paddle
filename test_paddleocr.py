#!/usr/bin/env python3
"""Test PaddleOCR-VL on OVH AI Deploy."""

import argparse
import base64
import json
import sys
from pathlib import Path

import requests

DEFAULT_BASE_URL = (
    "https://ed2e1287-8ab4-4a87-a62d-a585936b6d45.app.gra.ai.cloud.ovh.net"
)
# Public demo image (Paddle ecosystem)
DEFAULT_IMAGE_URL = (
    "https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/"
    "general_ocr_002.png"
)


def test_connectivity(base_url: str, timeout: int = 30) -> dict:
    """Reach FastAPI via /openapi.json.

    Note: GET /health on the public URL returns HTTP 204 with an empty body
    (OVH ingress probe). Use /openapi.json or POST /predict to test the app.
    """
    root = base_url.rstrip("/")
    health_url = f"{root}/health"
    openapi_url = f"{root}/openapi.json"

    print(f"GET {health_url}")
    health_r = requests.get(health_url, timeout=timeout)
    print(
        f"  platform /health: HTTP {health_r.status_code}, "
        f"{len(health_r.content)} bytes"
    )
    if health_r.status_code == 204 or not health_r.content.strip():
        print(
            "  (empty 204 is expected on the public URL — not app JSON; "
            "see /openapi.json below)"
        )

    print(f"GET {openapi_url}")
    r = requests.get(openapi_url, timeout=timeout)
    print(f"  status: {r.status_code}, bytes: {len(r.content)}")
    r.raise_for_status()
    spec = r.json()
    title = spec.get("info", {}).get("title", "?")
    paths = ", ".join(sorted(spec.get("paths", {})))
    print(f"  service: {title}")
    print(f"  paths: {paths}")
    return spec


def test_predict_url(
    base_url: str, image_url: str, timeout: int = 600
) -> dict:
    url = f"{base_url.rstrip('/')}/predict"
    payload = {"image_url": image_url}
    print(f"POST {url}")
    print(f"  image_url: {image_url}")
    print("  (first request can take several minutes while the model loads)")
    r = requests.post(url, json=payload, timeout=timeout)
    if not r.ok:
        print(f"HTTP {r.status_code}: {r.text}", file=sys.stderr)
        r.raise_for_status()
    return r.json()


def test_predict_file(
    base_url: str, image_path: Path, timeout: int = 600
) -> dict:
    url = f"{base_url.rstrip('/')}/predict"
    raw = image_path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    payload = {"image_base64": b64}
    print(f"POST {url}")
    print(f"  image_base64: {image_path} ({len(raw)} bytes)")
    r = requests.post(url, json=payload, timeout=timeout)
    if not r.ok:
        print(f"HTTP {r.status_code}: {r.text}", file=sys.stderr)
        r.raise_for_status()
    return r.json()


def main() -> None:
    parser = argparse.ArgumentParser(description="Test PaddleOCR-VL AI Deploy app")
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help="App URL (no trailing slash required)",
    )
    parser.add_argument(
        "--image-url",
        default=DEFAULT_IMAGE_URL,
        help="Public image URL for /predict",
    )
    parser.add_argument(
        "--image-file",
        type=Path,
        help="Local image file (uses image_base64 instead of image_url)",
    )
    parser.add_argument(
        "--connectivity-only",
        action="store_true",
        help="Only verify reachability via /openapi.json (skip /predict)",
    )
    parser.add_argument(
        "--health-only",
        action="store_true",
        help=argparse.SUPPRESS,  # deprecated alias for --connectivity-only
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Request timeout in seconds (predict can be slow)",
    )
    args = parser.parse_args()

    test_connectivity(args.base_url, timeout=30)

    if args.connectivity_only or args.health_only:
        return

    if args.image_file:
        result = test_predict_file(
            args.base_url, args.image_file, timeout=args.timeout
        )
    else:
        result = test_predict_url(
            args.base_url, args.image_url, timeout=args.timeout
        )

    print("\n--- predict response ---")
    print(json.dumps(result, indent=2, ensure_ascii=False))

    results = result.get("results", [])
    print(f"\nGot {len(results)} result block(s)")


if __name__ == "__main__":
    main()
