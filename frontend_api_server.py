from __future__ import annotations

import argparse
import base64
import json
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Tuple

from frontend_inference_service import TwoStageArtifacts, TwoStageInferenceService

def _strip_data_uri_prefix(value: str) -> str:
    if "," in value and value.split(",", 1)[0].startswith("data:"):
        return value.split(",", 1)[1]
    return value

def _write_temp_image(image_b64: str, suffix: str = ".jpg") -> Path:
    raw = base64.b64decode(_strip_data_uri_prefix(image_b64))
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(raw)
    tmp.flush()
    tmp.close()
    return Path(tmp.name)

def _suffix_from_name(name: str | None, default: str = ".jpg") -> str:
    if not name:
        return default
    suffix = Path(name).suffix.lower().strip()
    if suffix in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        return suffix
    return default

def _coerce_number(value):
    if value in {None, "", "null"}:
        return None
    return float(value)

def _payload_to_local_paths(payload: Dict[str, object]) -> Tuple[Dict[str, object], list[Path]]:
    created: list[Path] = []

    if payload.get("front_path"):
        local_payload = dict(payload)
        return local_payload, created

    if not payload.get("front_image_base64"):
        raise ValueError("Request must include either front_path or front_image_base64.")

    front_path = _write_temp_image(
        str(payload["front_image_base64"]),
        _suffix_from_name(payload.get("front_filename")),
    )
    created.append(front_path)

    side_path = None
    if payload.get("side_path"):
        side_path = str(payload["side_path"])
    elif payload.get("side_image_base64"):
        temp_side = _write_temp_image(
            str(payload["side_image_base64"]),
            _suffix_from_name(payload.get("side_filename")),
        )
        created.append(temp_side)
        side_path = str(temp_side)

    local_payload = {
        "front_path": str(front_path),
        "side_path": side_path,
        "height_cm": _coerce_number(payload.get("height_cm")),
        "weight_kg": _coerce_number(payload.get("weight_kg")),
        "age_years": _coerce_number(payload.get("age_years")),
        "sex": payload.get("sex"),
        "run_quality_checks": bool(payload.get("run_quality_checks", True)),
    }
    return local_payload, created

def make_handler(service: TwoStageInferenceService):
    class InferenceHandler(BaseHTTPRequestHandler):
        server_version = "BodyFatFrontendServer/0.1"

        def _send_json(self, payload: Dict[str, object], status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self._send_json({"ok": True}, status=200)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send_json({"ok": True, "message": "server is running"})
                return
            self._send_json({"ok": False, "error": "Not found."}, status=404)

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/predict":
                self._send_json({"ok": False, "error": "Not found."}, status=404)
                return

            temp_paths: list[Path] = []
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(content_length) if content_length > 0 else b"{}"
                payload = json.loads(raw_body.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("JSON body must be an object.")

                local_payload, temp_paths = _payload_to_local_paths(payload)
                result = service.predict(
                    front_path=str(local_payload["front_path"]),
                    side_path=str(local_payload["side_path"]) if local_payload.get("side_path") else None,
                    height_cm=local_payload.get("height_cm"),
                    weight_kg=local_payload.get("weight_kg"),
                    age_years=local_payload.get("age_years"),
                    sex=str(local_payload["sex"]) if local_payload.get("sex") is not None else None,
                    run_quality_checks=bool(local_payload.get("run_quality_checks", True)),
                )
                self._send_json({"ok": True, **result}, status=200)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            finally:
                for path in temp_paths:
                    try:
                        path.unlink(missing_ok=True)
                    except Exception:
                        pass

        def log_message(self, format: str, *args) -> None:  # noqa: A003
            return

    return InferenceHandler

def main() -> None:
    parser = argparse.ArgumentParser(description="Starter HTTP bridge for the Flutter frontend.")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--outputs_dir", type=str, default="./outputs_two_stage_latest")
    parser.add_argument("--measurement_checkpoint", type=str, default=None)
    parser.add_argument("--measurement_normalizer", type=str, default=None)
    parser.add_argument("--stage2_checkpoint", type=str, default=None)
    parser.add_argument("--stage2_preprocessor", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    if all([
        args.measurement_checkpoint,
        args.measurement_normalizer,
        args.stage2_checkpoint,
        args.stage2_preprocessor,
    ]):
        artifacts = TwoStageArtifacts(
            measurement_checkpoint=args.measurement_checkpoint,
            measurement_normalizer=args.measurement_normalizer,
            stage2_checkpoint=args.stage2_checkpoint,
            stage2_preprocessor=args.stage2_preprocessor,
        )
    else:
        artifacts = TwoStageArtifacts.from_outputs_dir(args.outputs_dir)

    service = TwoStageInferenceService(artifacts=artifacts, device=args.device)
    handler = make_handler(service)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Serving body-fat inference API on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()

if __name__ == "__main__":
    main()