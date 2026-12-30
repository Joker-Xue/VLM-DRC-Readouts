import base64
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.agents.audited_debate import AGENTS

import struct
import zlib

def _make_png(rgb: tuple[int, int, int]) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    raw = b"\x00" + bytes(rgb)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


PNG_BY_PID = {
    "p0": _make_png((255, 0, 0)),
    "p1": _make_png((0, 255, 0)),
    "p2": _make_png((0, 0, 255)),
    "p3": _make_png((255, 255, 0)),
}
URI_TO_PID = {
    f"data:image/png;base64,{base64.b64encode(data).decode('ascii')}": pid
    for pid, data in PNG_BY_PID.items()
}


def _make_mock_server():
    state = {"requests": [], "invalid_once": set()}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            with lock:
                state["requests"].append(body)
                img_uri = body["messages"][0]["content"][0]["image_url"]["url"]
                pid = URI_TO_PID[img_uri]
                text = body["messages"][0]["content"][1]["text"]
                is_fallback_call = (
                    pid == "p3"
                    and "Round (call metadata only): 3" in text
                    and "Agent identity (call metadata only): layout_arbiter" in text
                )
                is_retry_call = (
                    pid == "p2"
                    and "Round (call metadata only): 1" in text
                    and "Agent identity (call metadata only): congestion_analyst" in text
                )
                retry_key = (pid, text[:120], "retry_once")
                if is_retry_call and "Validation feedback from the previous attempt: []" in text:
                    if retry_key not in state["invalid_once"]:
                        state["invalid_once"].add(retry_key)
                        reply = json.dumps(
                            {
                                "vote": "hotspot",
                                "p_hotspot": 0.9,
                                "rationale": "bad peer",
                                "depends_on_agents": ["layout_arbiter"],
                            }
                        )
                    else:
                        reply = json.dumps(
                            {"vote": "hotspot", "p_hotspot": 0.8, "rationale": "ok retry", "depends_on_agents": []}
                        )
                elif is_retry_call:
                    reply = json.dumps(
                        {"vote": "hotspot", "p_hotspot": 0.8, "rationale": "ok retry", "depends_on_agents": []}
                    )
                elif is_fallback_call:
                    reply = "not json at all"
                else:
                    p_val = 0.75 if pid in ("p0", "p2") else 0.25
                    vote = "hotspot" if p_val >= 0.5 else "not_hotspot"
                    reply = json.dumps(
                        {
                            "vote": vote,
                            "p_hotspot": p_val,
                            "rationale": "evidence observed",
                            "depends_on_agents": [],
                        }
                    )

            resp = {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
            }
            data = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, state


class AuditedDebateCudaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.model_dir = self.base / "mock_model"
        self.model_dir.mkdir()
        (self.model_dir / "model.safetensors").write_bytes(b"fake-weights")
        (self.model_dir / "config.json").write_text('{"model_type":"mock"}')

        self.render_dir = self.base / "render_cache"
        self.source_path = self.base / "source.json"
        rows = [
            {"patch_id": "p0", "is_hotspot": 1, "label_strength": 0.1, "bucket": "strong"},
            {"patch_id": "p1", "is_hotspot": 0, "label_strength": 0.0, "bucket": "clean"},
            {"patch_id": "p2", "is_hotspot": 1, "label_strength": 0.05, "bucket": "mid"},
            {"patch_id": "p3", "is_hotspot": 0, "label_strength": 0.0, "bucket": "clean"},
        ]
        self.source_path.write_text(json.dumps(rows))
        for r in rows:
            d = self.render_dir / r["patch_id"]
            d.mkdir(parents=True)
            for agent in AGENTS:
                (d / f"{agent}.png").write_bytes(PNG_BY_PID[r["patch_id"]])

        self.server, self.state = _make_mock_server()
        self.api_base = f"http://127.0.0.1:{self.server.server_port}/v1"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def _run_cli(self, out_dir: Path, backup_dir: Path | None = None, api_base: str | None = None):
        cmd = [
            sys.executable,
            str(ROOT / "experiments/eval/run_corrected_debate_cuda.py"),
            "--sample", "4",
            "--out", str(out_dir),
            "--model", str(self.model_dir),
            "--api-base", api_base or self.api_base,
            "--source", str(self.source_path),
            "--render-dir", str(self.render_dir),
            "--concurrency", "4",
            "--checkpoint-every", "2",
        ]
        if backup_dir is not None:
            cmd.extend(["--backup-dir", str(backup_dir)])
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return res

    def test_end_to_end_concurrency_retry_fallback_cache_backup_and_eval(self):
        out1 = self.base / "run1"
        backup = self.base / "backup"
        self._run_cli(out1, backup_dir=backup)

        # 1. Payload structure verification
        self.assertGreater(len(self.state["requests"]), 0)
        req0 = self.state["requests"][0]
        self.assertEqual(req0["temperature"], 0.7)
        self.assertEqual(req0["top_p"], 1.0)
        self.assertEqual(req0["max_tokens"], 384)
        self.assertIsInstance(req0["seed"], int)
        self.assertEqual(len(req0["messages"]), 1)
        self.assertEqual(req0["messages"][0]["role"], "user")
        content = req0["messages"][0]["content"]
        self.assertEqual(content[0]["type"], "image_url")
        self.assertTrue(content[0]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertIn("\n\nAgent identity (call metadata only):", content[1]["text"])

        # 2. Retry with Validation feedback occurred
        feedback_seen = any(
            "Validation feedback from the previous attempt: [\"Round 1 is independent" in r["messages"][0]["content"][1]["text"]
            for r in self.state["requests"]
        )
        self.assertTrue(feedback_seen)

        # 3. Output ordering matches candidate_ids and watch.log records RUN COMPLETE
        pr = json.loads((out1 / "per_region.json").read_text())
        self.assertEqual([r["patch_id"] for r in pr], ["p0", "p1", "p2", "p3"])
        self.assertIn("RUN COMPLETE completed=4", (out1 / "watch.log").read_text())

        # 4. Fallback recorded after 3 invalid attempts on p3 layout_arbiter round 3
        p3_peer_r3 = pr[3]["configurations"]["H"]["branches"]["peer"]["rounds"][2]
        arbiter_msg = next(m for m in p3_peer_r3 if m["agent"] == "layout_arbiter")
        self.assertTrue(arbiter_msg["fallback"])
        self.assertEqual(arbiter_msg["vote"], "abstain")
        self.assertEqual(len(arbiter_msg["call_records"]), 3)

        # 5. Re-run hits 100% cache (zero new HTTP calls)
        n_before = len(self.state["requests"])
        res_resume = self._run_cli(out1, backup_dir=backup)
        self.assertEqual(len(self.state["requests"]), n_before)
        self.assertIn('"generated_calls_this_process": 0', res_resume.stdout)

        # 6. Restore from backup tar chunks into a fresh directory with zero new HTTP calls
        self.assertTrue(list((backup / out1.name / "calls_chunks").glob("chunk_*.tar")))
        # Clear regions and calls inside out1 to verify restore_from_backup recovers both
        import shutil
        shutil.rmtree(out1 / "calls")
        shutil.rmtree(out1 / "regions")
        (out1 / ".restored_chunks.json").unlink(missing_ok=True)
        (out1 / ".backup_state.json").unlink(missing_ok=True)
        self._run_cli(out1, backup_dir=backup)
        self.assertEqual(len(self.state["requests"]), n_before)

        # 7. Downstream frozen eval_corrected_debate.py succeeds
        eval_out = out1 / "evaluation.json"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "experiments/eval/eval_corrected_debate.py"),
                "--run", str(out1),
                "--out", str(eval_out),
                "--bootstrap", "50",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        ev = json.loads(eval_out.read_text())
        self.assertEqual(ev["n"], 4)
        self.assertIn("peer_fixed_minus_own_fixed", ev["configurations"]["H"]["paired_bootstrap"])

        # 8. Cross-backend comparator succeeds
        cmp_out = self.base / "cmp.json"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "experiments/eval/compare_mlx4bit_vs_cudabf16.py"),
                "--mlx-run", str(out1),
                "--cuda-run", str(out1),
                "--out", str(cmp_out),
                "--bootstrap", "50",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        cmp_data = json.loads(cmp_out.read_text())
        self.assertEqual(cmp_data["n"], 4)
        self.assertAlmostEqual(cmp_data["configurations"]["H"]["correlations"]["own_fixed"]["pearson_r"], 1.0)


if __name__ == "__main__":
    unittest.main()
