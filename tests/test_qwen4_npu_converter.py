import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from hearth.backends import qwen4_npu_converter as conv
from hearth.core.host_profile import HostProfile
from tools.convert_qwen4_npu import parse_layers_spec

ROOT = Path(__file__).resolve().parents[1]


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_synthetic_gguf(path: Path, kv_items: list[tuple[str, int, bytes]], tensors: list[tuple[str, tuple[int, ...], int, bytes]]) -> None:
    """Write a minimal valid GGUF v3 file for unit tests."""
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), len(kv_items))
    for k, vtype, raw_val in kv_items:
        buf += _pack_gguf_str(k)
        buf += struct.pack("<I", vtype)
        buf += raw_val

    offset = 0
    tensor_blobs = bytearray()
    for name, dims, ttype, raw_bytes in tensors:
        buf += _pack_gguf_str(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", ttype, offset)
        tensor_blobs += raw_bytes
        pad = (32 - (len(tensor_blobs) % 32)) % 32
        tensor_blobs += b"\x00" * pad
        offset = len(tensor_blobs)

    header_pad = (32 - (len(buf) % 32)) % 32
    buf += b"\x00" * header_pad
    buf += tensor_blobs
    path.write_bytes(bytes(buf))


def _fake_host(*, ram_gb: float = 43.7, has_npu: bool = True) -> HostProfile:
    return HostProfile(
        os_name="linux", os_label="Linux", arch="x86_64",
        gpu_vendor="amd", gpu_label="AMD GPU (Vulkan)",
        has_cuda=False, has_rocm=False, has_metal=False, has_npu=has_npu,
        ram_gb=ram_gb, vram_gb=2.0, swap_gb=8.0,
        supports_mlx=False, supports_vllm=True, vllm_gpu=False,
        gguf_backends=("llamacpp", "lemonade", "lmstudio"),
        summary="Test AMD Ryzen AI host",
    )


class Qwen4NpuProfileTests(unittest.TestCase):
    def test_aie2p_44gb_profile_selects_32x256_and_ple_sidecar(self):
        val = {
            "amd_device_found": True,
            "npu_platform": "aie2p",
            "devices": [{"device": "/dev/accel/accel0", "cols": 8, "fw_major": 1, "fw_minor": 1, "fw_patch": 2, "fw_build": 64}],
            "drm_version": "0.7",
            "kernel": "7.0.0-1019-oem",
            "kernel_ok": True,
            "memlock_ok": False,
            "memlock_limit": "8388608",
            "flm_version": "FLM v1.0.8",
        }
        profile = conv.detect_npu_machine_profile(host=_fake_host(ram_gb=43.7), flm_validate_data=val)
        self.assertTrue(profile.has_npu)
        self.assertEqual(profile.npu_platform, "aie2p")
        self.assertEqual(profile.npu_cols, 8)
        self.assertEqual((profile.row_block_size, profile.col_block_size), (32, 256))
        self.assertEqual(profile.recommended_ple_mode, "sidecar")
        self.assertEqual(profile.recommended_ctx_len, 32768)
        self.assertEqual(profile.recommended_expert_chunk, 32)
        self.assertFalse(profile.memlock_ok)

    def test_aie2_64gb_profile_selects_32x128_and_ple_embed(self):
        val = {
            "amd_device_found": True,
            "npu_platform": "aie2",
            "devices": [{"device": "/dev/accel/accel0", "cols": 4, "fw_major": 1, "fw_minor": 0, "fw_patch": 0, "fw_build": 1}],
            "memlock_ok": True,
        }
        profile = conv.detect_npu_machine_profile(host=_fake_host(ram_gb=64.0), flm_validate_data=val)
        self.assertEqual((profile.row_block_size, profile.col_block_size), (32, 128))
        self.assertEqual(profile.recommended_ple_mode, "embed")
        self.assertEqual(profile.recommended_ctx_len, 65536)

    def test_parse_layers_spec(self):
        self.assertEqual(parse_layers_spec("0,3,5-7"), {0, 3, 5, 6, 7})
        self.assertIsNone(parse_layers_spec(None))


class Qwen4MultiShardPlanTests(unittest.TestCase):
    def test_multi_shard_qwen4_gguf_parses_and_maps_all_tensors(self):
        with tempfile.TemporaryDirectory(prefix="qwen4-gguf-test-") as tmp:
            tdir = Path(tmp)
            s1 = tdir / "Qwen4-Test-Q4_K_M-00001-of-00002.gguf"
            s2 = tdir / "Qwen4-Test-Q4_K_M-00002-of-00002.gguf"

            kv = [
                ("general.architecture", 8, _pack_gguf_str("qwen4exp")),
                ("general.name", 8, _pack_gguf_str("Qwen4-35B-A3B")),
                ("qwen4exp.block_count", 4, struct.pack("<I", 40)),
                ("qwen4exp.embedding_length", 4, struct.pack("<I", 2048)),
                ("qwen4exp.context_length", 4, struct.pack("<I", 1048576)),
                ("qwen4exp.attention.head_count", 4, struct.pack("<I", 16)),
                ("qwen4exp.attention.head_count_kv", 4, struct.pack("<I", 2)),
                ("qwen4exp.attention.key_length", 4, struct.pack("<I", 256)),
                ("qwen4exp.attention.value_length", 4, struct.pack("<I", 256)),
                ("qwen4exp.full_attention_interval", 4, struct.pack("<I", 4)),
                ("qwen4exp.expert_count", 4, struct.pack("<I", 256)),
                ("qwen4exp.expert_used_count", 4, struct.pack("<I", 8)),
                ("qwen4exp.expert_feed_forward_length", 4, struct.pack("<I", 512)),
                ("qwen4exp.ssm.state_size", 4, struct.pack("<I", 128)),
                ("qwen4exp.ssm.inner_size", 4, struct.pack("<I", 4096)),
            ]
            # Shard 1: metadata only (0 tensors), mirroring real Qwen4-35B-A3B-GGUF!
            _write_synthetic_gguf(s1, kv, [])
            # Shard 2: representative tensors from every Qwen4 category
            q4k_row = b"\x00" * (144 * (256 // 256))
            q8_row = b"\x00" * (34 * (256 // 32))
            tensors = [
                ("blk.0.attn_qkv_gate.weight", (256, 64), 8, q8_row * 64),
                ("blk.0.ssm_beta_alpha.weight", (256, 8), 30, b"\x00" * (256 * 8 * 2)),
                ("blk.0.ssm_a", (4,), 0, b"\x00" * 16),
                ("blk.0.ffn_gate_exps.weight", (256, 32, 2), 12, q4k_row * 64),
                ("blk.0.hc_attn_norm.weight", (64,), 0, b"\x00" * 256),
                ("blk.1.ple_norm_query.weight", (64,), 0, b"\x00" * 256),
                ("blk.3.indexer.q_proj.weight", (64, 32), 30, b"\x00" * (64 * 32 * 2)),
                ("per_layer_token_embd.weight", (32, 64), 20, b"\x00" * ((32 * 64 // 32) * 18)),
                ("output_hc_norm.weight", (64,), 0, b"\x00" * 256),
            ]
            _write_synthetic_gguf(s2, [], tensors)

            shard_set = conv.GgufShardSet.open(s1)
            self.assertEqual(len(shard_set.shards), 2)
            self.assertEqual(shard_set.architecture, "qwen4exp")
            self.assertEqual(len(shard_set.tensors), len(tensors))

            profile = conv.detect_npu_machine_profile(
                tdir, host=_fake_host(ram_gb=43.7),
                flm_validate_data={"amd_device_found": True, "npu_platform": "aie2p", "devices": [{"cols": 8}]},
            )
            plan = conv.build_qwen4_conversion_plan(shard_set, profile)
            self.assertEqual(plan["tensor_coverage"]["unmapped_count"], 0)
            self.assertEqual(plan["tensor_coverage"]["planned_source_tensors"], len(tensors))
            # Two fused tensors split into 2 outputs each -> +2 output tensors
            self.assertEqual(plan["tensor_coverage"]["planned_output_tensors"], len(tensors) + 2)
            self.assertTrue(plan["npu_runtime_status"]["core_geometry_matches_qwen36_35b_npu2"])
            self.assertEqual(
                plan["npu_runtime_status"]["qwen4_extra_subsystems"],
                ["hyper_connections", "attention_indexer", "per_layer_embeddings"],
            )

    def test_local_qwen4_gguf_inspect_maps_100_percent_when_installed(self):
        local = conv.discover_qwen4_ggufs()
        if not local:
            self.skipTest("No local Qwen4 GGUF installed on this host")
        proc = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "convert_qwen4_npu.py"), str(local[0]), "--inspect", "--json"],
            capture_output=True, text=True, check=True, timeout=60,
        )
        plan = json.loads(proc.stdout)
        self.assertEqual(plan["model"]["architecture"], "qwen4exp")
        self.assertEqual(plan["tensor_coverage"]["unmapped_count"], 0)
        self.assertGreaterEqual(plan["tensor_coverage"]["total_source_tensors"], 800)


if __name__ == "__main__":
    unittest.main()
