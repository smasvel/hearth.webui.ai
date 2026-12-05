"""Tests for automatic CPU vs GPU compute placement and automatic CPU fallback."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from hearth.core import compute_placement, host_profile
from hearth.backends import kobold_client, llamacpp_client, lmstudio_client


def _profile(*, os_name="linux", arch="x86_64", nvidia=False, amd=False, metal=False, vram=None, ram=32.0):
    vendor = "nvidia" if nvidia else ("amd" if amd else ("apple" if metal else "none"))
    return host_profile.HostProfile(
        os_name=os_name,
        os_label=os_name,
        arch=arch,
        gpu_vendor=vendor,
        gpu_label="GPU",
        has_cuda=nvidia,
        has_rocm=False,
        has_metal=metal,
        has_npu=False,
        ram_gb=ram,
        vram_gb=vram,
        swap_gb=8.0,
        supports_mlx=metal,
        supports_vllm=os_name == "linux",
        vllm_gpu=nvidia,
        gguf_backends=("llamacpp", "lmstudio", "kobold"),
        summary="test host",
    )


class ComputePlacementTests(unittest.TestCase):
    def test_cpu_only_host_selects_cpu_across_backends(self):
        cpu = _profile()
        self.assertEqual(compute_placement.lmstudio_gpu_offload(5.0, profile=cpu), "off")
        self.assertEqual(compute_placement.llamacpp_gpu_layers(5.0, profile=cpu), "0")
        self.assertEqual(compute_placement.kobold_gpu_layers(5.0, profile=cpu), "")

    def test_nvidia_discrete_gpu_picks_full_gpu_when_fits_else_auto_or_partial(self):
        gpu = _profile(nvidia=True, vram=24.0)
        self.assertEqual(compute_placement.lmstudio_gpu_offload(12.0, profile=gpu), "max")
        self.assertEqual(compute_placement.lmstudio_gpu_offload(28.0, profile=gpu), "auto")
        self.assertEqual(compute_placement.llamacpp_gpu_layers(12.0, profile=gpu), "99")
        self.assertEqual(compute_placement.llamacpp_gpu_layers(28.0, profile=gpu), "")
        self.assertEqual(compute_placement.kobold_gpu_layers(12.0, profile=gpu), "99")
        partial = compute_placement.kobold_gpu_layers(28.0, profile=gpu)
        self.assertTrue(partial.isdigit() and 8 <= int(partial) <= 64)

    def test_apple_silicon_uses_metal_gpu(self):
        mac = _profile(os_name="macos", arch="arm64", metal=True, ram=36.0)
        self.assertEqual(compute_placement.lmstudio_gpu_offload(16.0, profile=mac), "max")
        self.assertEqual(compute_placement.llamacpp_gpu_layers(16.0, profile=mac), "99")
        self.assertEqual(compute_placement.kobold_gpu_layers(16.0, profile=mac), "99")

    def test_amd_uma_gpu_protects_large_and_vision_models(self):
        uma = _profile(amd=True, vram=2.0, ram=43.7)
        # Small model fits cleanly on GPU
        self.assertEqual(compute_placement.lmstudio_gpu_offload(4.0, profile=uma, uma_vram_gb=2.0, uma_gtt_gb=22.0), "max")
        self.assertEqual(compute_placement.llamacpp_gpu_layers(4.0, profile=uma, uma_vram_gb=2.0, uma_gtt_gb=22.0), "99")
        self.assertEqual(compute_placement.kobold_gpu_layers(4.0, profile=uma, uma_vram_gb=2.0, uma_gtt_gb=22.0), "99")
        # Large model uses safe auto / CPU fallback
        self.assertEqual(compute_placement.lmstudio_gpu_offload(22.0, profile=uma, uma_vram_gb=2.0, uma_gtt_gb=22.0), "auto")
        self.assertEqual(compute_placement.llamacpp_gpu_layers(22.0, profile=uma, uma_vram_gb=2.0, uma_gtt_gb=22.0), "0")
        self.assertEqual(compute_placement.kobold_gpu_layers(22.0, profile=uma, uma_vram_gb=2.0, uma_gtt_gb=22.0), "")
        # Vision model on UMA uses auto
        self.assertEqual(compute_placement.lmstudio_gpu_offload(8.0, vision=True, profile=uma, uma_vram_gb=2.0, uma_gtt_gb=22.0), "auto")

    def test_cpu_only_llama_server_binary_forces_ngl_zero(self):
        gpu = _profile(nvidia=True, vram=24.0)
        self.assertEqual(
            compute_placement.llamacpp_gpu_layers(4.0, binary_path="/opt/llamacpp/b12977-cpu/llama-server", profile=gpu),
            "0",
        )

    def test_lmstudio_load_auto_falls_back_to_cpu_on_vulkan_device_lost(self):
        calls = []
        def fake_lms(args, timeout=15):
            calls.append(list(args))
            if len(calls) == 1:
                raise lmstudio_client.LMStudioError("vk::Queue::submit: ErrorDeviceLost")
            return ""
        with patch.object(lmstudio_client, "downloaded_model_keys", return_value={"m1"}), \
             patch.object(lmstudio_client, "default_gpu_offload", return_value="max"), \
             patch.object(lmstudio_client, "_run_lms", side_effect=fake_lms):
            lmstudio_client.load_model("m1", context_length=8192)
        self.assertEqual(len(calls), 2)
        self.assertIn("max", calls[0])
        self.assertIn("off", calls[1])

    def test_llamacpp_load_auto_falls_back_to_cpu_when_gpu_start_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            gguf = Path(tmp) / "test.gguf"
            gguf.write_bytes(b"GGUF" + b"\0" * 100)
            env_file = Path(tmp) / "service.env"
            server_calls = iter([None, "test.gguf"])
            with patch.object(llamacpp_client, "_ENV_FILE", env_file), \
                 patch.object(llamacpp_client, "_path_for_id", return_value=gguf), \
                 patch.object(llamacpp_client, "_gpu_layers", return_value="99"), \
                 patch.object(llamacpp_client, "_saved_context", return_value=8192), \
                 patch.object(llamacpp_client, "_systemctl", side_effect=["", "failed", ""]), \
                 patch.object(llamacpp_client, "_server_model", side_effect=lambda: next(server_calls)):
                llamacpp_client.load_model("llamacpp/test")
            self.assertIn("LLAMACPP_NGL=0", env_file.read_text())

    def test_kobold_load_auto_falls_back_to_cpu_when_gpu_start_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            gguf = Path(tmp) / "demo.gguf"
            gguf.write_bytes(b"GGUF" + b"\0" * 100)
            env_file = Path(tmp) / "service.env"
            served = iter([None, "demo"])
            with patch.object(kobold_client, "_CONFIG_DIR", Path(tmp)), \
                 patch.object(kobold_client, "_SERVICE_ENV_FILE", env_file), \
                 patch.object(kobold_client, "_load_registry", return_value={"koboldcpp/demo": {"path": str(gguf)}}), \
                 patch.object(kobold_client.settings_store, "get", return_value=None), \
                 patch.object(kobold_client.model_metadata_store, "get_model_configured_context", return_value=8192), \
                 patch.object(kobold_client.compute_placement, "kobold_gpu_layers", return_value="99"), \
                 patch.object(kobold_client, "_systemctl", side_effect=["", "failed", ""]), \
                 patch.object(kobold_client, "current_served_model", side_effect=lambda: next(served)):
                kobold_client.load_model("koboldcpp/demo")
            self.assertNotIn("KOBOLD_GPU_LAYERS=", env_file.read_text())


if __name__ == "__main__":
    unittest.main()
