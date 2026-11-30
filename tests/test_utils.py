import unittest
from subprocess import CompletedProcess
from unittest.mock import patch

from recast.utils import _least_busy_cuda_index, choose_device


class DeviceSelectionTests(unittest.TestCase):
    @patch("torch.cuda.set_device")
    @patch("torch.cuda.device_count", return_value=2)
    @patch("torch.cuda.is_available", return_value=True)
    def test_auto_selects_cuda_zero(self, _available, _count, set_device):
        self.assertEqual(choose_device("auto"), "cuda:0")
        set_device.assert_called_once_with(0)

    @patch("torch.cuda.device_count", return_value=2)
    @patch("torch.cuda.is_available", return_value=True)
    def test_missing_cuda_index_fails_early(self, _available, _count):
        with self.assertRaisesRegex(ValueError, "does not exist"):
            choose_device("cuda:7")

    @patch.dict("os.environ", {}, clear=True)
    @patch("recast.utils.subprocess.run")
    def test_least_busy_gpu_prefers_compute_utilization(self, run):
        run.return_value = CompletedProcess(
            args=["nvidia-smi"],
            returncode=0,
            stdout="0, GPU-a, 001, 90, 69430\n1, GPU-b, 002, 100, 82155\n",
            stderr="",
        )
        self.assertEqual(_least_busy_cuda_index(2), 0)

    @patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "1"}, clear=True)
    @patch("recast.utils.subprocess.run")
    def test_scheduler_visibility_uses_logical_device_zero(self, run):
        self.assertEqual(_least_busy_cuda_index(1), 0)
        run.assert_not_called()

    @patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "GPU-c,GPU-a"}, clear=True)
    @patch("recast.utils.subprocess.run")
    def test_two_visible_devices_are_ranked_in_logical_order(self, run):
        run.return_value = CompletedProcess(
            args=["nvidia-smi"], returncode=0,
            stdout="0, GPU-a, 001, 20, 10000\n1, GPU-b, 002, 0, 30000\n2, GPU-c, 003, 80, 40000\n",
        )
        self.assertEqual(_least_busy_cuda_index(2), 1)

    @patch("recast.utils.subprocess.run")
    def test_cuda_uuids_override_physical_index_order(self, run):
        run.return_value = CompletedProcess(
            args=["nvidia-smi"], returncode=0,
            stdout="0, GPU-a, 001, 20, 10000\n1, GPU-b, 002, 0, 30000\n2, GPU-c, 003, 80, 40000\n",
        )
        self.assertEqual(_least_busy_cuda_index(2, ("c", "a")), 1)


if __name__ == "__main__":
    unittest.main()
