"""Smoke tests for the saved report frame and output field contract."""
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import config  # noqa: E402
from main import build_output_paths, make_output_frame, make_report_frame  # noqa: E402


class ReportSmokeTest(unittest.TestCase):
    def test_output_frame_is_single_panel_without_raw_left(self):
        annotated = np.zeros((480, 640, 3), dtype=np.uint8)
        out = make_output_frame(annotated, 12, 1, 1, 30.0)
        self.assertEqual(out.shape, (480, 640, 3))
        self.assertEqual(out.dtype, np.uint8)

    def test_report_is_side_by_side(self):
        raw = np.zeros((640, 640, 3), dtype=np.uint8)
        annotated = raw.copy()
        report = make_report_frame(raw, annotated, 12, 1, 1, 30.0)
        self.assertEqual(report.shape, (680, 1280, 3))
        self.assertEqual(report.dtype, np.uint8)

    def test_report_side_by_side_vga_and_debug_vis_flag(self):
        self.assertIsInstance(config.DEBUG, bool)
        raw = np.zeros((480, 640, 3), dtype=np.uint8)
        annotated = raw.copy()
        report = make_report_frame(raw, annotated, 0, 0, 0, 20.0)
        self.assertEqual(report.shape, (520, 1280, 3))
        self.assertEqual(report.dtype, np.uint8)

    def test_output_paths_use_directory_file_count_and_divx_avi_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_p, out_p, traj_p = build_output_paths(tmp)
            self.assertEqual(Path(raw_p).name, "raw_data_0.avi")
            self.assertEqual(Path(out_p).name, "output_0.avi")
            self.assertEqual(Path(traj_p).name, "traj_0.csv")

            # Seed existing files in raw_data/ and output_data/ (any names/extensions)
            (Path(tmp) / "raw_data" / "existing_a.mp4").write_bytes(b"a")
            (Path(tmp) / "raw_data" / "existing_b.avi").write_bytes(b"b")
            (Path(tmp) / "output_data" / "existing_0.mp4").write_bytes(b"c")

            raw_p2, out_p2, traj_p2 = build_output_paths(tmp)
            self.assertEqual(Path(raw_p2).name, "raw_data_2.avi")
            self.assertEqual(Path(out_p2).name, "output_1.avi")
            self.assertEqual(Path(traj_p2).name, "traj_0.csv")

            fourcc = cv2.VideoWriter_fourcc(*"DIVX")
            writer = cv2.VideoWriter(out_p2, fourcc, 30.0, (640, 480))
            self.assertTrue(writer.isOpened())
            writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
            writer.release()
            self.assertGreater(Path(out_p2).stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
