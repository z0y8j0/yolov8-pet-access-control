import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

import app


def wait_until(predicate, timeout=3):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


class FakeCapture:
    def __init__(self, source):
        self.source = source
        self.read_count = 0
        self.released = False

    def isOpened(self):
        return not self.released

    def set(self, *args):
        pass

    def read(self):
        self.read_count += 1
        return True, np.zeros((32, 32, 3), dtype=np.uint8)

    def release(self):
        self.released = True


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.original_state = app.state
        app.state = app.GlobalState()
        self.client = app.app.test_client()

    def tearDown(self):
        app.state = self.original_state

    def test_pause_resume_keeps_the_same_worker_alive(self):
        app.state.is_running = False
        capture = FakeCapture(0)
        worker = app.VideoProcessor(None, None)
        worker.process_frame = lambda frame: frame
        with patch.object(app.cv2, "VideoCapture", return_value=capture):
            thread = threading.Thread(target=worker.run)
            thread.start()
            try:
                self.assertTrue(wait_until(lambda: capture.isOpened() and thread.is_alive()))
                self.assertEqual(capture.read_count, 0)
                self.client.post("/api/control", json={"command": "start"})
                self.assertTrue(wait_until(lambda: capture.read_count > 0))
                self.client.post("/api/control", json={"command": "stop"})
                time.sleep(0.15)
                paused_count = capture.read_count
                self.assertTrue(thread.is_alive())
                time.sleep(0.1)
                self.assertEqual(capture.read_count, paused_count)
                self.client.post("/api/control", json={"command": "start"})
                self.assertTrue(wait_until(lambda: capture.read_count > paused_count))
            finally:
                worker.stop_event.set()
                thread.join(3)
            self.assertFalse(thread.is_alive())
            self.assertTrue(capture.released)

    def test_camera_switch_releases_the_previous_capture(self):
        captures = []

        def open_capture(source):
            capture = FakeCapture(source)
            captures.append(capture)
            return capture

        worker = app.VideoProcessor(None, None)
        worker.process_frame = lambda frame: frame
        with patch.object(app.cv2, "VideoCapture", side_effect=open_capture):
            thread = threading.Thread(target=worker.run)
            thread.start()
            try:
                self.assertTrue(wait_until(lambda: len(captures) == 1))
                response = self.client.post("/api/source", json={"source": "1"})
                self.assertEqual(response.status_code, 200)
                self.assertTrue(wait_until(lambda: len(captures) == 2))
                self.assertEqual(captures[1].source, 1)
                self.assertTrue(captures[0].released)
                self.assertTrue(thread.is_alive())
            finally:
                worker.stop_event.set()
                thread.join(3)

    def test_invalid_sources_do_not_change_the_active_source(self):
        for source in [True, -1, "missing-video-file.mp4", {}, None]:
            with self.subTest(source=source):
                response = self.client.post("/api/source", json={"source": source})
                self.assertEqual(response.status_code, 400)
                self.assertEqual(app.state.get_video_source(), (0, 0))

    def test_dual_model_boxes_count_the_same_pet_only_once(self):
        cat = [0, 0, 100, 100, 0.9, "cat"]
        duplicate = [2, 2, 98, 98, 0.8, "cat"]
        other_cat = [200, 0, 300, 100, 0.85, "cat"]
        self.assertEqual(app.merge_pet_detections([duplicate, cat, other_cat]), [cat, other_cat])


if __name__ == "__main__":
    unittest.main()
