"""tests the camera subscriber on a fake shared-memory reader, without a camera or DDS."""

import time

import numpy as np
import pytest

pytest.importorskip("airo_ipc")
pytest.importorskip("airo_camera_toolkit")

from robot_imitation_glue.hardware.ipc_camera import MAX_FRAME_AGE_S, RGBCameraSubscriber, RGBFrame  # noqa: E402


def make_subscriber(age):
    frame = RGBFrame.with_resolution(4, 2)
    frame.timestamp[0] = time.time() - age
    subscriber = RGBCameraSubscriber.__new__(RGBCameraSubscriber)
    subscriber._rgb_topic = "wrist_rgb"
    subscriber._reader_rgb = lambda: frame
    return subscriber, frame


def test_frames_are_copied_from_the_shared_memory():
    subscriber, frame = make_subscriber(age=0.0)
    subscriber.grab_images()
    image = subscriber.retrieve_rgb_image_as_int()
    frame.rgb[:] = 255  # the publisher writes its next frame
    assert image.shape == (2, 4, 3)
    np.testing.assert_array_equal(image, 0)


def test_frozen_camera_raises():
    subscriber, _ = make_subscriber(age=MAX_FRAME_AGE_S + 1)
    with pytest.raises(RuntimeError, match="wrist_rgb"):
        subscriber.grab_images()
