import pickle
import typing
from types import SimpleNamespace

import numpy as np

from torch_waymo.protocol.dataset_proto import (
    CameraCalibration,
    Context,
    LaserCalibration,
    Stats,
    Transform,
    from_data,
)
from torch_waymo.protocol.keypoint_proto import (
    CameraKeypoint,
    Keypoint3d,
    KeypointType,
    KeypointVisibility,
    Vec3d,
)
from torch_waymo.protocol.label_proto import DifficultyLevel, Label, Polygon2dProto, Type


class _MockProto:
    def __init__(self, *, present: set[str] | None = None, **fields):
        self._present = set(fields.keys()) if present is None else set(present)
        for key, value in fields.items():
            setattr(self, key, value)

    def HasField(self, name: str) -> bool:
        return name in self._present


def test_keypoint3d_unpickles_v01_state():
    old = Keypoint3d.__new__(Keypoint3d)
    old.__dict__.update({"visibility": KeypointVisibility(True), "location_px": Vec3d(1.0, 2.0, 3.0)})

    restored = pickle.loads(pickle.dumps(old))

    assert restored.location_m == Vec3d(1.0, 2.0, 3.0)
    assert restored.location_px == Vec3d(1.0, 2.0, 3.0)


def test_from_data_preserves_none_optionals_and_wraps_enums():
    empty_box = _MockProto(center_x=0.0, center_y=0.0, center_z=0.0, length=0.0, width=0.0, height=0.0, heading=0.0)
    real_box = _MockProto(center_x=1.0, center_y=2.0, center_z=3.0, length=4.0, width=5.0, height=6.0, heading=0.5)
    metadata = _MockProto(speed_x=0.0, speed_y=0.0, speed_z=0.0, accel_x=0.0, accel_y=0.0, accel_z=0.0)
    proto_label = _MockProto(
        present={"box", "metadata"},
        box=real_box,
        metadata=metadata,
        type=1,
        id="obj-1",
        detection_difficulty_level=1,
        tracking_difficulty_level=2,
        num_lidar_points_in_box=10,
        num_top_lidar_points_in_box=8,
        laser_keypoints=_MockProto(keypoint=[]),
        camera_keypoints=_MockProto(keypoint=[]),
        association=_MockProto(laser_object_id=""),
        most_visible_camera_name="",
        camera_synced_box=empty_box,
    )

    label = from_data(Label, proto_label)

    assert isinstance(label.type, Type) and label.type == Type.TYPE_VEHICLE
    assert isinstance(label.detection_difficulty_level, DifficultyLevel)
    assert label.detection_difficulty_level == DifficultyLevel.LEVEL_1
    assert label.tracking_difficulty_level == DifficultyLevel.LEVEL_2
    assert label.association is None
    assert label.camera_synced_box is None


def test_from_data_handles_optional_camera_keypoint_and_empty_transform():
    proto_kp = _MockProto(
        present={"keypoint_2d"},
        type=1,
        keypoint_2d=_MockProto(
            location_px=_MockProto(x=10.0, y=20.0),
            visibility=_MockProto(is_occluded=False),
        ),
        keypoint_3d=_MockProto(
            visibility=_MockProto(is_occluded=False),
            location_m=_MockProto(x=0.0, y=0.0, z=0.0),
        ),
    )

    kp = from_data(CameraKeypoint, proto_kp)

    assert isinstance(kp.type, KeypointType) and kp.type == KeypointType.KEYPOINT_TYPE_NOSE
    assert kp.keypoint_2d is not None and kp.keypoint_2d.location_px.x == 10.0
    assert kp.keypoint_3d is None

    empty_transform = SimpleNamespace(transform=[])
    matrix = from_data(Transform, empty_transform)
    assert matrix.shape == (4, 4)
    np.testing.assert_array_equal(matrix, np.zeros((4, 4)))


def test_protocol_annotations_use_standard_list_generics():
    for cls, field_name in (
        (CameraCalibration, "intrinsic"),
        (LaserCalibration, "beam_inclinations"),
        (Stats, "laser_object_counts"),
        (Stats, "camera_object_counts"),
        (Context, "camera_calibrations"),
        (Context, "laser_calibrations"),
        (Polygon2dProto, "x"),
        (Polygon2dProto, "y"),
    ):
        hints = typing.get_type_hints(cls)
        assert typing.get_origin(hints[field_name]) is list
