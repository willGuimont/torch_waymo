"""TensorFlow-free converter for the Waymo v2 modular Parquet format."""

import os
import pathlib
from collections import defaultdict
from collections.abc import Iterator

import numpy as np
import tqdm

from torch_waymo.converters.common import frame_exists, output_split_path, write_frame, write_sequence_lengths
from torch_waymo.converters.geometry import beam_inclinations, range_image_to_point_cloud
from torch_waymo.dataset import SimplifiedFrame
from torch_waymo.protocol.dataset_proto import (
    CameraCalibration,
    CameraImage,
    CameraLabels,
    CameraName,
    CameraSegmentationLabel,
    Context,
    Frame,
    InstanceIDToGlobalIDMapping,
    Laser,
    LaserCalibration,
    LaserName,
    ObjectCount,
    RangeImage,
    RollingShutterReadOutDirection,
    Stats,
    Velocity,
)
from torch_waymo.protocol.keypoint_proto import (
    CameraKeypoint,
    CameraKeypoints,
    Keypoint2d,
    Keypoint3d,
    KeypointType,
    KeypointVisibility,
    LaserKeypoint,
    LaserKeypoints,
    Vec2d,
    Vec3d,
)
from torch_waymo.protocol.label_proto import (
    Association,
    Box,
    DifficultyLevel,
    Label,
    Metadata,
    Type,
)

_TIMESTAMP = "key.frame_timestamp_micros"
_CAMERA = "key.camera_name"
_LASER = "key.laser_name"
_CAMERA_OBJECT = "key.camera_object_id"
_LASER_OBJECT = "key.laser_object_id"


def _column(component: str, field: str) -> str:
    return f"[{component}].{field}"


def _value(row: dict, component: str, field: str, default=None):
    value = row.get(_column(component, field), default)
    return default if value is None else value


def _read_rows(split_path: pathlib.Path, component: str, filename: str, *, required: bool = False) -> list[dict]:
    path = split_path / component / filename
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Missing required Waymo v2 component: {path}")
        return []
    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise ImportError("Parquet conversion requires the 'waymo' extra: uv sync --extra waymo") from error
    return [row for batch in pq.ParquetFile(path, memory_map=True).iter_batches() for row in _batch_rows(batch)]


def _batch_rows(batch) -> Iterator[dict]:
    """Yield Arrow rows while keeping list columns as efficient NumPy arrays."""
    import pyarrow as pa

    columns = zip(batch.schema.names, batch.columns)
    columns = list(columns)
    for row_index in range(batch.num_rows):
        row = {}
        for name, column in columns:
            scalar = column[row_index]
            if not scalar.is_valid:
                row[name] = None
            elif (
                pa.types.is_list(scalar.type)
                or pa.types.is_large_list(scalar.type)
                or pa.types.is_fixed_size_list(scalar.type)
            ):
                if scalar.values.null_count == 0:
                    row[name] = scalar.values.to_numpy(zero_copy_only=False)
                else:
                    row[name] = scalar.as_py()
            else:
                row[name] = scalar.as_py()
        yield row


class _TimestampReader:
    """Read one timestamp group at a time from a sorted component shard."""

    def __init__(
        self,
        split_path: pathlib.Path,
        component: str,
        filename: str,
        *,
        required: bool = False,
        batch_size: int = 1024,
    ):
        path = split_path / component / filename
        if not path.exists():
            if required:
                raise FileNotFoundError(f"Missing required Waymo v2 component: {path}")
            self._groups = iter(())
        else:
            try:
                import pyarrow.parquet as pq
            except ImportError as error:
                raise ImportError("Parquet conversion requires the 'waymo' extra: uv sync --extra waymo") from error
            batches = pq.ParquetFile(path, memory_map=True).iter_batches(batch_size=batch_size)
            self._groups = self._group_rows(row for batch in batches for row in _batch_rows(batch))
        self._current = next(self._groups, None)

    @staticmethod
    def _group_rows(rows: Iterator[dict]) -> Iterator[tuple[int, list[dict]]]:
        current_timestamp = None
        current_rows = []
        for row in rows:
            timestamp = int(row[_TIMESTAMP])
            if current_timestamp is not None and timestamp != current_timestamp:
                if timestamp < current_timestamp:
                    raise ValueError("Waymo component rows are not sorted by frame timestamp")
                yield current_timestamp, current_rows
                current_rows = []
            current_timestamp = timestamp
            current_rows.append(row)
        if current_timestamp is not None:
            yield current_timestamp, current_rows

    def read(self, timestamp: int) -> list[dict]:
        while self._current is not None and self._current[0] < timestamp:
            self._current = next(self._groups, None)
        if self._current is None or self._current[0] != timestamp:
            return []
        rows = self._current[1]
        self._current = next(self._groups, None)
        return rows


def _group_timestamp(rows: list[dict]) -> dict[int, list[dict]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[int(row[_TIMESTAMP])].append(row)
    return grouped


def _index(rows: list[dict], *keys: str) -> dict[tuple, dict]:
    return {tuple(row[key] for key in keys): row for row in rows}


def _reshape(row: dict | None, component: str, field: str, *, dtype=None) -> np.ndarray | None:
    if row is None:
        return None
    values = row.get(_column(component, f"{field}.values"))
    shape = row.get(_column(component, f"{field}.shape"))
    if values is None or shape is None or len(shape) == 0:
        return None
    return np.asarray(values, dtype=dtype).reshape(shape)


def _item(values, index: int):
    if index >= len(values):
        return None
    value = values[index]
    if value is None:
        return None
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return None
    return value


def _transform(row: dict, component: str, field: str) -> np.ndarray:
    return np.asarray(_value(row, component, f"{field}.transform"), dtype=np.float64).reshape(4, 4)


def _box3d(row: dict, component: str, field: str = "box") -> Box:
    return Box(
        center_x=float(_value(row, component, f"{field}.center.x", 0.0)),
        center_y=float(_value(row, component, f"{field}.center.y", 0.0)),
        center_z=float(_value(row, component, f"{field}.center.z", 0.0)),
        length=float(_value(row, component, f"{field}.size.x", 0.0)),
        width=float(_value(row, component, f"{field}.size.y", 0.0)),
        height=float(_value(row, component, f"{field}.size.z", 0.0)),
        heading=float(_value(row, component, f"{field}.heading", 0.0)),
    )


def _box2d(row: dict, component: str) -> Box:
    return Box(
        center_x=float(_value(row, component, "box.center.x", 0.0)),
        center_y=float(_value(row, component, "box.center.y", 0.0)),
        center_z=0.0,
        length=float(_value(row, component, "box.size.x", 0.0)),
        width=float(_value(row, component, "box.size.y", 0.0)),
        height=0.0,
        heading=0.0,
    )


def _difficulty(row: dict, component: str) -> tuple[DifficultyLevel, DifficultyLevel]:
    detection = int(_value(row, component, "difficulty_level.detection", 0))
    tracking = int(_value(row, component, "difficulty_level.tracking", 0))
    return DifficultyLevel(detection), DifficultyLevel(tracking)


def _metadata(row: dict, component: str) -> Metadata:
    return Metadata(
        speed_x=float(_value(row, component, "speed.x", 0.0)),
        speed_y=float(_value(row, component, "speed.y", 0.0)),
        speed_z=float(_value(row, component, "speed.z", 0.0)),
        accel_x=float(_value(row, component, "acceleration.x", 0.0)),
        accel_y=float(_value(row, component, "acceleration.y", 0.0)),
        accel_z=float(_value(row, component, "acceleration.z", 0.0)),
    )


def _camera_keypoints(row: dict | None) -> CameraKeypoints:
    if row is None:
        return CameraKeypoints()
    component = "CameraHumanKeypointsComponent"
    prefix = "camera_keypoints[*]"
    types = _value(row, component, f"{prefix}.type", [])
    x2 = _value(row, component, f"{prefix}.keypoint_2d.location_px.x", [])
    y2 = _value(row, component, f"{prefix}.keypoint_2d.location_px.y", [])
    o2 = _value(row, component, f"{prefix}.keypoint_2d.visibility.is_occluded", [])
    x3 = _value(row, component, f"{prefix}.keypoint_3d.location_m.x", [])
    y3 = _value(row, component, f"{prefix}.keypoint_3d.location_m.y", [])
    z3 = _value(row, component, f"{prefix}.keypoint_3d.location_m.z", [])
    o3 = _value(row, component, f"{prefix}.keypoint_3d.visibility.is_occluded", [])
    keypoints = []
    for index, keypoint_type in enumerate(types):
        if keypoint_type is None or (isinstance(keypoint_type, (float, np.floating)) and np.isnan(keypoint_type)):
            continue
        point2d = None
        x2_val = _item(x2, index)
        y2_val = _item(y2, index)
        if x2_val is not None and y2_val is not None:
            o2_val = _item(o2, index)
            point2d = Keypoint2d(
                Vec2d(float(x2_val), float(y2_val)),
                KeypointVisibility(bool(o2_val) if o2_val is not None else False),
            )
        point3d = None
        x3_val = _item(x3, index)
        y3_val = _item(y3, index)
        z3_val = _item(z3, index)
        if x3_val is not None and y3_val is not None and z3_val is not None:
            o3_val = _item(o3, index)
            point3d = Keypoint3d(
                KeypointVisibility(bool(o3_val) if o3_val is not None else False),
                Vec3d(float(x3_val), float(y3_val), float(z3_val)),
            )
        keypoints.append(CameraKeypoint(KeypointType(int(keypoint_type)), point2d, point3d))
    return CameraKeypoints(keypoints)


def _lidar_keypoints(row: dict | None) -> LaserKeypoints:
    if row is None:
        return LaserKeypoints()
    component = "LiDARHumanKeypointsComponent"
    prefix = "lidar_keypoints[*]"
    types = _value(row, component, f"{prefix}.type", [])
    xs = _value(row, component, f"{prefix}.keypoint_3d.location_m.x", [])
    ys = _value(row, component, f"{prefix}.keypoint_3d.location_m.y", [])
    zs = _value(row, component, f"{prefix}.keypoint_3d.location_m.z", [])
    occluded = _value(row, component, f"{prefix}.keypoint_3d.visibility.is_occluded", [])
    keypoints = []
    for index, keypoint_type in enumerate(types):
        if keypoint_type is None or (isinstance(keypoint_type, (float, np.floating)) and np.isnan(keypoint_type)):
            continue
        x_val = _item(xs, index)
        y_val = _item(ys, index)
        z_val = _item(zs, index)
        o_val = _item(occluded, index)
        location = (
            Vec3d(float(x_val), float(y_val), float(z_val))
            if x_val is not None and y_val is not None and z_val is not None
            else None
        )
        keypoints.append(
            LaserKeypoint(
                KeypointType(int(keypoint_type)),
                Keypoint3d(KeypointVisibility(bool(o_val) if o_val is not None else False), location),
            )
        )
    return LaserKeypoints(keypoints)


def _object_counts(row: dict, field: str) -> list[ObjectCount]:
    component = "StatsComponent"
    types = _value(row, component, f"{field}.types", [])
    counts = _value(row, component, f"{field}.counts", [])
    return [ObjectCount(Type(int(object_type)), int(count)) for object_type, count in zip(types, counts)]


def _context(
    segment_name: str,
    stats_row: dict,
    camera_calibrations: list[CameraCalibration],
    lidar_calibrations: list[LaserCalibration],
) -> Context:
    return Context(
        name=segment_name,
        camera_calibrations=camera_calibrations,
        laser_calibrations=lidar_calibrations,
        stats=Stats(
            laser_object_counts=_object_counts(stats_row, "lidar_object_counts"),
            camera_object_counts=_object_counts(stats_row, "camera_object_counts"),
            time_of_day=str(_value(stats_row, "StatsComponent", "time_of_day", "")),
            location=str(_value(stats_row, "StatsComponent", "location", "")),
            weather=str(_value(stats_row, "StatsComponent", "weather", "")),
        ),
    )


def _camera_calibrations(rows: list[dict]) -> list[CameraCalibration]:
    component = "CameraCalibrationComponent"
    intrinsic_fields = ("f_u", "f_v", "c_u", "c_v", "k1", "k2", "p1", "p2", "k3")
    return [
        CameraCalibration(
            name=CameraName(int(row[_CAMERA])),
            intrinsic=[float(_value(row, component, f"intrinsic.{field}", 0.0)) for field in intrinsic_fields],
            extrinsic=_transform(row, component, "extrinsic"),
            width=int(_value(row, component, "width", 0)),
            height=int(_value(row, component, "height", 0)),
            rolling_shutter_direction=RollingShutterReadOutDirection(
                int(_value(row, component, "rolling_shutter_direction", 0))
            ),
        )
        for row in sorted(rows, key=lambda item: item[_CAMERA])
    ]


def _lidar_calibrations(rows: list[dict]) -> list[LaserCalibration]:
    component = "LiDARCalibrationComponent"
    return [
        LaserCalibration(
            name=LaserName(int(row[_LASER])),
            beam_inclinations=list(_value(row, component, "beam_inclination.values", [])),
            beam_inclination_min=float(_value(row, component, "beam_inclination.min", 0.0)),
            beam_inclination_max=float(_value(row, component, "beam_inclination.max", 0.0)),
            extrinsic=_transform(row, component, "extrinsic"),
        )
        for row in sorted(rows, key=lambda item: item[_LASER])
    ]


def _segmentation(row: dict | None) -> CameraSegmentationLabel:
    if row is None:
        return CameraSegmentationLabel(0, b"", [], "", b"")
    component = "CameraSegmentationLabelComponent"
    locals_ = _value(row, component, "instance_id_to_global_id_mapping.local_instance_ids", [])
    globals_ = _value(row, component, "instance_id_to_global_id_mapping.global_instance_ids", [])
    tracked = _value(row, component, "instance_id_to_global_id_mapping.is_tracked", [])
    mappings = []
    for index, (local, global_) in enumerate(zip(locals_, globals_)):
        is_tracked = _item(tracked, index)
        mappings.append(
            InstanceIDToGlobalIDMapping(
                int(local),
                int(global_),
                bool(is_tracked) if is_tracked is not None else False,
            )
        )
    return CameraSegmentationLabel(
        panoptic_label_divisor=int(_value(row, component, "panoptic_label_divisor", 0)),
        panoptic_label=bytes(_value(row, component, "panoptic_label", b"")),
        instance_id_to_global_id_mapping=mappings,
        sequence_id=str(_value(row, component, "sequence_id", "")),
        num_cameras_covered=bytes(_value(row, component, "num_cameras_covered", b"")),
    )


def _images(rows: list[dict], segmentation: dict[tuple, dict]) -> list[CameraImage]:
    component = "CameraImageComponent"
    images = []
    for row in sorted(rows, key=lambda item: item[_CAMERA]):
        camera_name = int(row[_CAMERA])
        images.append(
            CameraImage(
                name=CameraName(camera_name),
                image=bytes(_value(row, component, "image", b"")),
                pose=_transform(row, component, "pose"),
                velocity=Velocity(
                    v_x=float(_value(row, component, "velocity.linear_velocity.x", 0.0)),
                    v_y=float(_value(row, component, "velocity.linear_velocity.y", 0.0)),
                    v_z=float(_value(row, component, "velocity.linear_velocity.z", 0.0)),
                    w_x=float(_value(row, component, "velocity.angular_velocity.x", 0.0)),
                    w_y=float(_value(row, component, "velocity.angular_velocity.y", 0.0)),
                    w_z=float(_value(row, component, "velocity.angular_velocity.z", 0.0)),
                ),
                pose_timestamp=float(_value(row, component, "pose_timestamp", 0.0)),
                shutter=float(_value(row, component, "rolling_shutter_params.shutter", 0.0)),
                camera_trigger_time=float(_value(row, component, "rolling_shutter_params.camera_trigger_time", 0.0)),
                camera_readout_done_time=float(
                    _value(row, component, "rolling_shutter_params.camera_readout_done_time", 0.0)
                ),
                camera_segmentation_label=_segmentation(segmentation.get((camera_name,))),
            )
        )
    return images


def _range_image(
    lidar_row: dict,
    projection_row: dict | None,
    pose_row: dict | None,
    segmentation_row: dict | None,
    return_number: int,
) -> RangeImage:
    field = f"range_image_return{return_number}"
    return RangeImage(
        values=_reshape(lidar_row, "LiDARComponent", field, dtype=np.float32),
        camera_projection=_reshape(projection_row, "LiDARCameraProjectionComponent", field, dtype=np.int32),
        pose=(
            _reshape(pose_row, "LiDARPoseComponent", "range_image_return1", dtype=np.float32)
            if return_number == 1
            else None
        ),
        segmentation_label=_reshape(segmentation_row, "LiDARSegmentationLabelComponent", field, dtype=np.int32),
    )


def _lasers(
    rows: list[dict],
    projections: dict[tuple, dict],
    poses: dict[tuple, dict],
    segmentations: dict[tuple, dict],
) -> list[Laser]:
    lasers = []
    for row in sorted(rows, key=lambda item: item[_LASER]):
        laser_name = int(row[_LASER])
        key = (laser_name,)
        lasers.append(
            Laser(
                name=LaserName(laser_name),
                ri_return1=_range_image(row, projections.get(key), poses.get(key), segmentations.get(key), 1),
                ri_return2=_range_image(row, projections.get(key), poses.get(key), segmentations.get(key), 2),
            )
        )
    return lasers


def _most_visible_camera_name(synced_row: dict | None) -> str:
    if synced_row is None:
        return ""
    raw = _value(synced_row, "LiDARCameraSyncedBoxComponent", "most_visible_camera_name", 0)
    if isinstance(raw, str):
        return "" if raw == CameraName.UNKNOWN.name else raw
    camera = CameraName(int(raw))
    return "" if camera == CameraName.UNKNOWN else camera.name


def _laser_labels(
    rows: list[dict],
    synced: dict[tuple, dict],
    keypoints: dict[tuple, dict],
) -> list[Label]:
    component = "LiDARBoxComponent"
    labels = []
    for row in rows:
        object_id = str(row[_LASER_OBJECT])
        detection, tracking = _difficulty(row, component)
        synced_row = synced.get((object_id,))
        labels.append(
            Label(
                box=_box3d(row, component),
                metadata=_metadata(row, component),
                type=Type(int(_value(row, component, "type", 0))),
                id=object_id,
                detection_difficulty_level=detection,
                tracking_difficulty_level=tracking,
                num_lidar_points_in_box=int(_value(row, component, "num_lidar_points_in_box", 0)),
                num_top_lidar_points_in_box=int(_value(row, component, "num_top_lidar_points_in_box", 0)),
                laser_keypoints=_lidar_keypoints(keypoints.get((object_id,))),
                most_visible_camera_name=_most_visible_camera_name(synced_row),
                camera_synced_box=(
                    _box3d(synced_row, "LiDARCameraSyncedBoxComponent", "camera_synced_box")
                    if synced_row is not None
                    else None
                ),
            )
        )
    return labels


def _camera_labels(
    rows: list[dict],
    associations: dict[tuple, dict],
    keypoints: dict[tuple, dict],
) -> list[CameraLabels]:
    grouped = defaultdict(list)
    component = "CameraBoxComponent"
    for row in rows:
        camera_name = int(row[_CAMERA])
        object_id = str(row[_CAMERA_OBJECT])
        detection, tracking = _difficulty(row, component)
        association_row = associations.get((camera_name, object_id))
        grouped[camera_name].append(
            Label(
                box=_box2d(row, component),
                metadata=Metadata(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                type=Type(int(_value(row, component, "type", 0))),
                id=object_id,
                detection_difficulty_level=detection,
                tracking_difficulty_level=tracking,
                num_lidar_points_in_box=0,
                num_top_lidar_points_in_box=0,
                camera_keypoints=_camera_keypoints(keypoints.get((camera_name, object_id))),
                association=(Association(str(association_row[_LASER_OBJECT])) if association_row is not None else None),
            )
        )
    return [CameraLabels(CameraName(name), grouped[name]) for name in sorted(grouped)]


def _projected_labels(rows: list[dict]) -> list[CameraLabels]:
    grouped = defaultdict(list)
    component = "ProjectedLiDARBoxComponent"
    for row in rows:
        camera_name = int(row[_CAMERA])
        object_id = str(row[_LASER_OBJECT])
        grouped[camera_name].append(
            Label(
                box=_box2d(row, component),
                metadata=Metadata(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                type=Type(int(_value(row, component, "type", 0))),
                id=f"{object_id}_{CameraName(camera_name).name}",
                detection_difficulty_level=DifficultyLevel.UNKNOWN,
                tracking_difficulty_level=DifficultyLevel.UNKNOWN,
                num_lidar_points_in_box=0,
                num_top_lidar_points_in_box=0,
            )
        )
    return [CameraLabels(CameraName(name), grouped[name]) for name in sorted(grouped)]


def _points(lasers: list[Laser], calibrations: list[LaserCalibration], frame_pose: np.ndarray) -> list[np.ndarray]:
    calibration_by_name = {calibration.name: calibration for calibration in calibrations}
    points = []
    for laser in lasers:
        range_image = laser.ri_return1.values
        calibration = calibration_by_name[laser.name]
        if range_image is None:
            points.append(np.empty((0, 3), dtype=np.float32))
            continue
        inclinations = beam_inclinations(
            range_image.shape[0],
            calibration.beam_inclinations,
            calibration.beam_inclination_min,
            calibration.beam_inclination_max,
        )
        pixel_pose = laser.ri_return1.pose if laser.name == LaserName.TOP else None
        points.append(
            range_image_to_point_cloud(
                range_image,
                calibration.extrinsic,
                inclinations,
                pixel_pose=pixel_pose,
                frame_pose=frame_pose if pixel_pose is not None else None,
            )
        )
    return points


def _convert_sequence(
    split_path: pathlib.Path,
    pose_path: pathlib.Path,
    simplified: bool,
    *,
    output_path: pathlib.Path | None = None,
    start_index: int = 0,
) -> Iterator[Frame | SimplifiedFrame | None]:
    filename = pose_path.name
    vehicle_pose_rows = sorted(
        _read_rows(split_path, "vehicle_pose", filename, required=True),
        key=lambda row: row[_TIMESTAMP],
    )
    if output_path is not None and all(
        frame_exists(output_path, start_index + offset) for offset in range(len(vehicle_pose_rows))
    ):
        for _ in vehicle_pose_rows:
            yield None
        return

    stats_rows = _group_timestamp(_read_rows(split_path, "stats", filename, required=True))
    camera_calibrations = _camera_calibrations(
        _read_rows(split_path, "camera_calibration", filename, required=not simplified)
    )
    lidar_calibrations = _lidar_calibrations(_read_rows(split_path, "lidar_calibration", filename, required=True))

    required_components = {"lidar"}
    if simplified:
        components = (
            "lidar",
            "lidar_pose",
            "lidar_box",
            "lidar_camera_synced_box",
            "lidar_hkp",
        )
    else:
        required_components.add("camera_image")
        components = (
            "camera_image",
            "camera_segmentation",
            "camera_box",
            "camera_to_lidar_box_association",
            "camera_hkp",
            "lidar",
            "lidar_camera_projection",
            "lidar_pose",
            "lidar_segmentation",
            "lidar_box",
            "lidar_camera_synced_box",
            "lidar_hkp",
            "projected_lidar_box",
        )
    large_components = {"camera_image", "lidar", "lidar_camera_projection", "lidar_pose", "lidar_segmentation"}
    readers = {
        component: _TimestampReader(
            split_path,
            component,
            filename,
            required=component in required_components,
            batch_size=5 if component in large_components else 1024,
        )
        for component in components
    }

    for offset, pose_row in enumerate(vehicle_pose_rows):
        if output_path is not None and frame_exists(output_path, start_index + offset):
            yield None
            continue
        timestamp = int(pose_row[_TIMESTAMP])
        stats_for_frame = stats_rows.get(timestamp)
        if not stats_for_frame:
            raise ValueError(f"Missing stats for frame {timestamp} in {filename}")
        frame_pose = _transform(pose_row, "VehiclePoseComponent", "world_from_vehicle")

        frame_rows = {component: reader.read(timestamp) for component, reader in readers.items()}

        def rows(component: str) -> list[dict]:
            return frame_rows.get(component, [])

        segment_name = str(pose_row["key.segment_context_name"])
        context = _context(segment_name, stats_for_frame[0], camera_calibrations, lidar_calibrations)
        laser_rows = rows("lidar")
        lasers = _lasers(
            laser_rows,
            _index(rows("lidar_camera_projection"), _LASER),
            _index(rows("lidar_pose"), _LASER),
            _index(rows("lidar_segmentation"), _LASER),
        )
        points = _points(lasers, lidar_calibrations, frame_pose)
        laser_labels = _laser_labels(
            rows("lidar_box"),
            _index(rows("lidar_camera_synced_box"), _LASER_OBJECT),
            _index(rows("lidar_hkp"), _LASER_OBJECT),
        )
        if simplified:
            yield SimplifiedFrame(context, timestamp, frame_pose, laser_labels, [], points)
            continue
        yield Frame(
            context=context,
            timestamp_micros=timestamp,
            pose=frame_pose,
            images=_images(
                rows("camera_image"),
                _index(rows("camera_segmentation"), _CAMERA),
            ),
            lasers=lasers,
            laser_labels=laser_labels,
            projected_lidar_labels=_projected_labels(rows("projected_lidar_box")),
            camera_labels=_camera_labels(
                rows("camera_box"),
                _index(rows("camera_to_lidar_box_association"), _CAMERA, _CAMERA_OBJECT),
                _index(rows("camera_hkp"), _CAMERA, _CAMERA_OBJECT),
            ),
            no_label_zones=[],
            points=points,
        )


def generate_parquet_cache(root_path: str | os.PathLike[str], split: str, simplified: bool = False) -> None:
    """Convert one split of the Waymo v2 modular dataset into frame pickles."""
    root_path = pathlib.Path(root_path).expanduser()
    split_path = root_path / split
    pose_path = split_path / "vehicle_pose"
    sequence_paths = sorted(pose_path.glob("*.parquet"))
    if not sequence_paths:
        raise FileNotFoundError(f"No Waymo v2 vehicle-pose Parquet files found in {pose_path}")

    output_path = output_split_path(root_path, split, simplified)
    frame_index = 0
    sequence_lengths = []
    for sequence_path in tqdm.tqdm(sequence_paths, desc=f"Converting {split}"):
        sequence_length = 0
        for frame in _convert_sequence(
            split_path,
            sequence_path,
            simplified,
            output_path=output_path,
            start_index=frame_index,
        ):
            if frame is not None:
                write_frame(output_path, frame_index, frame, compress=True)
            frame_index += 1
            sequence_length += 1
        sequence_lengths.append(sequence_length)
    write_sequence_lengths(output_path, sequence_lengths)
