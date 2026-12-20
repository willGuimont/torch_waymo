"""
Based on https://github.com/waymo-research/waymo-open-dataset/blob/master/waymo_open_dataset/dataset.proto#L145
"""

import types
import typing
from dataclasses import dataclass, fields, is_dataclass
from enum import IntEnum

import numpy as np

from .label_proto import Label, Polygon2dProto, Type
from .utils import ReversibleIntEnum

T = typing.TypeVar("T")


def fullname(o):
    """
    Get the full name of a class, including module, e.g. 'module.submodule.ClassName'
    :param o: object or class
    :return: full name
    """
    klass = o.__class__
    module = klass.__module__
    if module == "builtins":
        return klass.__qualname__  # avoid outputs like 'builtins.str'
    return module + "." + klass.__qualname__


def _optional_dataclass(annotation) -> type | None:
    """Return the dataclass type if ``annotation`` is ``Dataclass | None``."""
    origin = typing.get_origin(annotation)
    if origin not in (typing.Union, types.UnionType):
        return None
    args = typing.get_args(annotation)
    if type(None) not in args:
        return None
    concrete_types = [member for member in args if member is not type(None)]
    if len(concrete_types) == 1 and is_dataclass(concrete_types[0]):
        return concrete_types[0]
    return None


def from_data(cls: type[T], data) -> T:
    """
    Convert a protobuf message to a dataclass instance.
    Handles nested dataclasses and lists of dataclasses.
    :param cls: the dataclass type to convert to
    :param data: the protobuf message
    :return: the dataclass instance
    """
    try:
        from waymo_open_dataset import dataset_pb2
    except ImportError:
        dataset_pb2 = None

    origin = typing.get_origin(cls)
    if origin in (typing.Union, types.UnionType):
        concrete_types = [member for member in typing.get_args(cls) if member is not type(None)]
        if not concrete_types:
            return data
        return from_data(concrete_types[0], data)

    is_transform_proto = (dataset_pb2 is not None and isinstance(data, dataset_pb2.Transform)) or (
        cls is Transform and hasattr(data, "transform")
    )
    if is_transform_proto:
        values = np.asarray(data.transform, dtype=np.float64)
        if values.size == 0:
            return np.zeros((4, 4), dtype=np.float64)
        return values.reshape((4, 4))
    if isinstance(cls, list) or origin is list:
        if isinstance(cls, list):
            element_type = cls[0]
        else:
            element_type = typing.get_args(cls)[0]
        return [from_data(element_type, d) for d in data]

    if isinstance(cls, type) and issubclass(cls, IntEnum):
        try:
            return cls(data)
        except ValueError:
            return data

    if not is_dataclass(cls):
        return data

    attributes = {}
    has_field = getattr(data, "HasField", None)
    for field in fields(cls):
        if hasattr(data, field.name):
            if callable(has_field) and _optional_dataclass(field.type) is not None:
                try:
                    if not has_field(field.name):
                        attributes[field.name] = None
                        continue
                except ValueError:
                    pass
            field_data = getattr(data, field.name)
            attributes[field.name] = from_data(field.type, field_data)

    return cls(**attributes)


Transform = np.ndarray


class CameraName(ReversibleIntEnum):
    """
    Camera names as per the Waymo dataset specification.
    """

    UNKNOWN = 0
    FRONT = 1
    FRONT_LEFT = 2
    FRONT_RIGHT = 3
    SIDE_LEFT = 4
    SIDE_RIGHT = 5


class LaserName(ReversibleIntEnum):
    """
    Laser names as per the Waymo dataset specification.
    """

    UNKNOWN = 0
    TOP = 1
    FRONT = 2
    SIDE_LEFT = 3
    SIDE_RIGHT = 4
    REAR = 5


@dataclass
class Velocity:
    """
    Velocity of the sensor in the vehicle frame.
    """

    # velocity in m/s
    v_x: float
    v_y: float
    v_z: float

    # angular velocity in rad/s
    w_x: float
    w_y: float
    w_z: float


class RollingShutterReadOutDirection(ReversibleIntEnum):
    """
    Rolling shutter readout direction as per the Waymo dataset specification.
    """

    UNKNOWN = 0
    TOP_TO_BOTTOM = 1
    LEFT_TO_RIGHT = 2
    BOTTOM_TO_TOP = 3
    RIGHT_TO_LEFT = 4
    GLOBAL_SHUTTER = 5


@dataclass
class CameraCalibration:
    """
    Camera calibration parameters.
    """

    name: CameraName
    # 1d Array of [f_u, f_v, c_u, c_v, k{1, 2}, p{1, 2}, k{3}], follows the same definition as OpenCV
    intrinsic: list[float]
    extrinsic: Transform
    width: int
    height: int
    rolling_shutter_direction: RollingShutterReadOutDirection


@dataclass
class LaserCalibration:
    """
    Laser calibration parameters.
    """

    name: LaserName
    beam_inclinations: list[float]
    beam_inclination_min: float
    beam_inclination_max: float
    extrinsic: Transform


@dataclass
class ObjectCount:
    """
    Object count for a specific type.
    """

    type: Type
    count: int


@dataclass
class Stats:
    """
    Dataset statistics for the context.
    """

    laser_object_counts: list[ObjectCount]
    camera_object_counts: list[ObjectCount]
    time_of_day: str
    location: str
    weather: str


@dataclass
class Context:
    """
    Context information for the sequence.
    """

    name: str
    camera_calibrations: list[CameraCalibration]
    laser_calibrations: list[LaserCalibration]
    stats: Stats


@dataclass
class RangeImage:
    """
    Range image and associated data from either Waymo source format.

    Waymo v2 Parquet conversion populates the decoded ``values``, projection,
    pose, flow, and segmentation arrays. Legacy v1 TFRecord conversion retains
    the original compressed payloads.

    *_compressed fields are compressed using Zlib, decompress using:
    val = ZlibDecompress(range_image_compressed)
    """

    range_image_compressed: bytes | np.ndarray | None = None
    camera_projection_compressed: bytes | np.ndarray | None = None
    range_image_pose_compressed: bytes | np.ndarray | None = None
    range_image_flow_compressed: bytes | np.ndarray | None = None
    segmentation_label_compressed: bytes | np.ndarray | None = None
    values: np.ndarray | None = None
    camera_projection: np.ndarray | None = None
    pose: np.ndarray | None = None
    flow: np.ndarray | None = None
    segmentation_label: np.ndarray | None = None


@dataclass
class InstanceIDToGlobalIDMapping:
    """
    Mapping from local instance ID to global instance ID.
    """

    local_instance_id: int
    global_instance_id: int
    is_tracked: bool


@dataclass
class CameraSegmentationLabel:
    """
    Camera segmentation label information.
    """

    panoptic_label_divisor: int
    panoptic_label: bytes | np.ndarray
    instance_id_to_global_id_mapping: list[InstanceIDToGlobalIDMapping]
    sequence_id: str
    num_cameras_covered: bytes | np.ndarray = b""


@dataclass
class CameraImage:
    """
    Camera image and associated data.
    """

    name: CameraName
    image: bytes
    pose: Transform
    velocity: Velocity
    pose_timestamp: float
    shutter: float
    camera_trigger_time: float
    camera_readout_done_time: float
    camera_segmentation_label: CameraSegmentationLabel


@dataclass
class CameraLabels:
    """
    Labels associated with a camera.
    """

    name: CameraName
    labels: list[Label]


@dataclass
class Laser:
    """
    Laser data and associated range images.
    """

    name: LaserName
    ri_return1: RangeImage
    ri_return2: RangeImage


@dataclass
class Frame:
    """
    A single frame of data in the Waymo dataset.
    """

    context: Context
    timestamp_micros: int
    pose: Transform
    images: list[CameraImage]
    lasers: list[Laser]
    laser_labels: list[Label]
    projected_lidar_labels: list[CameraLabels]
    camera_labels: list[CameraLabels]
    no_label_zones: list[Polygon2dProto]
    # Empty if not computed
    points: list[np.ndarray] | None = None
