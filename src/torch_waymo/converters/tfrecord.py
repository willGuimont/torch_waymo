import os
import pathlib

import tqdm

from torch_waymo.converters.common import frame_exists, output_split_path, write_frame, write_sequence_lengths
from torch_waymo.dataset import SimplifiedFrame
from torch_waymo.protocol import dataset_proto
from torch_waymo.protocol.dataset_proto import Frame


def generate_tfrecord_cache(root_path: str | os.PathLike[str], split: str, simplified: bool = False) -> None:
    try:
        import tensorflow as tf
        from waymo_open_dataset import dataset_pb2 as open_dataset
        from waymo_open_dataset.utils import frame_utils
    except ImportError as error:
        raise ImportError(
            "TFRecord conversion requires Python 3.10 and the 'waymo-v1' extra: uv sync --python 3.10 --extra waymo-v1"
        ) from error

    root = pathlib.Path(root_path).expanduser()
    split_path = root / split
    if not split_path.is_dir():
        raise FileNotFoundError(f"Split directory does not exist: {split_path}")
    sequence_paths = sorted(path for path in split_path.glob("*.tfrecord") if path.is_file())
    if not sequence_paths:
        raise FileNotFoundError(f"No TFRecord files found in {split_path}")

    output_path = output_split_path(root, split, simplified)
    frame_index = 0
    sequence_lengths = []
    for sequence_path in tqdm.tqdm(sequence_paths, desc=f"Converting {split}"):
        sequence = tf.data.TFRecordDataset(str(sequence_path), compression_type="")
        sequence_length = 0
        for data in sequence:
            if not frame_exists(output_path, frame_index):
                proto = open_dataset.Frame()
                proto.ParseFromString(data.numpy())
                frame = dataset_proto.from_data(Frame, proto)
                range_images, camera_projections, _, top_pose = frame_utils.parse_range_image_and_camera_projection(
                    proto
                )
                points, _ = frame_utils.convert_range_image_to_point_cloud(
                    proto, range_images, camera_projections, top_pose
                )
                frame.points = points
                if simplified:
                    frame = SimplifiedFrame(
                        frame.context,
                        frame.timestamp_micros,
                        frame.pose,
                        frame.laser_labels,
                        frame.no_label_zones,
                        frame.points,
                    )
                write_frame(output_path, frame_index, frame)
            frame_index += 1
            sequence_length += 1
        sequence_lengths.append(sequence_length)
    write_sequence_lengths(output_path, sequence_lengths)
