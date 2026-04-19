#!/usr/bin/env python3

from typing import Any, Dict, List, Optional

import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from visualization_msgs.msg import Marker, MarkerArray

try:
    import torch
except ImportError:
    torch = None

try:
    from mmpose.apis import MMPoseInferencer
    MMPOSE_IMPORT_ERROR = None
except ImportError as exc:
    MMPoseInferencer = None
    MMPOSE_IMPORT_ERROR = exc


class RTMPoseNode(Node):
    def __init__(self) -> None:
        super().__init__('rtm_pose_node')

        self.declare_parameter('input_image_topic', '/logitech_brio/image_rect')
        self.declare_parameter('output_pose_image_topic', '/rtm_pose/pose_image')
        self.declare_parameter('output_markers_topic', '/rtm_pose/poses')
        self.declare_parameter('device', 'auto')
        self.declare_parameter('pose_model', 'human')
        self.declare_parameter('det_model', '')
        self.declare_parameter('vis_threshold', 0.3)
        self.declare_parameter('radius', 3)
        self.declare_parameter('thickness', 1)

        self.input_image_topic = str(self.get_parameter('input_image_topic').value)
        self.output_pose_image_topic = str(self.get_parameter('output_pose_image_topic').value)
        self.output_markers_topic = str(self.get_parameter('output_markers_topic').value)
        self.device = self._resolve_device(str(self.get_parameter('device').value))
        self.pose_model = str(self.get_parameter('pose_model').value)
        self.det_model = str(self.get_parameter('det_model').value).strip()
        self.vis_threshold = float(self.get_parameter('vis_threshold').value)
        self.radius = int(self.get_parameter('radius').value)
        self.thickness = int(self.get_parameter('thickness').value)

        if MMPoseInferencer is None:
            raise RuntimeError(
                'mmpose runtime dependencies are unavailable in the ROS2 environment: '
                f'{MMPOSE_IMPORT_ERROR}'
            )

        self.get_logger().info(
            f'Initializing RTMPose inferencer: pose_model={self.pose_model}, '
            f'det_model={self.det_model or "default"}, device={self.device}'
        )

        inferencer_kwargs: Dict[str, Any] = {
            'pose2d': self.pose_model,
            'device': self.device,
        }
        if self.det_model:
            inferencer_kwargs['det_model'] = self.det_model

        try:
            self.inferencer = MMPoseInferencer(**inferencer_kwargs)
        except ModuleNotFoundError as exc:
            if 'mmcv._ext' in str(exc):
                raise RuntimeError(
                    'RTMPose requires full mmcv ops for the selected model stack. '
                    'Install OpenMMLab runtime deps in container, e.g. '\
                    'pip3 install -U openmim && mim install "mmcv>=2.0.0rc4,<2.1.0".'
                ) from exc
            raise
        self.bridge = CvBridge()

        image_pub_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=QoSReliabilityPolicy.RELIABLE,
        )
        self.pub_vis = self.create_publisher(Image, self.output_pose_image_topic, image_pub_qos)
        self.pub_markers = self.create_publisher(MarkerArray, self.output_markers_topic, 10)

        self.sub_image = self.create_subscription(
            Image,
            self.input_image_topic,
            self.image_callback,
            qos_profile_sensor_data,
        )

        self.get_logger().info(
            f'RTMPose node ready. Subscribed to {self.input_image_topic}; '
            f'publishing image={self.output_pose_image_topic}, markers={self.output_markers_topic}'
        )

    def _resolve_device(self, requested: str) -> str:
        if requested and requested != 'auto':
            return requested

        if torch is not None and torch.cuda.is_available():
            return 'cuda'

        return 'cpu'

    def image_callback(self, msg: Image) -> None:
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:
            self.get_logger().warn(f'cv_bridge conversion failed: {exc}')
            return

        try:
            result = next(
                self.inferencer(
                    cv_image,
                    return_vis=True,
                    show_progress=False,
                    radius=self.radius,
                    thickness=self.thickness,
                    kpt_thr=self.vis_threshold,
                )
            )
        except Exception as exc:
            self.get_logger().warn(f'RTMPose inference failed on frame: {exc}')
            return

        vis_image = self._extract_visualization(result)
        if vis_image is not None:
            try:
                vis_msg = self.bridge.cv2_to_imgmsg(vis_image, encoding='bgr8')
                vis_msg.header = msg.header
                self.pub_vis.publish(vis_msg)
            except Exception as exc:
                self.get_logger().warn(f'Failed to publish visualization image: {exc}')

        predictions = result.get('predictions', []) if isinstance(result, dict) else []
        selection_count = len(self._normalize_prediction_people(predictions))
        self.get_logger().info(f'Inference: {selection_count} selections')
        marker_array = self._predictions_to_markers(predictions, msg.header.frame_id)
        self.pub_markers.publish(marker_array)

    def _extract_visualization(self, result: Dict[str, Any]) -> Optional[np.ndarray]:
        vis_list = result.get('visualization', []) if isinstance(result, dict) else []
        if not vis_list:
            return None

        vis_image = vis_list[0]
        if vis_image is None:
            return None

        if isinstance(vis_image, np.ndarray):
            if vis_image.ndim == 3 and vis_image.shape[2] == 3:
                # MMPose commonly returns RGB for visualization output.
                return cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
            return vis_image

        return None

    def _predictions_to_markers(self, predictions: List[Any], frame_id: str) -> MarkerArray:
        marker_array = MarkerArray()
        clear_marker = Marker()
        clear_marker.header.frame_id = frame_id or 'map'
        clear_marker.ns = 'rtm_pose_keypoints'
        clear_marker.id = 0
        clear_marker.action = Marker.DELETEALL
        marker_array.markers.append(clear_marker)

        marker_id = 1
        for person_idx, person in enumerate(self._normalize_prediction_people(predictions)):
            keypoints = person.get('keypoints', [])
            scores = person.get('keypoint_scores', [])
            for keypoint_idx, point in enumerate(keypoints):
                score = scores[keypoint_idx] if keypoint_idx < len(scores) else 1.0
                if score < self.vis_threshold or len(point) < 2:
                    continue

                marker = Marker()
                marker.header.frame_id = frame_id or 'map'
                marker.ns = 'rtm_pose_keypoints'
                marker.id = marker_id
                marker_id += 1
                marker.type = Marker.SPHERE
                marker.action = Marker.ADD
                marker.pose.position.x = float(point[0])
                marker.pose.position.y = float(point[1])
                marker.pose.position.z = 0.0
                marker.pose.orientation.w = 1.0
                marker.scale.x = 5.0
                marker.scale.y = 5.0
                marker.scale.z = 5.0
                marker.color.a = 0.85
                marker.color.r = 0.1
                marker.color.g = 0.9
                marker.color.b = 0.2
                marker.text = f'p{person_idx}_k{keypoint_idx}'
                marker_array.markers.append(marker)

        return marker_array

    def _normalize_prediction_people(self, predictions: List[Any]) -> List[Dict[str, Any]]:
        if not predictions:
            return []

        first = predictions[0]
        if isinstance(first, list):
            people = first
        else:
            people = predictions

        return [p for p in people if isinstance(p, dict)]


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node: Optional[RTMPoseNode] = None
    try:
        node = RTMPoseNode()
        rclpy.spin(node)
    except Exception as exc:
        if node is not None:
            node.get_logger().error(f'RTMPose node failed: {exc}')
        else:
            print(f'RTMPose node failed before startup: {exc}')
        raise
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
