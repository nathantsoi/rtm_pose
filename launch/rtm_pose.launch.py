from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    input_image_topic = LaunchConfiguration('input_image_topic')
    output_pose_image_topic = LaunchConfiguration('output_pose_image_topic')
    output_markers_topic = LaunchConfiguration('output_markers_topic')
    device = LaunchConfiguration('device')
    pose_model = LaunchConfiguration('pose_model')
    det_model = LaunchConfiguration('det_model')
    vis_threshold = LaunchConfiguration('vis_threshold')
    radius = LaunchConfiguration('radius')
    thickness = LaunchConfiguration('thickness')

    return LaunchDescription([
        DeclareLaunchArgument('input_image_topic', default_value='/logitech_brio/image_rect'),
        DeclareLaunchArgument('output_pose_image_topic', default_value='/rtm_pose/pose_image'),
        DeclareLaunchArgument('output_markers_topic', default_value='/rtm_pose/poses'),
        DeclareLaunchArgument('device', default_value='auto'),
        DeclareLaunchArgument('pose_model', default_value='human'),
        DeclareLaunchArgument('det_model', default_value=''),
        DeclareLaunchArgument('vis_threshold', default_value='0.3'),
        DeclareLaunchArgument('radius', default_value='3'),
        DeclareLaunchArgument('thickness', default_value='1'),
        Node(
            package='rtm_pose',
            executable='rtm_pose_node',
            name='rtm_pose_node',
            output='screen',
            additional_env={'PYTHONNOUSERSITE': '1'},
            parameters=[{
                'input_image_topic': input_image_topic,
                'output_pose_image_topic': output_pose_image_topic,
                'output_markers_topic': output_markers_topic,
                'device': device,
                'pose_model': pose_model,
                'det_model': det_model,
                'vis_threshold': vis_threshold,
                'radius': radius,
                'thickness': thickness,
            }],
        ),
    ])
