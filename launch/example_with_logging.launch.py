#!/usr/bin/env python3

import os

from launch import LaunchDescription
from launch.actions import (
    IncludeLaunchDescription,
    ExecuteProcess,
    RegisterEventHandler,
    DeclareLaunchArgument,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.event_handlers import OnProcessStart
from launch.substitutions import LaunchConfiguration

from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    # ---- Launch arguments (can be overridden from external launch/CLI) ----
    window_size_arg = DeclareLaunchArgument(
        'window_size',
        default_value='7',
        description='Sliding window size for causal Savitzky-Golay fit',
    )
    poly_order_arg = DeclareLaunchArgument(
        'poly_order',
        default_value='2',
        description='Polynomial order for causal Savitzky-Golay fit',
    )
    fcutoff_arg = DeclareLaunchArgument(
        'fcutoff_hz',
        default_value='5.0',
        description='Velocity low-pass cutoff frequency (Hz) for ZED skeleton kinematics (<=0 disables)',
    )
    acc_cutoff_arg = DeclareLaunchArgument(
        'acc_cutoff_hz',
        default_value='5.0',
        description='Acceleration low-pass cutoff frequency (Hz) for ZED skeleton kinematics (<=0 disables)',
    )
    max_gap_sec_arg = DeclareLaunchArgument(
        'max_gap_sec',
        default_value='0.25',
        description='Reset history and LPF state after dropout longer than this (s)',
    )
    max_jump_m_arg = DeclareLaunchArgument(
        'max_jump_m',
        default_value='0.35',
        description='Reset history and LPF state after single-step jump larger than this (m)',
    )

    output_csv_arg = DeclareLaunchArgument(
        'output_csv',
        default_value=(
            '/home/nyquist/projects/cells_ws/src/zed_skeleton_kinematics/'
            'csv_files/skeleton_vectors.csv'
        ),
        description='Output CSV path for skeleton vectors',
    )
    enable_skeleton_logging_arg = DeclareLaunchArgument(
        'enable_skeleton_logging',
        default_value='false',
        description='Enable skeleton logging in ZED launch file',
    )

    # test_path_arg = DeclareLaunchArgument(
    #     'test_path',
    #     default_value='/home/nyquist/projects/python/cbf_python_ws/src/cbf_python/cbf_python/resullts',
    #     description='Path for trajectory_logger_node test_path parameter',
    # )

    # Use LaunchConfiguration for those args
    window_size = LaunchConfiguration('window_size')
    poly_order = LaunchConfiguration('poly_order')
    fcutoff = LaunchConfiguration('fcutoff_hz')
    acc_cutoff = LaunchConfiguration('acc_cutoff_hz')
    max_gap_sec = LaunchConfiguration('max_gap_sec')
    max_jump_m = LaunchConfiguration('max_jump_m')
    output_csv = LaunchConfiguration('output_csv')
    enable_skeleton_logging = LaunchConfiguration('enable_skeleton_logging')
    # test_path = LaunchConfiguration('test_path')
    # cbf_script = LaunchConfiguration('cbf_script')

    # ---- 1) Included ZED launch file ----
    # ros2 launch zed_skeleton_kinematics zed_skeleton_kinematics_logging.launch.py ...
    zed_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory('zed_skeleton_kinematics'),
                'launch',
                'zed_skeleton_kinematics_logging.launch.py',
            )
        ),
        launch_arguments={
            'window_size': window_size,
            'poly_order': poly_order,
            'fcutoff_hz': fcutoff,
            'acc_cutoff_hz': acc_cutoff,
            'max_gap_sec': max_gap_sec,
            'max_jump_m': max_jump_m,
            'output_csv': output_csv,
            'enable_skeleton_logging': enable_skeleton_logging,
        }.items(),
    )
    # ---- 3) python run_cbf_optimal ----
    cbf_process = ExecuteProcess(
        cmd=['python3', '-m', 'cbf_python.examples.run_cbf_optimal'],
        output='screen',
    )

    # Start #3 when #2 (trajectory_logger_node) starts
    # start_cbf_when_traj_starts = RegisterEventHandler(
    #     OnProcessStart(
    #         target_action=traj_logger,
    #         on_start=[cbf_process],
    #     )
    # )

    # ---- Build LaunchDescription ----
    ld = LaunchDescription()
    ld.add_action(window_size_arg)
    ld.add_action(poly_order_arg)
    ld.add_action(fcutoff_arg)
    ld.add_action(acc_cutoff_arg)
    ld.add_action(max_gap_sec_arg)
    ld.add_action(max_jump_m_arg)
    ld.add_action(output_csv_arg)
    ld.add_action(enable_skeleton_logging_arg)
    # ld.add_action(test_path_arg)
    ld.add_action(cbf_process)
    ld.add_action(zed_launch)

    return ld
