#!/usr/bin/env python3
"""
RAS 598 Assignment 3 - Robot Localization
3D Discrete Bayes Filter (Histogram Filter)
State space: (x, y, theta) over 80x80x36 grid
"""
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry, Path, OccupancyGrid
from marker_msgs.msg import MarkerDetection
from geometry_msgs.msg import PoseStamped
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA
import numpy as np
from scipy.ndimage import gaussian_filter
from tf_transformations import euler_from_quaternion
import re
import os


class BayesFilter3D(Node):
    def __init__(self, world_file_path):
        super().__init__('bayes_filter_3d_node')

        # CONFIGURATION
        self.world_size = 16.0
        self.resolution = 0.2
        self.theta_res  = 10

        self.grid_dim  = int(self.world_size / self.resolution)  # 80
        self.theta_dim = int(360 / self.theta_res)               # 36

        # Noise parameters
        self.sigma_xy      = 0.8
        self.sigma_theta   = 0.8
        self.sigma_range   = 0.5
        self.sigma_bearing = 8.0

        # ROS PUBLISHERS
        self.costmap_pub   = self.create_publisher(OccupancyGrid, 'viz/belief_costmap', 10)
        self.landmark_pub  = self.create_publisher(MarkerArray,   'viz/landmarks',       10)
        self.gt_path_pub   = self.create_publisher(Path,          'viz/gt_path',         10)
        self.odom_path_pub = self.create_publisher(Path,          'viz/odom_path',       10)

        self.gt_path_msg   = Path()
        self.gt_path_msg.header.frame_id   = 'map'
        self.odom_path_msg = Path()
        self.odom_path_msg.header.frame_id = 'map'

        # FILTER STATE
        self.landmarks    = self._parse_world_file(world_file_path)
        self.initial_pose = [-7.0, -7.0, 90.0]

        self.odom_x  = self.initial_pose[0]
        self.odom_y  = self.initial_pose[1]
        self.odom_th = np.radians(self.initial_pose[2])

        self.initialize_belief(pose=self.initial_pose)
        self.last_odom_pose = None

        # SUBSCRIPTIONS
        self.create_subscription(Odometry,        '/odom',         self.odom_callback,     10)
        self.create_subscription(Odometry,        '/ground_truth', self.gt_callback,        10)
        self.create_subscription(MarkerDetection, '/fiducials',    self._fiducial_callback, 10)

        self.create_timer(1.0, self._publish_landmarks)

        self.get_logger().info("--- Landmark Locations ---")
        for tid, pos in self.landmarks.items():
            lx, ly = pos
            self.get_logger().info(f"ID {tid}: x={lx:.2f}, y={ly:.2f}")
        self.get_logger().info("---------------------------")

    # =========================================================================
    # UTILITY & VISUALIZATION
    # =========================================================================
    def _parse_world_file(self, path):
        found = {}
        if not os.path.exists(path):
            return found
        with open(path, 'r') as f:
            content = f.read()
        block_pattern = re.compile(r'my_block\s*\((.*?)\)', re.DOTALL)
        pose_pattern  = re.compile(r'pose\s*\[\s*([-\d.]+)\s+([-\d.]+)')
        id_pattern    = re.compile(r'fiducial_return\s+(\d+)')
        for block_content in block_pattern.findall(content):
            p_match  = pose_pattern.search(block_content)
            id_match = id_pattern.search(block_content)
            if p_match and id_match:
                found[int(id_match.group(1))] = (
                    float(p_match.group(1)), float(p_match.group(2)))
        return found

    def _publish_landmarks(self):
        ma = MarkerArray()
        for tid, (tx, ty) in self.landmarks.items():
            c = Marker()
            c.header.frame_id = 'map'
            c.id   = tid
            c.type = Marker.CYLINDER
            c.action = Marker.ADD
            c.pose.position.x = tx
            c.pose.position.y = ty
            c.pose.position.z = 0.5
            c.scale.x = c.scale.y = 0.3
            c.scale.z = 1.0
            c.color = ColorRGBA(r=1.0, g=0.0, b=0.0, a=1.0)
            ma.markers.append(c)
            t = Marker()
            t.header.frame_id = 'map'
            t.id   = tid + 1000
            t.type = Marker.TEXT_VIEW_FACING
            t.text = f"ID: {tid}"
            t.pose.position.x = tx
            t.pose.position.y = ty + 0.5
            t.pose.position.z = 1.2
            t.scale.z = 0.4
            t.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
            ma.markers.append(t)
        self.landmark_pub.publish(ma)

    def _publish_costmap(self):
        if not hasattr(self, 'belief'):
            return
        grid = OccupancyGrid()
        grid.header.frame_id = 'map'
        grid.header.stamp    = self.get_clock().now().to_msg()
        grid.info.resolution = self.resolution
        grid.info.width      = self.grid_dim
        grid.info.height     = self.grid_dim
        grid.info.origin.position.x = -8.0
        grid.info.origin.position.y = -8.0
        belief_2d      = np.sum(self.belief, axis=2)
        belief_flipped = np.flipud(belief_2d)
        max_val = np.max(belief_flipped)
        if max_val > 0:
            data = (belief_flipped / max_val * 100).astype(np.int8)
        else:
            data = np.zeros_like(belief_flipped, dtype=np.int8)
        grid.data = data.flatten().tolist()
        self.costmap_pub.publish(grid)

    # =========================================================================
    # TASK 1: Initialize Belief
    # =========================================================================
    def initialize_belief(self, pose=None):
        self.belief = np.zeros(
            (self.grid_dim, self.grid_dim, self.theta_dim), dtype=np.float64)
        if pose is None:
            self.belief[:] = 1.0
        else:
            ix, iy, ith = self.real_to_grid(pose[0], pose[1], pose[2])
            sigma_cells = 1.5
            for di in range(-4, 5):
                for dj in range(-4, 5):
                    ni = ix + di
                    nj = iy + dj
                    if 0 <= ni < self.grid_dim and 0 <= nj < self.grid_dim:
                        w = np.exp(-(di**2 + dj**2) / (2 * sigma_cells**2))
                        self.belief[ni, nj, ith] += w
        total = np.sum(self.belief)
        if total > 0:
            self.belief /= total

    # =========================================================================
    # TASK 2a: Real to Grid
    # =========================================================================
    def real_to_grid(self, x, y, theta_deg):
        ix  = int((x + 8.0) / self.resolution)
        iy  = int((8.0 - y) / self.resolution)
        ith = int(theta_deg / self.theta_res) % self.theta_dim
        ix  = max(0, min(self.grid_dim  - 1, ix))
        iy  = max(0, min(self.grid_dim  - 1, iy))
        ith = max(0, min(self.theta_dim - 1, ith))
        return ix, iy, ith

    # =========================================================================
    # TASK 2b: Grid to Real
    # =========================================================================
    def grid_to_real(self):
        xs  = -8.0 + (np.arange(self.grid_dim)  + 0.5) * self.resolution
        ys  =  8.0 - (np.arange(self.grid_dim)  + 0.5) * self.resolution
        ths = (np.arange(self.theta_dim) + 0.5) * self.theta_res
        rx  = np.tile(xs[np.newaxis, :, np.newaxis],
                      (self.grid_dim, 1, self.theta_dim))
        ry  = np.tile(ys[:, np.newaxis, np.newaxis],
                      (1, self.grid_dim, self.theta_dim))
        rth = np.tile(ths[np.newaxis, np.newaxis, :],
                      (self.grid_dim, self.grid_dim, 1))
        return rx, ry, rth

    # =========================================================================
    # TASK 3: Prediction Step
    # =========================================================================
    def predict(self, curr_msg, last_msg):
        q_curr   = curr_msg.pose.pose.orientation
        q_last   = last_msg.pose.pose.orientation
        yaw_curr = np.degrees(
            euler_from_quaternion([q_curr.x, q_curr.y, q_curr.z, q_curr.w])[2]) % 360
        yaw_last = np.degrees(
            euler_from_quaternion([q_last.x, q_last.y, q_last.z, q_last.w])[2]) % 360

        dx      = curr_msg.pose.pose.position.x - last_msg.pose.pose.position.x
        dy      = curr_msg.pose.pose.position.y - last_msg.pose.pose.position.y
        d_trans = np.sqrt(dx**2 + dy**2)
        dth     = (yaw_curr - yaw_last + 180) % 360 - 180

        if d_trans < 0.001 and abs(dth) < 0.1:
            return

        move_angle = np.degrees(np.arctan2(dy, dx)) % 360
        d_rot1 = (move_angle - yaw_last + 180) % 360 - 180
        d_rot2 = dth - d_rot1

        # Rotation 1
        shift_th1 = int(round(d_rot1 / self.theta_res))
        if shift_th1 != 0:
            self.belief = np.roll(self.belief, shift_th1, axis=2)

        # Translation per orientation slice
        new_belief  = np.zeros_like(self.belief)
        cells_moved = d_trans / self.resolution
        for ith in range(self.theta_dim):
            theta_rad = np.radians((ith + 0.5) * self.theta_res)
            dcol      = cells_moved * np.cos(theta_rad)
            drow      = -cells_moved * np.sin(theta_rad)
            shift_col = int(round(dcol))
            shift_row = int(round(drow))
            if shift_col == 0 and shift_row == 0:
                new_belief[:, :, ith] = self.belief[:, :, ith]
            else:
                shifted = np.roll(self.belief[:, :, ith], shift_row, axis=0)
                shifted = np.roll(shifted, shift_col, axis=1)
                new_belief[:, :, ith] = shifted
        self.belief = new_belief

        # Rotation 2
        shift_th2 = int(round(d_rot2 / self.theta_res))
        if shift_th2 != 0:
            self.belief = np.roll(self.belief, shift_th2, axis=2)

        # Diffusion - models growing uncertainty
        self.belief = gaussian_filter(
            self.belief,
            sigma=[self.sigma_xy, self.sigma_xy, self.sigma_theta])

        # Normalize
        total = np.sum(self.belief)
        if total > 1e-10:
            self.belief /= total
        else:
            self.belief[:] = 1.0 / self.belief.size

    # =========================================================================
    # TASK 4: Measurement Update
    # =========================================================================
    def update_measurement(self, landmark_id, meas_range, meas_bearing_deg):
        if landmark_id not in self.landmarks:
            return

        lx, ly = self.landmarks[landmark_id]
        rx, ry, rth = self.grid_to_real()

        exp_range    = np.sqrt((lx - rx)**2 + (ly - ry)**2)
        angle_to_lm  = np.degrees(np.arctan2(ly - ry, lx - rx)) % 360
        exp_bearing  = ((angle_to_lm - rth + 180) % 360) - 180

        meas_bearing_wrapped = ((meas_bearing_deg + 180) % 360) - 180
        range_diff   = meas_range - exp_range
        bearing_diff = meas_bearing_wrapped - exp_bearing
        bearing_diff = ((bearing_diff + 180) % 360) - 180

        likelihood_range   = np.exp(-0.5 * (range_diff   / self.sigma_range)  **2)
        likelihood_bearing = np.exp(-0.5 * (bearing_diff / self.sigma_bearing)**2)
        likelihood         = likelihood_range * likelihood_bearing

        self.belief = self.belief * likelihood

        total = np.sum(self.belief)
        if total > 1e-10:
            self.belief /= total
        else:
            self.get_logger().warn('Belief collapsed! Reinitializing uniform.')
            self.initialize_belief(pose=None)

        # Log peak estimate
        peak        = np.unravel_index(np.argmax(self.belief), self.belief.shape)
        ix, iy, ith = peak
        ex  = -8.0 + (ix + 0.5) * self.resolution
        ey  =  8.0 - (iy + 0.5) * self.resolution
        eth = (ith + 0.5) * self.theta_res
        self.get_logger().info(
            f'Landmark {landmark_id} | '
            f'Estimated: x={ex:.2f} y={ey:.2f} th={eth:.1f}')

    # =========================================================================
    # TASK 5: Fiducial Callback - FIXED landmark ID extraction
    # =========================================================================
    def _fiducial_callback(self, msg):
        for marker in msg.markers:
            # Safely extract landmark ID
            landmark_id = None
            try:
                if hasattr(marker, 'ids') and len(marker.ids) > 0:
                    landmark_id = marker.ids[0]
                elif hasattr(marker, 'id'):
                    landmark_id = marker.id
            except Exception:
                continue

            # Skip invalid IDs
            if landmark_id is None or landmark_id == 0:
                continue

            # Only process known landmarks
            if landmark_id not in self.landmarks:
                self.get_logger().warn(
                    f'Unknown landmark ID: {landmark_id}',
                    throttle_duration_sec=2.0)
                continue

            # Range from robot to landmark
            meas_range = np.sqrt(
                marker.pose.position.x**2 +
                marker.pose.position.y**2)

            # Bearing angle to landmark
            meas_bearing_deg = np.degrees(
                np.arctan2(
                    marker.pose.position.y,
                    marker.pose.position.x))

            self.update_measurement(
                landmark_id, meas_range, meas_bearing_deg)

        self._publish_costmap()

    # =========================================================================
    # Ground Truth Callback
    # =========================================================================
    def gt_callback(self, msg):
        p = PoseStamped()
        p.header = msg.header
        p.pose.position.x = msg.pose.pose.position.x
        p.pose.position.y = msg.pose.pose.position.y
        self.gt_path_msg.poses.append(p)
        self.gt_path_pub.publish(self.gt_path_msg)

    # =========================================================================
    # Odometry Callback
    # =========================================================================
    def odom_callback(self, msg):
        if self.last_odom_pose is None:
            self.last_odom_pose = msg
            return

        q            = msg.pose.pose.orientation
        curr_yaw_deg = np.degrees(
            euler_from_quaternion([q.x, q.y, q.z, q.w])[2]) % 360

        q_old        = self.last_odom_pose.pose.pose.orientation
        old_yaw_deg  = np.degrees(
            euler_from_quaternion([q_old.x, q_old.y, q_old.z, q_old.w])[2]) % 360

        dx  = msg.pose.pose.position.x - self.last_odom_pose.pose.pose.position.x
        dy  = msg.pose.pose.position.y - self.last_odom_pose.pose.pose.position.y
        dth = (curr_yaw_deg - old_yaw_deg + 180) % 360 - 180

        self.odom_th += np.radians(dth)
        self.odom_x  += dx * np.cos(self.odom_th) - dy * np.sin(self.odom_th)
        self.odom_y  += dx * np.sin(self.odom_th) + dy * np.cos(self.odom_th)

        p = PoseStamped()
        p.header = msg.header
        p.pose.position.x = self.odom_x
        p.pose.position.y = self.odom_y
        self.odom_path_msg.poses.append(p)
        self.odom_path_pub.publish(self.odom_path_msg)

        if np.sqrt(dx**2 + dy**2) > 0.001 or abs(dth) > 0.1:
            self.predict(msg, self.last_odom_pose)
            self.last_odom_pose = msg
            self._publish_costmap()


# =============================================================================
# MAIN
# =============================================================================
def main():
    rclpy.init()
    world_path = os.path.expanduser(
        '~/ros2_ws/src/stage_ros2/world/cave.world')
    if not os.path.exists(world_path):
        print("ERROR: World file not found at:", world_path)
        return
    node = BayesFilter3D(world_path)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()