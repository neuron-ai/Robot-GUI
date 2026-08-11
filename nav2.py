#!/usr/bin/env python3
"""Nav2-only controller for the autonomous delivery workflow."""

import math
import time

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Twist
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient


class Nav2Controller:
    """Owns all NavigateToPose and /cmd_vel operations."""

    def __init__(self, node, stop_distance=0.40):
        self.node = node
        self.stop_distance = float(stop_distance)
        self.action_client = ActionClient(node, NavigateToPose, '/navigate_to_pose')
        self.cmd_pub = node.create_publisher(Twist, '/cmd_vel', 10)
        self.nav_handle = None

    def wait_for_server(self, timeout_sec=2.0):
        return self.action_client.wait_for_server(timeout_sec=timeout_sec)

    def object_goal(self, obj, robot_x, robot_y):
        """Return a map goal that stops stop_distance before the object."""
        if robot_x is None or robot_y is None:
            return None

        dx = float(obj['x']) - float(robot_x)
        dy = float(obj['y']) - float(robot_y)
        distance = math.hypot(dx, dy)
        if distance < 0.05:
            return None

        usable = max(0.0, distance - self.stop_distance)
        gx = float(robot_x) + dx / distance * usable
        gy = float(robot_y) + dy / distance * usable
        yaw = math.atan2(float(obj['y']) - gy, float(obj['x']) - gx)
        return gx, gy, yaw, distance

    def _goal(self, x, y, yaw):
        msg = NavigateToPose.Goal()
        msg.pose.header.frame_id = 'map'
        msg.pose.header.stamp = self.node.get_clock().now().to_msg()
        msg.pose.pose.position.x = float(x)
        msg.pose.pose.position.y = float(y)
        msg.pose.pose.orientation.z = math.sin(float(yaw) / 2.0)
        msg.pose.pose.orientation.w = math.cos(float(yaw) / 2.0)
        return msg

    def navigate_to_object(self, obj, robot_x, robot_y,
                           on_accepted=None, on_result=None):
        """Send the selected object goal and report acceptance/result."""
        if not self.wait_for_server():
            return None

        target = self.object_goal(obj, robot_x, robot_y)
        if target is None:
            return None

        gx, gy, yaw, distance = target
        future = self.action_client.send_goal_async(self._goal(gx, gy, yaw))

        def response_done(fut):
            try:
                handle = fut.result()
                if not handle.accepted:
                    if on_accepted:
                        on_accepted(False, None, target)
                    return

                self.nav_handle = handle
                if on_accepted:
                    on_accepted(True, handle, target)
                handle.get_result_async().add_done_callback(
                    lambda rf: self._result_done(rf, on_result)
                )
            except Exception as exc:
                self.node.get_logger().error(f'Nav2 object goal error: {exc}')
                if on_accepted:
                    on_accepted(False, None, target)

        future.add_done_callback(response_done)
        return future

    def navigate_to_customer(self, x, y, yaw=0.0,
                             on_accepted=None, on_result=None):
        """Send the customer destination goal."""
        if not self.wait_for_server():
            return None

        future = self.action_client.send_goal_async(self._goal(x, y, yaw))

        def response_done(fut):
            try:
                handle = fut.result()
                if not handle.accepted:
                    if on_accepted:
                        on_accepted(False, None)
                    return

                self.nav_handle = handle
                if on_accepted:
                    on_accepted(True, handle)
                handle.get_result_async().add_done_callback(
                    lambda rf: self._result_done(rf, on_result)
                )
            except Exception as exc:
                self.node.get_logger().error(f'Customer Nav2 goal error: {exc}')
                if on_accepted:
                    on_accepted(False, None)

        future.add_done_callback(response_done)
        return future

    def _result_done(self, future, callback):
        try:
            status = future.result().status
        except Exception as exc:
            self.node.get_logger().error(f'Nav2 result error: {exc}')
            status = None
        if callback:
            callback(status)

    def cancel(self):
        if self.nav_handle:
            try:
                self.nav_handle.cancel_goal_async()
            except Exception:
                pass
        self.stop()

    def stop(self):
        zero = Twist()
        for _ in range(5):
            self.cmd_pub.publish(zero)
            time.sleep(0.02)

    @staticmethod
    def succeeded(status):
        return status == GoalStatus.STATUS_SUCCEEDED

    @staticmethod
    def canceled(status):
        return status == GoalStatus.STATUS_CANCELED
