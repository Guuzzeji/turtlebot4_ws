# Interface imports
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from tb_interfaces.action import RobotGoal
from tb_interfaces.msg import ObsList

# ROS TF Transforms
from tf_transformations import euler_from_quaternion

# Action imports
from rclpy.action import ActionServer, GoalResponse
from rclpy.action.server import ServerGoalHandle

# Threading imports
from rclpy.executors import MultiThreadedExecutor
from rclpy.executors import ExternalShutdownException
from rclpy.callback_groups import ReentrantCallbackGroup

# Base stuff
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

import math
import random
import threading

class NavPFNode(Node):
    def __init__(self):
        super().__init__('nav_pf')
        
        self.PI = 3.14159265358979323846

        # Thread lock
        self.lock = threading.Lock()

        # Current robot position
        self.x = 0
        self.y = 0
        self.ang = 0

        self.x_offset = 0 
        self.y_offset = 0
        self.ang_offset = 0
        self.got_offset = False

        # Size of the robot
        self.robot_radius = 0.3

        # Threshold of close enough
        self.pos_threshold = 0.02
        self.ang_threshold = 0.06
        self.goal_threshold = 0.1

        # When we care about obs for potential fields
        self.obs_threshold = 0.8

        # How long to try getting to goal before giving up
        self.max_iteration = 1e20

        # Store our obstacle locations relative to robot (robot center is 0,0)
        self.obs_space_rob_frame = []

        # Store our obstacle locations relative to world frame (world 0,0)
        self.obs_space_world_frame = []

        # Store distances from obstacles to robot
        self.obs_dist = []

        # Goal storage
        self.goal = [0,0]

        # Enable local minimum escape behavior (random walk)
        self.local_min_check = False

        # Subscribe to the odometry (robot location?)
        self.pos_subscriber = self.create_subscription(Odometry, '/robot4/odom', self.callback_pos, 10)

        # Subscribe to the obstacle locations
        self.obs_subscriber = self.create_subscription(ObsList, '/robot4/obs', self.callback_obs, 10)

        # Action server
        self.go_to_goal = ActionServer(self, RobotGoal, "/robot4/nav_goal",
                                       goal_callback=self.goal_callback,execute_callback=self.execute_callback)

        # Velocity publisher
        self.velocity_pub = self.create_publisher(Twist, '/robot4/cmd_vel_unfiltered', 10)

        # Obstcles publisher (DEBUG)
        self.obstacles_pub = self.create_publisher(String, '/robot4/closest_obs', 10)

        # Bounds publisher (DEBUG)
        self.loc_pub = self.create_publisher(String, '/robot4/loc', 10)

    # ====== CALLBACKS FOR POSITION AND OBSTACLES (start) ======

    # Callback for pos sub
    def callback_pos(self, msg):
        """
        Getting and setting the robot's current position and orientation based on odometry data.
        """
        with self.lock:  # Ensure thread safety when updating position data
            x = msg.pose.pose.position.x
            y = msg.pose.pose.position.y
            quaternion = msg.pose.pose.orientation

            # Angle converted from quaternion to euler
            (_,_,ang) = euler_from_quaternion([quaternion.x, quaternion.y, quaternion.z, quaternion.w])   
            
            if self.got_offset is False:
                # Point where node starts is 0, 0, rotation 0
                self.x_offset = -x
                self.y_offset = -y
                self.ang_offset = -ang
                self.got_offset = True

            ang += self.ang_offset
            
            if ang < -self.PI:
                self.ang = ang + (2*self.PI)
            else:
                self.ang = ang

            # Transform
            self.x = x*math.cos(self.ang_offset) - y*math.sin(self.ang_offset) + self.x_offset
            self.y = x*math.sin(self.ang_offset) + y*math.cos(self.ang_offset) + self.y_offset

            # DEBUG: Publish current location
            debug_current_pos = String()
            debug_current_pos.data = "Current position x: " + str(round(self.x,2)) + " y: " + str(round(self.y,2)) + " ang: " + str(round(self.ang,4)) + "\n"
            self.loc_pub.publish(debug_current_pos)

    # Callback for obstacle locations
    def callback_obs(self,msg):
        """
        Getting and setting the obstacle locations relative to the robot and world frame, as well as their distances from the robot.
        """
        self.obs_space_rob_frame = []
        self.obs_space_world_frame = []
        self.obs_dist = list(msg.d_list)
        lim  = len(msg.x_list)
        i = 0
        while i < lim:
            x_rob = msg.x_list[i]
            y_rob = msg.y_list[i]
            self.obs_space_rob_frame.append([x_rob,y_rob])

            x_world = x_rob*math.cos(self.ang) - y_rob*math.sin(self.ang) + self.x
            y_world = x_rob*math.sin(self.ang) + y_rob*math.cos(self.ang) + self.y
            self.obs_space_world_frame.append([x_world,y_world])
            
            i+=1

    # ====== CALLBACKS FOR POSITION AND OBSTACLES (end) ======
    

    # ====== CALLBACKS FOR GOAL/ACTION SERVER (start) ======

    # Goal callback
    def goal_callback(self, goal_request):
        goal = [goal_request.goal_x,goal_request.goal_y]
        min_distance = 10000
        closest_obs = [0,0]

        for obstacle in self.obs_space_world_frame:
            distance = math.dist(goal,obstacle)
            if distance < min_distance:
                min_distance = distance
                closest_obs = obstacle
        
        # DEBUG: Publish closest obs to goal
        debug_closest_obs = String()
        debug_closest_obs.data = "closest obs: " + str(closest_obs[0]) + " y: " + str(closest_obs[1]) + "\n"
        self.obstacles_pub.publish(debug_closest_obs)

        # NOTE: What happen to self.robot_radius * 2?
        if min_distance < self.robot_radius:
            self.get_logger().info("Rejected, too close to obstacle at x: " + str(closest_obs[0]) + " y: " + str(closest_obs[1]))
            return GoalResponse.REJECT
        
        self.get_logger().info("Accepted goal!")
        return GoalResponse.ACCEPT
    
    # == Potential fields functions ==

    def euclidean_distance(self, p1, p2):
        # Compute the Euclidean distance between two points
        return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    def attractive_force(self, robot_pos):
        # Compute the attractive force towards the goal
        return {
            "mag": 0.5 * self.k_att * self.euclidean_distance(robot_pos, self.goal),
            "ang": math.atan2(self.goal[1] - robot_pos[1], self.goal[0] - robot_pos[0])
        }
    
    def repulsive_force(self, robot_pos, obstacle_pos):
        # Compute the repulsive force due to an obstacle
        dist = self.euclidean_distance(robot_pos, obstacle_pos)

        # If the robot is within threshold obstacle, apply repulsive force
        # Otherwise, 0
        if 0 < dist <= self.d_threshold:
            mag = self.k_rep * (1.0/dist - 1.0/self.d_threshold) * (1.0/dist**2)
            # Angle points AWAY from the obstacle
            angle = math.atan2(robot_pos[1] - obstacle_pos[1], robot_pos[0] - obstacle_pos[0])
            return {"mag": mag, "ang": angle}
        
        return {"mag": 0, "ang": 0}
    
    def compute_total_force(self, robot_pos):
        # Compute the total force acting on the robot from all potential fields.
        force = [0.0, 0.0]

        # Add the attractive force towards the goal
        attr = self.attractive_force(robot_pos)
        force[0] += attr["mag"] * math.cos(attr["ang"])
        force[1] += attr["mag"] * math.sin(attr["ang"])

        # Add the repulsive forces due to all obstacles
        for obs in self.obs_space_world_frame:
            rep = self.repulsive_force(robot_pos, obs)
            force[0] += rep["mag"] * math.cos(rep["ang"])
            force[1] += rep["mag"] * math.sin(rep["ang"])

        return force

    def execute_callback(self, goal_handle):
        self.get_logger().info("Executing potential field navigation...")
        
        # Store final goal for the potential field functions to access
        self.goal = [goal_handle.request.goal_x, goal_handle.request.goal_y]
        goal_theta = goal_handle.request.goal_theta

        result = RobotGoal.Result()
        feedback = RobotGoal.Feedback()

        # Set a loop rate to prevent network flooding (e.g., 10 Hz)
        # https://docs.ros.org/en/jazzy/How-To-Guides/Migrating-from-ROS1/Migrating-Python-Package-Example.html
        rate = self.create_rate(10) # need to modify this be at the same rate position data is coming in for best results, but 10 is a good starting point
        iteration = 0

        # --- Phase 1: Navigate to Goal Position ---
        while rclpy.ok():
            with self.lock:  # Ensure thread safety when accessing position data
                current_x = self.x
                current_y = self.y
                current_ang = self.ang

            robot_pos = [current_x, current_y]
            err_pos = math.dist(self.goal, robot_pos)

            # Check success condition
            if err_pos <= self.pos_threshold:
                break

            # Check timeout condition
            if iteration > self.max_iteration:
                result.success = False
                self.get_logger().info("Navigation timed out")
                goal_handle.abort()
                return result

            # 1. Get the total force vector (Fx, Fy)
            force = self.compute_total_force(robot_pos)
            mag = math.sqrt(force[0]**2 + force[1]**2)

            # ====================================================
            # LOCAL MINIMUM ESCAPE: Random Walk / Perturbation
            # ====================================================
            # If the forces cancel out (near zero) but we aren't at the goal
            if mag < 0.05 and err_pos > self.pos_threshold and self.local_min_check:
                self.get_logger().warn("Stuck in local minimum! Applying random walk...")
                
                # Inject a random force vector (-1.0 to 1.0) to break the equilibrium
                force[0] += random.uniform(-1.0, 1.0)
                force[1] += random.uniform(-1.0, 1.0)
                
                # Recalculate magnitude with the new random noise included
                mag = math.sqrt(force[0]**2 + force[1]**2)
            # ====================================================

            vel = Twist()
            
            # 2. Convert Force Vector to Robot Velocities
            if mag > 0:
                # Determine the desired heading angle from the force vector
                desired_angle = math.atan2(force[1], force[0])
                
                # Calculate angular error and wrap to shortest path [-pi, pi]
                err_ang = desired_angle - current_ang
                err_ang = math.atan2(math.sin(err_ang), math.cos(err_ang))
                
                # Proportional Control Gain (tune these)
                k_ang = 0.8  
                k_lin = 0.3  

                # Set angular velocity to turn toward the force vector
                vel.angular.z = k_ang * err_ang
                
                # Set linear velocity based on force magnitude. 
                # Multiplying by cos(err_ang) ensures the robot slows down on sharp turns 
                # and doesn't move backward if the force is completely behind it.
                vel.linear.x = k_lin * mag * max(0.0, math.cos(err_ang))
            
            # Publish commands
            self.velocity_pub.publish(vel)

            # Publish feedback
            feedback.current_x = float(round(current_x, 2))
            feedback.current_y = float(round(current_y, 2))
            feedback.current_theta = float(round(current_ang, 2))
            feedback.distance_from_goal = float(round(err_pos, 2))
            goal_handle.publish_feedback(feedback)

            iteration += 1
            rate.sleep() # Wait until the next 10Hz cycle

        # --- Phase 2: Final Rotation to Goal Theta ---
        self.get_logger().info("Position reached. Aligning to final theta...")
        
        while rclpy.ok():
            err_ang = goal_theta - current_ang
            err_ang = math.atan2(math.sin(err_ang), math.cos(err_ang)) # Wrap angle

            if abs(err_ang) <= self.ang_threshold:
                break

            vel = Twist()
            vel.linear.x = 0.0
            vel.angular.z = 0.5 * err_ang # Proportional rotation
            self.velocity_pub.publish(vel)
            
            rate.sleep()

        # --- Stop and Succeed ---
        vel = Twist()
        self.velocity_pub.publish(vel)

        result.success = True
        self.get_logger().info("Arrived securely.")
        goal_handle.succeed()
        
        return result
    

        # ====== CALLBACKS FOR GOAL/ACTION SERVER (end) ======


def main(args=None): 
    rclpy.init(args=None)
    node = NavPFNode()

    # Use a MultiThreadedExecutor to enable processing goals concurrently
    executor = MultiThreadedExecutor()
    executor.add_node(node)

    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
   
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()