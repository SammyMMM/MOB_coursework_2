from geometry_msgs.msg import Pose, PoseArray, Quaternion, Point
from . pf_base import PFLocaliserBase

from . util import rotateQuaternion, getHeading
import random
from random import randint


class PFLocaliser(PFLocaliserBase):
       
    def __init__(self, logger, clock):
        # ----- Call the superclass constructor
        super().__init__(logger, clock)
        
        # ----- Set motion model parameters
        self.ODOM_ROTATION_NOISE = 0.2        # Odometry model rotation noise
        self.ODOM_TRANSLATION_NOISE = 0.4      # Odometry model x axis (forward) noise
        self.ODOM_DRIFT_NOISE = 0.3            # Odometry model y axis (side-to-side) noise
 
        # ----- Sensor model parameters
        self.NUMBER_PREDICTED_READINGS = 20     # Number of readings to predict

        self.particlecloud_size = None
        
       
    def initialise_particle_cloud(self, initialpose):
        """
        Set particle cloud to initialpose plus noise

        Called whenever an initialpose message is received (to change the
        starting location of the robot), or a new occupancy_map is received.
        self.particlecloud can be initialised here. Initial pose of the robot
        is also set here.
        
        :Args:
            | initialpose: the initial pose estimate
        :Return:
            | (geometry_msgs.msg.PoseArray) poses of the particles
        """
        poseArray = PoseArray()
        poseArray.header.frame_id = "map"
        poseArray.header.stamp = self._clock.now().to_msg()
        self.particlecloud_size = 200

        for i in range(self.particlecloud_size):
            p = Pose()
            p_x = initialpose.pose.pose.position.x + (random.gauss(0, 20))
            p_y = initialpose.pose.pose.position.y + (random.gauss(0, 20))
            p_theta = rotateQuaternion(initialpose.pose.pose.orientation, random.uniform(0, 3.15))

            p.position = Point(x = p_x, y = p_y)
            p.orientation = p_theta

            poseArray.poses.append(p)

        return poseArray
        
    
    def add_noise_to_particle(self, particle):
        new_particle = Pose()

        p_x = particle.position.x + (random.gauss(0, 0.1))
        p_y = particle.position.y + (random.gauss(0, 0.1))
        p_theta = rotateQuaternion(particle.orientation, random.gauss(0, 0.1))

        new_particle.position = Point(x = p_x, y = p_y)
        new_particle.orientation = p_theta

        return new_particle


    def update_particle_cloud(self, scan):
        """
        This should use the supplied laser scan to update the current
        particle cloud. i.e. self.particlecloud should be updated.
        
        :Args:
            | scan (sensor_msgs.msg.LaserScan): laser scan to use for update

         """

        newPoseArray = []

        if scan is None:
            return

        c_i = 0         # gets total weight
        c_list = []     # gets distribution of weights

        # get cumulative distribution
        for i in range(self.particlecloud_size):
            c_i = c_i + self.sensor_model.get_weight(scan, self.particlecloud.poses[i])
            c_list.append(c_i)

        if c_i <= 0:
            return

        c_list = [i / c_i for i in c_list]
        c_list[-1] = 1.0

        start = random.uniform(0, (1 / self.particlecloud_size))
        positions = [start + (i * (1 / self.particlecloud_size)) for i in range(self.particlecloud_size)]

        i = 0
        for p in positions:
            while i < self.particlecloud_size - 1 and p > c_list[i]:
                i += 1
            sampled_p = self.add_noise_to_particle(self.particlecloud.poses[i])
            newPoseArray.append(sampled_p)

        for i in range(10):
            random_selection = randint(0, self.particlecloud_size - 1)
            outside_pose = Pose()

            p_x = newPoseArray[random_selection].position.x + (random.uniform(-20, 20))
            p_y = newPoseArray[random_selection].position.y + (random.uniform(-20, 20))
            p_theta = rotateQuaternion(newPoseArray[random_selection].orientation, random.uniform(-1.42, 1.42))

            outside_pose.position = Point(x = p_x, y = p_y)
            outside_pose.orientation = p_theta

            newPoseArray[random_selection] = outside_pose

        self.particlecloud.poses = newPoseArray


    def estimate_pose(self):
        """
        This should calculate and return an updated robot pose estimate based
        on the particle cloud (self.particlecloud).
        
        Create new estimated pose, given particle cloud
        E.g. just average the location and orientation values of each of
        the particles and return this.
        
        Better approximations could be made by doing some simple clustering,
        e.g. taking the average location of half the particles after 
        throwing away any which are outliers

        :Return:
            | (geometry_msgs.msg.Pose) robot's estimated pose.
         """

        n = self.particlecloud_size
        list_x = list()
        list_y = list()
        list_orientation_x = list()
        list_orientation_y = list()
        list_orientation_z = list()
        list_orientation_w = list()

        for i in range(0, len(self.particlecloud.poses)):
            list_x.append(self.particlecloud.poses[i].position.x)
            list_y.append(self.particlecloud.poses[i].position.y)
            list_orientation_x.append(self.particlecloud.poses[i].orientation.x)
            list_orientation_y.append(self.particlecloud.poses[i].orientation.y)
            list_orientation_z.append(self.particlecloud.poses[i].orientation.z)
            list_orientation_w.append(self.particlecloud.poses[i].orientation.w)

        aver_pose = Pose()

        aver_pose.position.x = sum(list_x) / n
        aver_pose.position.y = sum(list_y) / n
        aver_pose.orientation.x = sum(list_orientation_x) / n
        aver_pose.orientation.y = sum(list_orientation_y) / n
        aver_pose.orientation.z = sum(list_orientation_z) / n
        aver_pose.orientation.w = sum(list_orientation_w) / n

        return aver_pose

