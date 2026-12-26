# 6-DoF grasp target representation (REP-103 SI units: meters, quaternion)
# grasp_pose orientation convention:
#   +Z axis = approach direction (pointing toward the object / gripper finger tip direction)
#   +Y axis = gripper closing axis (line connecting left and right finger pads)
#   +X axis = Y x Z (right-handed orthogonal axis)
std_msgs/Header header
bool grasp_ok
string reason
string name
string source
geometry_msgs/PoseStamped grasp_pose
float64 approach_distance_m
float64 width_m
float64 height_m
float64 clearance_width_m
float64 side_obstacle_m
bool has_grasp_z_override
float64 grasp_z_override_m
float64 score
float64 recommended_force_n
