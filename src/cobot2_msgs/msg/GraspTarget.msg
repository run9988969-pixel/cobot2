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
# True when full 3D STL collision checks passed in perception (bypasses 4-DoF 2D corridor checks in control)
bool collision_verified
# Pre-computed safe opening width [m] when collision_verified is true (0.0 = use legacy rule)
float64 open_width_m
