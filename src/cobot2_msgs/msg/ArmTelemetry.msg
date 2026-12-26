# Real-time arm, gripper, F/T, and executor state telemetry (15 Hz)
std_msgs/Header header
bool busy
string active_task_id
string active_phase
bool holding_object
string environment
geometry_msgs/Pose tcp_pose
float64[6] tcp_pose_doosan_mm_deg
float64[6] joint_positions_deg
geometry_msgs/Wrench external_wrench
float64 external_force_norm_n
float64 gripper_width_m
bool gripper_busy
bool gripper_grip_detected
string telemetry_source
float64 rt_hz
