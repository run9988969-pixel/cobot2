# High-level assistive manipulation task goal specification (REP-103 SI units)
string task_id
string action                     # HANDOVER | PLACE_AT | PLACE_ON_OBJECT | TIDY | RETURN_LOOKOUT | PRESS | PUSH_SLIDE | PICK_HOLD | PLACE_HELD
cobot2_msgs/GraspTarget target
bool has_secondary_target
cobot2_msgs/GraspTarget secondary_target
string destination_zone           # PLACE_HELD also takes "origin": where PICK_HOLD took the object
bool has_destination_pose
geometry_msgs/PoseStamped destination_pose   # PLACE_HELD: a point on the table (orientation unused, kept as grasped)
string release_mode               # hybrid | force_pull | confirm | immediate
float64 grip_force_n              # <= 0 uses runtime/zone default
float64 speed_m_s                 # <= 0 uses runtime/zone default
float64 safety_max_force_n        # <= 0 uses runtime/zone default
float64 grip_depth_m              # <= 0 uses runtime/zone default
bool enable_closed_loop_refine    # true: 2-step pre-grasp look-again visual re-centering + minimal pre-open
float64 push_distance_m
float64 push_direction_deg
float64 touch_force_n
