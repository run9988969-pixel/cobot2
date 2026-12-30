# Workspace scene snapshot translated from camera/scan perception (REP-103 SI units)
std_msgs/Header header
bool arm_moving
float64 seen_ratio                # 0.0 ~ 1.0 visible table coverage
string source                     # live_table | sim_scene | manual
string problem                    # empty when healthy
cobot2_msgs/SceneObject[] objects
