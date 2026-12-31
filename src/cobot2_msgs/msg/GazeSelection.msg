# Gaze-based object/point selection normalized to REP-103 SI units (base_link, meters)
std_msgs/Header header
bool confirmed                    # true when explicitly confirmed by user/gaze confirm step
string object_id                  # optional scene object ID
string label                      # optional label/name
string role                       # "" (object to act on) | "destination" (point on the table to put the held object on)
string source                     # gaze_confirmed | gaze_pixel | gaze_target | sim_gaze
geometry_msgs/Point point_m       # base_link coordinates (m)
bool has_pixel
int32 u
int32 v
int32 image_width
int32 image_height
bool in_view
bool arm_moving
string problem                    # empty when healthy
