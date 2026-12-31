# What the gaze window is doing: gaze_node -> voice_gateway_node (/cobot2/gaze_status), on change and every 0.5 s
# "setup" comes from gaze_app, only while gaze_node is off: it asks what to set up before starting
std_msgs/Header header
string stage                      # start | idle | moving | masking | ask | cut | stopped | keyboard | other | setup | point
int32 number                      # thing chosen now (1-based), 0 = none
int32 count                       # things found. In stage "point": 1 = the point can be used, 0 = see problem
string problem                    # "" | no_number | no_neighbor | not_found | segment_failed | cut. In stage "point": out_of_view | hidden | not_free | edge
string note                       # human-readable, for logs only
uint32 result_id                  # +1 each time a look (or a return) is finished
string result                     # confirmed | cancelled | home | refused | no_camera
