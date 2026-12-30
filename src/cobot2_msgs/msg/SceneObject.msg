# Single tabletop/workspace object observation in REP-103 SI units (base_link, meters, radians)
string id
string label
geometry_msgs/Point position_m
float64 width_m                   # short axis extent (m)
float64 length_m                  # long axis extent (m)
float64 height_m                  # height above table surface (m)
float64 yaw_rad
float64 age_s
bool stale
bool near_cable
bool at_edge
