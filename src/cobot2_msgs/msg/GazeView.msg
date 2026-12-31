# What gaze_node sees and does, for drawing only: gaze_node -> gaze_app (/cobot2/gaze_view), once per webcam picture
# Programs that act on the user's choice must use /cobot2/gaze_selection.
std_msgs/Header header            # base_link
bool face                         # a face is seen; eye_m and direction are valid
geometry_msgs/Point eye_m
geometry_msgs/Vector3 direction   # unit vector
string surface                    # what the gaze meets: "" | table | wall | box; hit_m is valid unless ""
geometry_msgs/Point hit_m
string target_id                  # SceneObject.id that is looked at, "" = none
string robot                      # "" = robot not used | starting | ready | planning | moving | settling | arrived | back | home | failed
bool away                         # the arm is not in its waiting pose
bool asking                       # waits for Space or Esc as `text` says; Space can move the robot
string text                       # what the user should know or do now
string level                      # info | good | warn | bad
bool confirmed                    # a thing was confirmed since the start; confirmed_m is valid
geometry_msgs/Point confirmed_m
