# Keys and clicks of the app for gaze_node: gaze_app -> gaze_node (/cobot2/gaze_input)
# With gaze_node's move_robot, KEY and ARROW can MOVE the real robot (through cobot2_control).
# gaze_node stops the robot and ends when ALIVE stops coming.
uint8 ALIVE=0                     # sent every 0.2 s
uint8 KEY=1                       # `key`. Any key stops the robot while it moves
uint8 ARROW=2                     # `direction`
uint8 CLICK=3                     # `x`, `y` in pixels of the picture `picture`
uint8 STOP=4                      # stop the camera move of gaze_node. Never replaces /cobot2/emergency_stop

std_msgs/Header header
uint8 kind
int32 key                         # character code: 32 space, 27 Esc, 13 Enter, letters and digits
string direction                  # left | right | up | down
string picture                    # name of the picture that was clicked (frame_id of /cobot2/gaze_picture/compressed)
int32 x
int32 y
