# Spoken control of the gaze window: voice_gateway_node -> gaze_node (/cobot2/gaze_request).
# With gaze_node's move_robot, LOOK, YES, CANCEL and HOME can MOVE the real robot (through cobot2_control).
uint8 LOOK=1                      # look again at the place the user was looking at when they began to speak
uint8 YES=2                       # the numbered thing is right (or: yes, take the photo again)
uint8 NUMBER=3                    # choose thing `number`
uint8 DIRECTION=4                 # choose the thing next to it towards `direction`
uint8 CANCEL=5                    # give up and return to the waiting pose
uint8 STOP=6                      # stop the camera move of gaze_node. Never replaces /cobot2/emergency_stop
uint8 KEEP=7                      # do not take the photo of a cut thing again
uint8 HOME=8                      # return to the waiting pose
uint8 OPEN=9                      # open the gaze window ("hello rokey"): taken by calibration_window, which asks on screen first

std_msgs/Header header            # time of sending; old requests are dropped, except STOP
builtin_interfaces/Time heard     # when the user began to speak
uint8 action
int32 number                      # 1-based, NUMBER only
string direction                  # left | right | up | down, DIRECTION only
