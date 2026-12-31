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
uint8 OPEN=9                      # "hello rokey": taken by gaze_app, which asks what to set up first (GazeStatus stage "setup")
uint8 SETUP_MAP=10                # answer to "setup": make the map again (gaze_app still asks for the safety checks on screen)
uint8 SETUP_GAZE=11               # answer to "setup": calibrate the eyes again (gaze_app still asks for the safety checks on screen)
uint8 SETUP_SKIP=12               # answer to "setup": nothing to set up. Opens the gaze window, and the robot goes to the waiting pose
uint8 LOOK_PLACE=13               # while the robot holds an object: ask about the point the user was looking at. Never moves the robot

std_msgs/Header header            # time of sending; old requests are dropped, except STOP
builtin_interfaces/Time heard     # when the user began to speak
uint8 action
int32 number                      # 1-based, NUMBER only
string direction                  # left | right | up | down, DIRECTION only (moves the point a little while the stage is "point")
