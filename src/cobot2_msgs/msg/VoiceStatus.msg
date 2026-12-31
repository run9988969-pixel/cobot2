# What the voice node hears now: voice_gateway_node -> voice window (/cobot2/voice_status), only while somebody subscribes
std_msgs/Header header
string state                      # off | starting | waiting | listening | working | mic_error
bool speaking                     # a voice is heard
float32[] bars                    # loudness from low to high pitch, 0-1. Empty = quiet
string question                   # asked once more before the command goes out: "" | press ("눌러줘") | pick ("집어줘") | fixed, origin (where to put it down) | held ("what next?")
string live_text                  # draft words while the user is still speaking, "" = none
