# One spoken or typed sentence and what became of it: voice_gateway_node -> voice window (/cobot2/voice_sentence)
# For display only. Programs that act on voice must use /voice/events.
std_msgs/Header header
uint32 id                         # the same sentence is sent again with the same id when its status changes
string text                       # "" until it has been written down
string source                     # mic | call | stop | text_topic | cli_service | gaze_dialog | ...
string status                     # writing | gaze | ignored | sent | no_receiver | no_command | error
uint32 receivers                  # nodes that listen to /voice/events
cobot2_msgs/VoiceEvent[] events   # the events that were published for it
string error                      # only with status error
