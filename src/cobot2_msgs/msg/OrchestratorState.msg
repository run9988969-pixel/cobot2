# Typed diagnostic status of task_orchestrator_node (Stage A FSM / future BT)
std_msgs/Header header
string state                      # WATCHING_IDLE | PRE_CHECK | EXECUTING | RETRY | NEED_OPERATOR
string active_task_id
uint32 active_utterance_id
string last_action
string last_error_code
string message
uint8 retry_count
uint32 scene_object_count
bool has_gaze_selection
bool executor_busy
bool holding_object
