# Typed ordered voice event published by the headless voice node (Stage A sentence & Stage B streaming compatible)
uint8 KIND_OBJECT=1               # deictic reference ("이거"/"그거"/"저거") or object mention
uint8 KIND_COMMAND=2              # canonical task intent (PLACE_AT | HANDOVER | PRESS | RETURN_LOOKOUT | PICK_HOLD | PLACE_HELD)
uint8 KIND_KEYWORD=3              # extracted entity keyword (object label, or destination: zone/slot, "gaze_point", "origin")
uint8 KIND_END=4                  # utterance finalized marker
uint8 KIND_CONTROL=5              # voice-session control ("STOP_LISTEN" — distinct from robot E-Stop)

std_msgs/Header header
uint32 utterance_id               # monotonic ID shared by all events from the same utterance
uint16 seq                        # 0-based order within utterance_id
uint8 kind
bool is_deictic                   # true for "이거/그거/저거"
string role                       # "" | "target" | "destination" | "action" | "session"
string canonical                  # normalized token/intent (e.g. "THIS", "HANDOVER", "PLACE_AT", "PRESS", "place_default")
string raw_text                   # original surface text (e.g. "이거", "가져다 줘")
string source                     # mic | cli_service | text_topic | legacy_voice
