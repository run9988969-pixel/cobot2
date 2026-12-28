# "이거, 이것, 그거, 그것, 저거, 저것"을 알아들었다는 알림

builtin_interfaces/Time stamp  # 보낸 시각
uint32 id                      # 문장 번호. 같은 문장의 VoiceCommand id 와 같다
bool data                      # 항상 true
string word                    # 들은 말, 예: 이거
string text                    # 알아들은 문장 전체
