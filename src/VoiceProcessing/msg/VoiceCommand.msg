# 음성으로 받은 로봇 명령 하나

int32 MOVE=1     # 옮겨줘
int32 PRESS=2    # 눌러줘
int32 BRING=3    # 가져와줘

builtin_interfaces/Time stamp  # 보낸 시각
uint32 id                      # 문장 번호. 로그의 #번호와 같다
int32 command                  # 명령 번호 (1, 2, 3)
string name                    # 명령 이름, 예: 옮겨줘
string text                    # 알아들은 문장 전체
