# SO-101 실패 복구 실험

SmolVLA로 "루프 집기 → 배지 도말 → 루프 정리" 작업을 실제 SO-101에서 수행하면서
VLA-Corrector와 VoLo(VoLoAgent)를 붙인 실험의 코드

## 폴더 구성

| 폴더 | 내용 | 원본 | 우리 수정 |
|---|---|---|---|
| `lerobot/` | 데이터 녹화와 SmolVLA 학습에 쓴 LeRobot | huggingface/lerobot `v0.6.0` | 없음 |
| `vla-corrector/` | VLA-Corrector. LeRobot 0.5.1을 고친 포크라서 이것도 `lerobot`이라는 이름으로 설치됨 | ZJU-OmniAI/vla-corrector | 없음 |
| `VoLoAgent/` | VoLo | NVlabs/VoLoAgent `b4e6230` | 파일 2개 수정, 새 파일 1개 (아래 참고) |
| `recovery/` | 실제 로봇 실행, 분석, 영상 제작 코드 | 없음 | 전부 직접 작성 |


## 1. 실제 로봇을 돌리기 위해 만든 것 / 고친 것

### 새로 만든 코드 (`recovery/`)

| 파일 | 역할 |
|---|---|
| `run_corrector_robot.py` | 실제 로봇 실행 프로그램. 기본 정책(baseline), 경보만 기록(detect), 경보 시 보정(correct) 세 가지 모드. `--skills`를 주면 스킬 분리 모델을 Enter 키로 문장을 넘기며 실행 |
| `corrector_monitor.py` | VLA-Corrector의 스텝별 계산: 화면 특징 추출, 예측과 실제의 어긋남 점수, 경보 판정 |
| `skill_switch.py` | 스킬 문장 전환(Enter 키)과 "지금 넘겨도 되는 자세인지" 알려 주는 표시 |
| `robot_common.py` | 두 실행 프로그램이 같이 쓰는 로봇 처리: 카메라 끊김 복구, 시작 자세 이동, 실행 녹화, 스텝 기록 |
| `volo/robot_client.py` | VoLo와 연결해 로봇을 움직이는 프로그램. VLM 판단에 따라 정지 또는 재시도 |
| `volo/smolvla_server.py` | SmolVLA를 VoLo가 쓰는 통신 규격(openpi websocket)으로 내보내는 서버 |
| `extract_corrector_cache.py` | VLA-Corrector 학습 데이터 뽑기. 원본 대신 사용 (4번 참고) |



### VoLoAgent에서 고친 것

- Claude 모델 연결 추가 (`vlm_orchestrator/vlm/claude_backend.py` 새 파일, `strategies/subgoal_base.py`에서 호출). 
- VLM 답변 길이 한도 512 → 2048 (`strategies/subgoal.py`)
- 판단 프롬프트는 원본 그대로입니다.


### VLA-Corrector 학습

학습 코드는 VLA-Corrector 원본(`vla-corrector/src/siglip_dynamics/train.py`)을 사용
학습 데이터(화면 특징과 동작)를 뽑는 단계만 원본 `siglip_dynamics/extract.py` 대신 `recovery/extract_corrector_cache.py`를 사용
- 원본은 카메라를 최대 2대만 처리, 우리는 3대(top, rack, right_wrist)
  

