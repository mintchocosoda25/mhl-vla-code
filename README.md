# SO-101 실패 복구 실험

SmolVLA로 "루프 집기 → 배지 도말 → 루프 정리" 작업을 실제 SO-101에서 수행하면서
VLA-Corrector와 VoLo(VoLoAgent)를 붙여 본 실험의 코드입니다.

## 폴더 구성

| 폴더 | 내용 | 원본 | 우리 수정 |
|---|---|---|---|
| `lerobot/` | 데이터 녹화와 SmolVLA 학습에 쓴 LeRobot | huggingface/lerobot `v0.6.0` (30da8e6) | 없음 (원본 그대로) |
| `vla-corrector/` | VLA-Corrector. LeRobot 0.5.1을 고친 포크라서 이것도 `lerobot`이라는 이름으로 설치됨 | ZJU-OmniAI/vla-corrector `927a06d` | 없음 (원본 그대로) |
| `VoLoAgent/` | VoLo | NVlabs/VoLoAgent `b4e6230` | 파일 2개 수정, 새 파일 1개 (아래 참고) |
| `recovery/` | 실제 로봇 실행, 분석, 영상 제작 코드 | 없음 | 전부 직접 작성 |

첫 번째 커밋은 원본 세 개를 받은 그대로이고, 두 번째 커밋이 우리가 만든 것과 고친 것입니다.
세 원본은 모두 Apache 2.0 라이선스이며 각 폴더에 라이선스 파일이 그대로 있습니다.

## 설치

`lerobot/`과 `vla-corrector/`는 둘 다 `lerobot`이라는 이름의 패키지라 한 환경에 같이 설치할 수 없습니다.

```bash
# 1) 학습·녹화용 (LeRobot 0.6.0)
conda create -n lerobot python=3.12 && conda activate lerobot
pip install -e "lerobot[smolvla,feetech]"

# 2) 복구 실험용 (VLA-Corrector 포크 + VoLo)
conda create -n lerobot_recovery python=3.12 && conda activate lerobot_recovery
pip install -e "vla-corrector[smolvla,feetech]"
pip install -e VoLoAgent
```

데이터, 학습된 모델, 실행 결과는 이 저장소에 없습니다. 코드는 `outputs/`와 `robot_data/` 폴더를
환경변수 `RECOVERY_DATA_ROOT`가 가리키는 곳에서 찾습니다(지정하지 않으면 이 저장소 폴더).

```bash
export RECOVERY_DATA_ROOT=/home/mhl/leisaac     # 연구실 컴퓨터
```

- 공통 조건: 30 Hz, 동작 묶음(chunk) 50스텝을 순서대로 실행 (RTC 끔, EMA 없음)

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

VLA-Corrector 저장소에는 시뮬레이터 평가 코드만 있고 실제 로봇용 실행 코드가 없어서,
같은 스텝별 계산을 실제 로봇 제어 루프로 옮긴 것이 `run_corrector_robot.py`입니다.
VoLoAgent에도 SO-101용 연결 코드가 없어서 클라이언트와 정책 서버를 만들었습니다.

### 실제 로봇에서 필요했던 처리

- **카메라 끊김 복구**: 카메라가 USB에서 잠깐 떨어지면 로봇은 마지막 자세를 유지하고, 카메라를 다시 연결한 뒤 이어서 실행합니다. 포크 코드는 고치지 않고 카메라 읽기 함수를 감싸서 처리했습니다.
- **시작 자세 맞추기** (`--go-start`): 시연 73개의 첫 자세 평균으로 3초에 걸쳐 이동한 뒤 시작합니다.
- **정지 = 자세 유지**: VoLo가 실패/완료로 판단하면 제어 루프를 빠져나오고 토크를 켠 채로 그 자세를 유지합니다. Enter를 누르면 토크를 풉니다.
- **실행 녹화**: 매 실행을 LeRobot 데이터셋(카메라 3대 영상 + 관절 + 동작)으로 저장합니다.
- **Enter 키 읽기**: 별도 스레드로 키 입력을 기다리면 영상 저장이 멈추는 문제가 있어서(2026-11-30), 제어 루프 안에서 직접 읽도록 했습니다.
- **모의 실행** (`--dry-run-root`): 로봇 없이 저장된 에피소드를 재생해 프로그램 흐름을 확인합니다. 로봇에는 아무것도 보내지 않습니다.

### VoLoAgent에서 고친 것

- Claude 모델 연결 추가 (`vlm_orchestrator/vlm/claude_backend.py` 새 파일, `strategies/subgoal_base.py`에서 호출). API 키는 환경변수 `ANTHROPIC_API_KEY`로만 받습니다.
- VLM 답변 길이 한도 512 → 2048 (`strategies/subgoal.py`)
- 판단 프롬프트는 원본 그대로입니다.

VLA-Corrector 포크와 LeRobot은 고치지 않았습니다.

### 모델

- 학습은 lerobot 0.6.0에서 했고, 실행 환경(0.5.1)에서 읽히도록 맞춘 사본(`compat_lerobot051` 폴더)을 사용했습니다. 사본은 학습된 모델 폴더(`pretrained_model`)와 같고, `config.json`에서 `pretrained_revision` 항목 하나만 지운 것입니다(0.5.1이 이 항목을 읽지 못함). 가중치와 나머지 파일은 그대로입니다.

## 2. 실제 로봇에서 한 실험

| 날짜 | 실험 | 실행 프로그램 | 조건 |
|---|---|---|---|
| 11/24 | 기본 정책 | `run_corrector_robot.py --mode baseline` | 30회 |
| 11/24~25 | VLA-Corrector | `run_corrector_robot.py --mode correct --eta {1,30,100}` | 12회, 5회, 12회 |
| 11/26 | VoLo | `volo/robot_client.py` + VoLo + `volo/smolvla_server.py` | 17회 |
| 11/30 | 스킬 분리 모델 | `run_corrector_robot.py --mode baseline --skills` | 6회 |

## 3. 실행 방법

### 기본 정책 / VLA-Corrector

```bash
conda activate lerobot_recovery
# 기본 정책
python recovery/run_corrector_robot.py --mode baseline --n-action-steps 50 --go-start
# 보정 켬 (강도 100)
python recovery/run_corrector_robot.py --mode correct --eta 100 --n-action-steps 50 --go-start
```

### 스킬 분리 모델 (Enter로 문장 전환)

```bash
python recovery/run_corrector_robot.py --mode baseline --skills --n-action-steps 50 --go-start \
    --policy-path outputs/train/smolvla_petri_spread_v6_skills/compat_lerobot051
```

### VoLo (터미널 3개)

```bash
# 1) SmolVLA 서버. 문장 하나로 학습한 모델이라 항상 학습한 문장만 넣음
python recovery/volo/smolvla_server.py --policy-path <모델 경로> \
    --fixed-task "Pick up the inoculation loop and spread the sample on the petri dish."

# 2) VoLo. API 키는 환경변수로만 전달
export ANTHROPIC_API_KEY=...
vlm-orchestrator --vla-port 8000 --port 8001 --host 127.0.0.1 --mode subgoal --failure-monitor vlm \
    --recovery-mode replan --check-interval 150 --vlm-model claude-opus-5-5 --vlm-api-key unused \
    --log-dir outputs/volo/logs/<이름>

# 3) 로봇
python recovery/volo/robot_client.py --go-start --stop-when-done --stop-on-failure
```

11/26 실험에서는 `--fixed-task` 때문에 VoLo가 바꾼 문장이 정책에 전달되지 않았습니다.
VoLo가 로봇에 준 영향은 실패/완료 판단 때 정지시키는 것뿐입니다.
`robot_client.py`의 재시도(`--max-retries`)는 VoLo 판단에 `recover` 항목이 있을 때만 동작합니다. 이 저장소의 VoLo는 그 항목을 보내지 않으므로 재시도는 실행되지 않으며, 실제 로봇 실험에서도 실행되지 않았습니다.

## 4. VLA-Corrector 학습

학습 코드는 VLA-Corrector 원본(`vla-corrector/src/siglip_dynamics/train.py`)을 고치지 않고 썼습니다.
학습 데이터(화면 특징과 동작)를 뽑는 단계만 원본 `siglip_dynamics/extract.py` 대신 `recovery/extract_corrector_cache.py`를 썼습니다.
원본이 우리 환경과 두 가지가 맞지 않았기 때문입니다.

- 원본은 카메라를 최대 2대만 처리합니다. 우리는 3대(top, rack, right_wrist)입니다.
- 원본은 동작 값을 q01/q99로 정규화합니다. SmolVLA가 실행 중에 쓰는 값은 평균/표준편차로 정규화되어 있어, 그대로 쓰면 학습과 실행이 어긋납니다.

```bash
conda activate lerobot_recovery
python recovery/extract_corrector_cache.py --dataset-root <시연 데이터> --repo-id <이름> \
    --policy-path <모델 경로>/compat_lerobot051 --out outputs/corrector/cache_73ep
```

실험에 쓴 Corrector 설정: MLP, 예측 간격 k=10 스텝, 30 epoch, 코사인 손실, 시연 73개.
