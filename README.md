# smartfarm_sim: 실사 스마트팜 시뮬레이션 (Isaac Sim 5.1 / Isaac Lab 2.3.2)

딸기 온실, 오이 온실, 연구실 딸기 모형 선반을 실제 사진과 조사 자료에 맞춰 만든 환경입니다. 수확뿐 아니라 **노엽, 런너 제거**까지 다룹니다. 모든 식물은 코드로 생성합니다. 잎맥 골격 하나에서 형상과 2K 텍스처를 함께 만들기 때문에 주름, 잎맥, 색이 서로 맞습니다.

| 딸기 온실 | 오이 온실 | 연구실 모형 |
|---|---|---|
| ![딸기 온실](docs/img/share/strawberry_aisle.jpg) | ![오이 온실](docs/img/share/cucumber_aisle.jpg) | ![연구실 모형](docs/img/share/lab_rack.jpg) |
| ![숨은 노엽](docs/img/share/strawberry_hidden_after.jpg) | ![오이 열매](docs/img/share/cucumber_fruit.jpg) | ![손목 카메라에서 본 모형](docs/img/share/lab_wrist.jpg) |

모두 이 프로젝트의 장면을 경로 추적으로 렌더한 그림입니다. 사진은 없습니다.

| 환경 | 장면 | 학습 과제 |
|---|---|---|
| 딸기 온실 | `out/scenes/strawberry_*.usda` | 노엽, 숨은 노엽(두 손 또는 한 손), 런너, 열매 |
| 오이 온실 | `out/scenes/cucumber_house.usda` | 아직 없음. 장면과 작업점(자르는 점, 잡는 점) 데이터만 있음 |
| 연구실 모형 | `out/scenes/lab_rack.usda`, `lab_rack_a.usda` | 모형 열매 따기 |

## 내려받기

코드와 문서는 저장소에, 식물과 장면, 텍스처는 용량이 커서 [Releases](https://github.com/Schanho/smartfarm-sim-open/releases)에 있습니다. 공통 파일(`common`)은 항상 필요하고, 나머지는 쓸 환경만 받으면 됩니다.

```bash
git clone https://github.com/Schanho/smartfarm-sim-open.git smartfarm_sim      # 폴더 이름은 꼭 smartfarm_sim (압축이 이 이름으로 풀림)
PARTS="common strawberry cucumber lab"       # 0.8, 1.1, 1.9, 0.4 GB. 필요 없는 환경은 지우기
for p in $PARTS; do curl -fLO https://github.com/Schanho/smartfarm-sim-open/releases/download/v1.0/smartfarm_$p.tar; done
curl -fLO https://github.com/Schanho/smartfarm-sim-open/releases/download/v1.0/SHA256SUMS && sha256sum --ignore-missing -c SHA256SUMS
for p in $PARTS; do tar xf smartfarm_$p.tar; done; cd smartfarm_sim
```

## 설치

필요한 것: Linux, NVIDIA GPU, Isaac Sim 5.1, Isaac Lab 2.3.2, 학습할 때는 `rsl-rl-lib` 5.4.0(Isaac Lab 2.3.2가 설치하는 3.1.2로는 안 됨, 아래 설치 명령), Python 3.12와 `python3-venv`. RTX 5090(32 GB), Ubuntu에서만 확인했습니다.

```bash
export ISAACLAB_ROOT=/path/to/IsaacLab      # Isaac Lab 폴더. 안에 _isaac_sim 링크가 없으면 export SIM_PYTHON=/path/to/python 도 실행
bash scripts/setup.sh                       # 생성기용 .venv를 만들고, 빠진 파일이 없는지 검사. python3-venv가 없으면 conda 등의 3.12로: PYTHON=/path/to/python3.12 bash scripts/setup.sh
# conda 등으로 Isaac Sim 환경이 켜진 터미널에서는 .venv/bin/python 명령 전에: unset PYTHONPATH PYTHONHOME
# 학습용 rsl-rl-lib 5.4.0. 이 폴더 안에만 설치하므로 Isaac Lab의 것은 그대로입니다
"${SIM_PYTHON:-$ISAACLAB_ROOT/_isaac_sim/python.sh}" -m pip install --no-deps --target .sim_packages rsl-rl-lib==5.4.0
```

`run.sh`는 `OMNI_KIT_ACCEPT_EULA=YES`를 설정합니다. 실행하면 [NVIDIA Isaac Sim 라이선스](https://docs.isaacsim.omniverse.nvidia.com/latest/common/licenses.html)에 동의하는 것이므로 먼저 읽어 보세요.

`scripts/setup.sh`는 학습만 할 때도 필요합니다(식물 물리 자산을 이 .venv로 만듭니다). git 없이 받으려면 Releases의 `smartfarm_code.tar`(21 MB)에 같은 코드와 문서가 들어 있습니다.

GPU 작업은 모두 `scripts/gpu_run.sh`를 거칩니다. `-m`은 필요한 여유 메모리(MiB)이고, 그만큼 비기를 기다렸다가 시작합니다. 아래 `-m` 값이 카드보다 크면 바로 알려 주고 멈춥니다. 그때는 해상도나 환경 수를 줄이고 `-m`도 낮추세요. 렌더가 드물게 `device lost`로 멈추는데 그래픽 드라이버 쪽 문제이고, 같은 명령을 다시 실행하면 됩니다. 오이 온실처럼 큰 장면에서 되풀이되면 앞에 `SF_WARM=50 SF_PER=3`을 붙이세요.

## 바로 쓰기

```bash
# 장면 렌더 (경로 추적)
bash scripts/gpu_run.sh -m 7000 bash run.sh render --usd out/scenes/strawberry_lite.usda --cam aisle --mode pt --spp 256 --res 1920x1080 --out /tmp/pt
bash scripts/gpu_run.sh -m 5000 bash run.sh render --usd out/scenes/lab_rack.usda --keep-lights --cam photo_b --mode pt --spp 256 --out /tmp/pt
# 실시간 모드 + 클래스 라벨
bash scripts/gpu_run.sh -m 7000 bash run.sh render --usd out/scenes/strawberry_lite.usda --mode rt --labels --out /tmp/rt
# 학습과 평가
bash scripts/gpu_run.sh -m 9000 bash run.sh py sfgym/train.py --env lab --teach 3 --envs 512 --iters 300 --set policy_obs='"real"' --out runs/lab1      # 시범을 먼저 따라 배우고 강화학습으로 다듬기
bash scripts/gpu_run.sh -m 6000 bash run.sh py sfgym/train.py --play runs/<폴더>                                  # 가장 새 모델로 성공률 재기
bash scripts/gpu_run.sh -m 9000 bash run.sh py sfgym/train.py --env strawberry --task old_leaf --envs 256
# 딸기 자산 다시 만들기 (none | old | fruit | all)
bash scripts/rebuild_strawberry.sh none
```

카메라는 `out/scenes/<장면>_cams.json`에 있습니다(이름, 위치, 목표점, 화각, 노출). `--cam 이름`으로 고르고, `--cams 파일.json`으로 바꿀 수 있습니다.

자기 로봇을 쓰려면 `cfg.robot`, `robot_joints`, `tool_body`, `tool_offset`, `action_space`, `action_scale`, `finger_joints`, `hand_boxes`(손바닥과 손가락의 상자. 없으면 그림으로 된 열매에 부딪혀도 기록되지 않음)를 바꾸고, 손목 카메라 위치가 다르면 `cam_pose`와 `wrist_camera`도 바꿉니다(`sfgym/removal_env.py` 머리말). 기본 로봇은 팔 없이 공중에서 6축으로 움직이는 손입니다.

## 장면

| 파일 | 내용 |
|---|---|
| `out/scenes/strawberry_lite.usda` | 32 x 16 m 온실, 베드 12줄, 약 3,700주. 가운데 통로 양쪽 베드 두 줄의 8 m 구간(x 12~20 m)만 장기별로 분리된 식물(LOD1과 LOD2가 반씩), 나머지는 1 m 단위 병합 |
| `out/scenes/strawberry_hero.usda` | 같은 온실, 근접 촬영용 LOD0 식물 5포기 포함 |
| `out/scenes/strawberry_hidden.usda` | lite 장면에 수관 속 노엽 예 두 포기를 더한 것. 카메라 이름 끝이 `_a`면 원래 상태, `_b`면 가린 잎을 옆으로 젖힌 상태 |
| `out/scenes/strawberry_messy.usda` | 잎 정리 전 상태. 같은 8 m 구간에 노엽이 포기당 3~5장인 포기가 약 88 % |
| `out/scenes/cucumber_house.usda`, `cucumber_empty.usda` | 오이 온실, 식물을 뺀 오이 온실 |
| `out/scenes/lab_rack.usda`, `lab_rack_a.usda` | 연구실 딸기 모형 선반. 현재 배치와, 검은 상자가 있던 이전 배치 |

## 연구실 딸기 모형 (`sfgym/lab_env.py`)

강철 선반 위 스티로폼에 꽂은 조화 딸기를 사진 두 장에서 옮긴 환경입니다. 열매, 잎, 철사 줄기의 위치는 사진 좌표에 맞췄고, 같은 과제 코드로 학습합니다.

학습 결과(시뮬레이션, 학습과 모델 고르기에 쓰지 않은 난수 2026, 2027, 2028로 모두 3072회): **77.3 %**를 깨끗하게 땄습니다. 난수마다 77~78 %입니다. 열매를 손에 쥔 채로 끝나고, 다른 익은 열매를 떨어뜨리지 않고, 손이 어디에도 30 N 넘게 부딪히지 않은 경우만 셉니다. 열매별 결과는 아래와 같습니다.

| 열매 (가지 / 번호) | 깨끗하게 딴 횟수 | 주된 실패 이유 |
|---|---|---|
| s1 / r1 | 432 / 449 (96 %) | 열매를 놓침 12, 다른 장기가 상함 2 |
| s4 / r1 | 285 / 432 (66 %) | 30 N 넘게 부딪힘 49, 열매를 놓침 44 |
| s4 / r2 | 258 / 431 (60 %) | 30 N 넘게 부딪힘 40, 다른 익은 열매가 떨어짐 37 |
| s4 / r3 | 399 / 464 (86 %) | 열매를 놓침 27, 30 N 넘게 부딪힘 22 |
| s5 / r1 | 166 / 422 (39 %) | 다른 익은 열매가 떨어짐 73, 다른 장기가 상함 63 |
| s6 / r1 | 418 / 440 (95 %) | 30 N 넘게 부딪힘 12, 시간 안에 못 땀 5 |
| s7 / r1 | 416 / 434 (96 %) | 30 N 넘게 부딪힘 11, 열매를 놓침 5 |

![정책이 모형 딸기를 따는 순서](docs/img/share/lab_pick.jpg)

학습된 모델은 `models/lab_pick/`에 있습니다. `bash scripts/gpu_run.sh -m 6000 bash run.sh py sfgym/train.py --play models/lab_pick --envs 512 --episodes 2 --seed 2026`로 이 평가의 첫 1,024회를 다시 하고(나머지는 `--seed 2027`, `--seed 2028`), `--film <폴더>`를 더하면 따는 장면을 그림으로 남깁니다.

이 모델을 만든 순서: 시범 동작 복사, 강화학습 100회, 부딪힘 벌점을 2에서 5로 올리고 600회. RTX 5090에서 다른 작업과 함께 돌려 3시간쯤 걸렸습니다. 그중 시범 동작을 고르고 복사하는 첫 단계가 환경 512개에서 1시간쯤이고, `--envs`를 줄이면 그만큼 더 오래 걸립니다. 잘 도는지만 빨리 보려면 `--resume models/lab_pick --out runs/try --envs 64 --iters 2`로 돌려 보세요.

```bash
bash scripts/gpu_run.sh -m 9000 bash run.sh py sfgym/train.py --env lab --teach 3 --envs 512 --iters 100 --net 512,512,256 --set policy_obs='"real"' --out runs/lab1
bash scripts/gpu_run.sh -m 9000 bash run.sh py sfgym/train.py --resume runs/lab1 --out runs/lab2 --envs 512 --iters 600 --set rew_bump=5.0
```

이전 배치(`--set layout='"a"'`, 학습에 쓰지 않은 배치)에서는 같은 모델이 1024번 중 39.6 %를 땄습니다. 열매 위치가 바뀌면 성능이 달라지므로, 다른 배치에서 쓰려면 그 배치로 더 학습해야 합니다.

카메라가 열매 위치를 얼마나 정확히 찾는지가 가장 중요합니다. 같은 모델의 성공률은 위치 오차가 2 mm이면 82.7 %, 4 mm(학습 조건)이면 77.3 %, 8 mm이면 53.3 %입니다(축마다 표준편차).

이 숫자의 한계: 시뮬레이션에서만 쟀고 실물 선반에서는 확인하지 않았습니다. 학습 때와 같은 일곱 열매를 위치와 모양만 무작위로 바꿔 썼습니다. 열매 위치와 지름은 카메라가 찾아 준다고 보고 오차를 더했습니다. 위치 오차는 축마다 표준편차 4 mm(한 회 동안 유지)와 1 mm(매 순간), 지름 오차는 1.5 mm입니다. 이 오차 크기도 추정값입니다. 시작 자세에서 열매는 손목 카메라에서 0.55~0.65 m 떨어져 있어 D405가 깊이를 재는 범위(여기서는 0.5 m까지로 봄) 밖입니다. 실물에서는 고정 카메라로 처음 위치를 찾거나 더 가까이에서 시작해야 합니다. 팔 없이 손만 움직입니다.

- 열매마다 따로 떨어집니다. 잎과 줄기는 닿으면 휘고, 철사는 어느 이상 휘면 휜 채로 남습니다.
- `cfg.layout`은 배치("b" 현재, "a" 이전), `cfg.sprays`는 물체로 둘 가지, `cfg.target_fruit="b_s4/r1"`은 딸 열매 하나를 정합니다.
- `cfg.policy_obs="real"`로 학습하면 정책은 실물에서도 잴 수 있는 값만 봅니다. 관절, 손 위치, 카메라로 찾은 열매 위치와 지름(둘 다 오차 포함)입니다. 나머지 값은 학습 때 가치 평가에만 쓰고 버립니다.
- **재지 않은 값**: 열매가 떨어지는 힘 5~17 N과 철사 강성은 추정값입니다(선반 폭 80 cm와 높이 110 cm는 실물 치수). 그래서 학습할 때마다 이 범위에서 무작위로 바꿉니다. 실물에서 재면 `cfg.fruit_pull=(낮음, 보통, 높음)`에 넣으세요.

## 딸기 식물

`out/strawberry/plants/plant_XX_lod{0,1,2}.usdc`와 같은 이름의 `.json`이 한 쌍입니다.

- USD: 장기 하나가 Xform 하나이고, 원점은 붙어 있는 지점입니다. 라벨은 `ripe_fruit, turning_fruit, unripe_fruit, flower, bud, calyx, peduncle, leaf, petiole, old_leaf, old_petiole, runner, crown, petiole_stub, gutter, substrate, string, floor, litter, structure`입니다.
- JSON: 장기마다 `cls`, `removable`, `base`, `axis`, 지름, 길이, 질량, 줄기 중심선 `path`가 있습니다. 작업점은 종류마다 다릅니다. 열매는 `detach`(떨어지는 점), `cut`(절단점), `center`(열매 중심), 잎과 노엽은 `detach`, `grasp`(잡는 점), 런너는 `detach`, `cut`, `grasp`, 꽃과 꽃봉오리는 `detach`만 있습니다.
- 노엽 JSON에는 `place`(위치), `visible`(통로, 비스듬한 위, 바로 위에서 보이는 비율), `covered_by`(가리고 있는 싱싱한 잎)가 더 있습니다. 이웃 포기가 가리는 양은 빼고 계산한 값입니다.
- 원하는 구성은 직접 뽑을 수 있습니다: `strawberry_plant.plant(bank, fruits, seed, lod, state="normal", crop=None, places=["middle", "high"], n_runner=1)`

### 노엽 위치 (`OLD_PLACE`)

| 이름 | 비율 | 어디에 있나 |
|---|---|---|
| `lip` | 24 % | 베드 턱을 넘어 앞벽에 늘어짐. 바로 보임 |
| `under` | 18 % | 통로 쪽 배지 위, 수관 아래. 일부 보임 |
| `middle` | 22 % | 잎자루 사이, 싱싱한 잎 아래 |
| `high` | 8 % | 싱싱한 잎 사이에 아직 서 있는 누런 잎 |
| `between` | 17 % | 옆 포기 쪽 |
| `inner` | 11 % | 베드 안쪽 |

`middle, high, between, inner`는 싱싱한 잎을 옆으로 젖히거나 다발로 쥐어야 보이는 경우가 많습니다. 서서 비스듬히 내려다보는 시선에서는 노엽의 약 48 %가 10 %도 안 보이고, 통로 높이에서 보면 약 20 %가 그렇습니다(이웃 포기까지 넣어 100장을 계산, 우리 모델 안의 값). 위치 비율은 사진 몇 장과 문헌으로 정한 추정값입니다. 실제 농가에서 센 자료는 찾지 못했습니다.

### 포기 상태와 착과량

- `STATE`: `normal`, `messy`(잎 정리 전, 노엽 3~5장), `cleaned`(정리 직후), `weak`. 장면의 비율은 `strawberry_scene.MIX`에서 바꿉니다.
- `CROP`: `normal`이 기본값으로 포기당 열매 약 11개, 빨간 열매 약 2~2.5개입니다. `commercial`은 적과하고 2~3일마다 따는 농가 수준(약 5.5개), `heavy`는 체험 농장 개장 직전 수준(약 15개)입니다.
- 이미 딴 열매의 마른 꽃자루, 잎을 딴 자리의 잎자루 밑동(`petiole_stub`), 배지 위 마른 잎 조각도 들어 있습니다.

노엽 색은 갈색 테두리만 생긴 초록 잎, 잎맥 사이 황화, 전체 노랑, 적갈색, 녹슨 갈색, 마른 잎으로 나뉩니다. 런너는 첫 자묘까지 길이, 마디, 뿌리 돌기, 위로 휘는 끝을 조사 수치에 맞췄습니다.

### 식물 점검 (GPU 없이 1분 안팎)

```bash
.venv/bin/python scripts/check_strawberry.py stats          # 포기당 장기 수, 열매 단계, 잎 면적 (뒤에 messy, cleaned, weak를 붙일 수 있음)
.venv/bin/python scripts/check_strawberry.py bed            # 빽빽한 베드 안에서 노엽이 보이는 비율
.venv/bin/python scripts/check_strawberry.py lod            # LOD 사이의 자세 차이, 잎을 뚫는 줄기
```

## 숨은 노엽 제거 테스트 (`sfgym/`, 딸기)

싱싱한 잎에 가려진 노엽을 한 손으로 드러내고 다른 손으로 떼는 과제입니다(`cfg.task = "hidden_old_leaf"`). 가리는 잎이 실제로 휘고, 놓으면 돌아오고, 상할 수 있습니다. 열매에 손이 닿으면 감점되고, `cfg.sim_trusses = True`로 열매 송이까지 물체로 만들 수 있습니다. 예제 코드는 `sfgym/__init__.py` 맨 위에 있습니다.

```bash
bash scripts/hidden_leaf.sh test      # 과제, 보상, 카메라, 기존 제거 테스트
bash scripts/hidden_leaf.sh table 4   # 노엽 한 장(4번)만 측정
bash scripts/hidden_leaf.sh table     # 가려진 노엽 25장 전체 측정, 약 3시간. 식물을 다시 만든 뒤에는 동작 탐색까지 17시간 이상 -> docs/hidden_leaf_results.md, tests/hidden_results.json 갱신
bash scripts/hidden_leaf.sh demo      # 동작 이미지 -> docs/img/removal
bash scripts/hidden_leaf.sh search    # 식물을 다시 만든 뒤 시험용 노엽 4장(0 2 4 5)의 시범 동작 다시 찾기, 1~2.5시간 (25장 전체는 table)
```

시범 동작의 성공 횟수(2026-12-29). **양옆 이웃 포기(plant_16, plant_17)까지 물체로 넣은 상태에서 동작을 찾고 쟀습니다**("포기 사이" 네 장은 왼쪽 이웃이 plant_01). 잎자루 강성, 떨어지는 힘, 모양, 위치를 무작위로 바꾼 24개 환경이고 열매 송이도 물체입니다. 노엽이 떨어지고, 우리 포기와 이웃 포기의 싱싱한 잎이 상하지 않고 제자리로 돌아오고, 송이가 다치지 않아야 성공입니다. 학습한 정책이 아니라 정확한 잎 위치를 아는 탐색 결과입니다. 24번 측정이라 오차가 큽니다(20번이면 대략 64~93 %).

괄호 안은 이웃을 그림으로 두고 찾은 예전 동작을 같은 조건에서 잰 값입니다.

| 노엽 | 위치 | 두 손, 옆으로 치우기 | 두 손, 다발쥐기 | 한 손 |
|---|---|---|---|---|
| plant_01 / old_leaf_51 | 아래쪽 | 24 (22) | 20 (10) | 23 (22) |
| plant_01 / old_leaf_53 | 아래쪽 | 19 (1) | 19 (19) | 23 (21) |
| plant_02 / old_leaf_50 | 위쪽 | 10 (0) | 11 (0) | 17 (13) |
| plant_04 / old_leaf_50 | 위쪽 | 18 (19) | 22 (11) | 20 (21) |
| plant_04 / old_leaf_51 | 위쪽 | 24 (16) | 16 (16) | 23 (22) |
| plant_05 / old_leaf_50 | 안쪽 | 6 (0) | 8 (0) | 19 (3) |
| plant_05 / old_leaf_51 | 안쪽 | 18 (0) | 10 (0) | 18 (0) |
| plant_07 / old_leaf_50 | 가운데 | 1 (0) | 16 (15) | 18 (0) |
| plant_07 / old_leaf_51 | 가운데 | 1 (0) | 0 (0) | 18 (0) |
| plant_07 / old_leaf_52 | 가운데 | 7 (0) | 3 (0) | 11 (0) |
| plant_08 / old_leaf_51 | 가운데 | 20 (13) | 20 (3) | 22 (9) |
| plant_08 / old_leaf_52 | 가운데 | 18 (0) | 18 (1) | 23 (20) |
| plant_08 / old_leaf_53 | 아래쪽 | 22 (5) | 18 (2) | 22 (20) |
| plant_10 / old_leaf_50 | 아래쪽 | 0 (0) | 0 (0) | 1 (0) |
| plant_12 / old_leaf_51 | 안쪽 | 5 (0) | 3 (0) | 17 (0) |
| plant_12 / old_leaf_52 | 안쪽 | 3 (0) | 8 (0) | 16 (0) |
| plant_13 / old_leaf_50 | 가운데 | 11 (0) | 4 (4) | 12 (15) |
| plant_13 / old_leaf_51 | 포기 사이 | 22 (18) | 19 (11) | 19 (16) |
| plant_13 / old_leaf_52 | 포기 사이 | 18 (17) | 20 (17) | 20 (18) |
| plant_13 / old_leaf_53 | 포기 사이 | 17 (19) | 21 (20) | 22 (22) |
| plant_13 / old_leaf_54 | 포기 사이 | 17 (16) | 9 (9) | 21 (21) |
| plant_14 / old_leaf_50 | 위쪽 | 17 (17) | 8 (0) | 24 (2) |
| plant_14 / old_leaf_51 | 위쪽 | 18 (0) | 17 (9) | 22 (0) |
| plant_14 / old_leaf_52 | 위쪽 | 17 (0) | 3 (0) | 14 (0) |
| plant_20 / old_leaf_50 | 가운데 | 21 (11) | 5 (0) | 24 (23) |
| **평균** | | **59 % (29 %)** | **50 % (25 %)** | **78 % (45 %)** |

- 한 손이 가장 잘됩니다. 다만 한 손은 탐색을 더 많이 했습니다(11장은 두 번). 그 덕도 조금 있습니다. 세 방식 중 가장 나은 것을 고르면 25장 중 14장이 80 % 이상, 23장이 50 % 이상입니다(잰 뒤에 고른 것이라 조금 후한 숫자입니다).
- plant_10/old_leaf_50은 여전히 안 됩니다. 열매 송이 줄기가 노엽 잎자루 바로 옆에 나란히 있습니다. 새 동작에서는 노엽이 거의 떨어지지 않고(24번 중 1~2번), 예전 동작에서는 송이가 같이 뜯깁니다.
- 노엽 자체는 96 % 떨어집니다. 실패의 대부분은 싱싱한 잎자루에 힘이 너무 걸리거나 젖힌 잎이 제자리로 돌아오지 못한 경우입니다.
- 이웃이 그림이면 예전 동작의 평균은 79 %, 70 %, 88 %였습니다. 빽빽한 재배에서는 이웃까지 넣고 찾아야 한다는 뜻입니다.

다시 재는 방법: `bash scripts/gpu_run.sh -m 6000 bash run.sh py tests/table_hidden.py --leaf 0 --hands 2 --trusses --beside plant_16_lod1,plant_17_lod1` (한 손은 `--hands 1`, 예전 동작은 `--alone`을 더함). 결과는 `/tmp/sfs/hidden/table_beside/`에, `--alone`이면 `table_beside_alone/`에 저장됩니다. `tests/hidden_results_beside.json`은 위 표의 원자료이고 자동으로 바뀌지 않습니다. 다른 이웃을 넣고 동작을 찾으려면 `sfgym/search_hidden.py --leaf 0 --modes one --beside <왼쪽>,<오른쪽>`을 쓰세요(한 장, 한 방식에 25분쯤).

양옆 포기까지 물체인 상태에서 새로 찾은 동작의 예입니다. 첫 그림은 한 손(plant_05/old_leaf_51, 위 줄은 바깥에서, 아래 줄은 손목 카메라에서), 둘째 그림은 다발쥐기(plant_08/old_leaf_51, 마지막 줄이 손목 카메라)입니다.

![한 손으로 노엽을 떼는 순서](docs/img/share/hidden_one_hand.jpg)

![잎자루 다발을 젖히고 노엽을 떼는 순서](docs/img/share/hidden_bunch.jpg)

송이를 그림으로 둔 결과, 노엽이 보이는 비율, 실패 이유는 `docs/hidden_leaf_results.md`에 있습니다.

학습할 때 할인율은 .995 이상을 권합니다. .99에서는 끝냈을 때의 이득이 사고 벌점에 비해 너무 작습니다.

한계: 로봇 팔 없이 손만 움직입니다. 한 포기의 잎끼리는 부딪히지 않습니다. `env.visible`은 실제보다 평균 6 %p쯤 높게 나올 수 있습니다. 힘 기준값은 상당수가 추정값입니다(`sfgym/organ_params.py`의 ASSUMED).

## 오이 온실

32 x 16 m 연동 비닐온실에 코코피트 배지 베드 9줄이 있습니다. 줄 간격(1.6 m)과 높이는 조사표의 A 구성(베드 윗면 0.6 m, 유인선 3.0 m)을 따릅니다. 줄기를 내려 키우는 방식(줄내림)이라 아래 줄기는 베드 옆에 눕혀 모아 둡니다. 앞쪽 식물은 장기별로 분리돼 있고(품종 백다다기 12종, 취청 4종), 먼 쪽은 4 m 단위로 병합했습니다.

| 라벨 | 내용 |
|---|---|
| `leaf`, `petiole` | 건강한 잎과 잎자루 |
| `old_leaf` | 제거할 노엽. `stage`는 `yellowing`(누렇게 변하는 중) 또는 `dry`(마름)이고, `yellowing`에서는 `severity`(0~1)가 변한 정도 |
| `ripe_fruit`, `unripe_fruit`, `flower`, `peduncle` | 수확할 열매, 자라는 열매, 꽃, 열매자루 |
| `side_shoot`, `tendril` | 곁순(제거 대상), 덩굴손 |
| `stem` | 원줄기. 자르면 안 되는 부분 |
| `clip`, `string`, `gutter`, `substrate`, `floor`, `structure` | 집게, 유인끈, 베드, 배지, 바닥, 온실 구조물 |
| `litter` | 바닥과 줄기 다발 위에 떨어진 마른 잎. 제거 대상이 아니므로 `old_leaf`와 구분했습니다 |

식물마다 `out/cucumber/plants/plant_XX_lodN.json`에 자르는 점, 떼는 점, 잡는 점, 중심이 있습니다. 온실 안 배치는 `out/scenes/cucumber_house_plants.json`에 있습니다.

```bash
export OMP_NUM_THREADS=2      # 순서를 지켜야 합니다. 전체 약 5분, GPU는 쓰지 않음
.venv/bin/python -c "from sfgen import cucumber_leaf as L, cucumber_plant as P; d='out/cucumber/textures'; L.build_leaf_bank(d, 2048, workers=4); P.build_yellowing(d, 3)"
.venv/bin/python -m sfgen.cucumber_parts out/cucumber/textures 2048
.venv/bin/python -m sfgen.cucumber_house textures && .venv/bin/python -m sfgen.cucumber_house parts
.venv/bin/python -m sfgen.cucumber_scene plants && .venv/bin/python -m sfgen.cucumber_scene scene
# 렌더: 이 장면은 텍스처가 많아서 준비 프레임을 늘리고 프레임당 샘플을 줄여야 안정적입니다
SF_WARM=50 SF_PER=3 bash scripts/gpu_run.sh -m 9000 bash run.sh render --usd out/scenes/cucumber_house.usda --mode pt --spp 128 --res 1920x1080 --out docs/img/final
```

## 검사

```bash
.venv/bin/python scripts/make_share.py --check                                   # 파일이 다 있는지
.venv/bin/python tests/check_lab.py b a                                          # 모형 열매끼리 겹치지 않는지
bash scripts/gpu_run.sh -m 4000 bash run.sh py tests/test_lab.py                 # 연구실 환경
bash scripts/gpu_run.sh -m 5500 bash run.sh py tests/test_removal.py             # 떼어내기 물리
bash scripts/gpu_run.sh -m 5500 bash run.sh py tests/test_reward.py --task fruit # 보상
```

각 시험은 항목마다 PASS 또는 FAIL과 잰 값을 출력합니다.

## 폴더

| 폴더 | 내용 |
|---|---|
| `sfgen/` | 생성기 (잎, 열매, 줄기, 식물, 온실, 재질, 장면) |
| `sfgym/` | 장기 제거 물리와 Isaac Lab 환경 |
| `docs/` | 조사 문서와 그림 |
| `scripts/`, `tests/` | 렌더, GPU 대기열, 묶음 만들기, 시험 |
| `out/` | 완성된 장면, 식물, 텍스처 |
| `runs/` | 학습 결과 |
| `assets_src/` | CC0 재질, HDRI, 소품과 `LICENSES.csv` |

근거 수치는 `docs/research_strawberry_plant.md`, `docs/research_strawberry_greenhouse.md`, `docs/research_strawberry_canopy.md`, `docs/research_strawberry_fruitload.md`, `docs/strawberry_gap_analysis.md`, `docs/research_cucumber.md`에 출처와 함께 있고, 추정값은 ASSUMED로 표시했습니다.

비교에 쓴 참고 사진(`refs/`)은 권리가 제각각이라 묶음에 넣지 않았습니다. 문서에 나오는 `refs/...` 경로는 출처 표시일 뿐이고, 사진을 텍스처로 쓰지 않았습니다.

## 라이선스와 출처

Copyright (c) 2026 Chanho.S of DfX

| 대상 | 라이선스 | 뜻 |
|---|---|---|
| 코드 | MIT (`LICENSE`) | 저작권 표시만 남기면 자유롭게 쓰고 고치고 배포할 수 있음 |
| 이 프로젝트가 만든 식물, 장면, 텍스처, 문서, 학습 모델 | CC BY 4.0 (`LICENSE-ASSETS.md`) | 출처와 바꾼 점을 밝히면 상업적으로도 쓸 수 있음 |
| `assets_src/`의 재질, HDRI, 소품 | CC0 (`assets_src/LICENSES.csv`) | 조건 없음 |
| Isaac Sim, Isaac Lab | 묶음에 없음, 각자의 라이선스 | 따로 설치 |

식물이나 장면을 쓸 때는 이렇게 적으면 됩니다: "smartfarm_sim" by Chanho.S of DfX, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). 바꾼 점이 있으면 함께 적어 주세요.

색과 무늬를 잴 때 참고한 CC BY 4.0 사진의 저작자는 `ATTRIBUTION.md`에 있습니다. 그 사진 자체는 묶음에 없습니다.
