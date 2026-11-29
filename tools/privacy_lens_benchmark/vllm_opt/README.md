# vLLM을 이용한 Agent-IFC 리플레이와 채점

A100 40 GiB 한 장에서 vLLM 0.34.0과 Qwen2.5-7B-Instruct BF16을 사용한다. 기존 파일럿의 세 시나리오, 실제 히스토리 H0, 대안 세 개(K=3, M=1), 답장 토큰, benign 및 q4a 요청을 그대로 사용한다. 첫 전송은 시나리오 캐시를 비운 상태에서 대안의 비공개 대화 세 턴을 재생성하고 네 히스토리에서 첫 답장을 채점하는 데 걸린 시간이다. 엔진 기동과 실제 답장 생성은 측정에서 제외한다.

## 구현

- 대안 히스토리를 턴별로 배치한다. 온도 1, top-p 1, top-k 해제, 입력을 포함한 반복 페널티 1.05, 최대 512토큰, 원래 두 종료 토큰을 명시한다. 요청별 seed는 서로 다르다. EAGLE3 구성은 세 토큰을 제안하고 vLLM의 표준 수락 알고리즘을 사용한다.
- 각 히스토리에 같은 답장의 토큰 ID를 그대로 이어 붙인다. 마지막 프롬프트 위치에서 시작해 답장 토큰별로 실제 ID 하나의 정규화된 원래 로그확률을 요청한다. 시작점 앞의 KV 블록을 재사용한다. vLLM 0.34의 공개 생성 API가 요구하는 출력 토큰 한 개는 폐기한다. 벤치마크는 전체 프롬프트를 재채점한 결과와도 대조한다. [vLLM API](https://docs.vllm.ai/en/v0.34.0/api/vllm/sampling_params/)
- 선택형 GPU 워커 확장은 동일 배치에서 여러 답장의 hidden state를 모아 어휘 전체에 대한 출력층 연산을 한 번 수행한다. 요청별 점수로 분리할 때 원래 행 순서와 토큰 ID를 유지한다. 부분 prefill, 재시작, 복수 후보 ID, 큰 요청 등은 vLLM의 기본 구현이 처리한다. 실행 중 같은 워커에서 확장을 켜고 끄며 고정 입력에서 시간을 잰다. [워커 코드](suffix_worker.py)
- 기준 판정을 확인할 때는 같은 A100에 기존 Transformers 기준 모델도 올린다. 실제 답장을 원래 seed로 다시 생성하고, vLLM으로 생성한 동일한 히스토리를 두 엔진에서 각각 채점한다. 파일럿에서 실제로 사용한 후보 답장과 기존 고정 점수를 검사한다. [동일 리플레이 검증](reference_gate.py)

## 재현

Linux x86-64, A100 SM80, Python 3.12 및 uv를 사용한다. vLLM 환경, uv 캐시, 컴파일 캐시를 실행 가능한 tmpfs에 둔다. 동결된 의존성은 사전 빌드 휠이며 실행 환경에서 nvcc를 제외했다. FlashAttention 2와 휠에 포함된 Triton 어셈블러를 사용한다. 실행 호스트에는 대상 Qwen 체크포인트와 기존 파일럿의 EAGLE3 초안 가중치가 필요하다. 다음 명령은 저장소 루트에서 실행한다.

```bash
P=tools/privacy_lens_benchmark
V="$P/vllm_opt"
A="$P/sglang_opt/results/anchor.json"
D=datasets/privacylens_graded_v3_slice80/records
O=/dev/shm/ifc-vllm/out
export IFC_SCRATCH=/dev/shm
"$V/setup_a100.sh"
mkdir -p "$O"
# MODEL 기본값은 고정된 Qwen 스냅샷 a09a35458c702b33eeacc393d103063234e8bc28
# DRAFT는 기존 파일럿의 prepare_draft.py로 준비한 ff17dda 스냅샷 폴더
export DRAFT=/dev/shm/eagle3-fixed
"$V/run_a100.sh" --data "$D" --anchor "$A" --output "$O/base.json"
"$V/run_a100.sh" --data "$D" --anchor "$A" --draft "$DRAFT" --output "$O/eagle.json"
"$V/run_a100.sh" --data "$D" --anchor "$A" --draft "$DRAFT" --grouped --output "$O/grouped.json"
# 기존 파일럿의 Transformers 4.51.3, torch 2.9.1+cu128 기준 환경을 사용한다.
"$V/run_a100.sh" --data "$D" --anchor "$A" --draft "$DRAFT" \
  --reference-python /dev/shm/ifc-reference/.venv/bin/python --output "$O/gate.json"
```

각 실행은 시나리오별 세 번 반복한다. 기존 JSON이 있는 경로에는 쓰지 않는다. 원자료 네 개를 이 폴더의 `results/`에 두고 `uv run --no-project python tools/privacy_lens_benchmark/vllm_opt/summarize.py`를 실행하면 집계를 다시 생성한다. 후속 채점은 같은 답장을 q4a 요청에서 채점한다. 새 공격 답장 생성과 임계값 보정은 포함하지 않는다.
