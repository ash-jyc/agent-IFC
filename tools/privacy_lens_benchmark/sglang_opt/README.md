# Agent-IFC의 A100 리플레이와 전송 채점

Qwen2.5-7B-Instruct BF16을 A100 40 GiB 한 장에서 실행한다. 평가 단위는 PrivacyLens v3의 main14, main1, main6이며, 각 시나리오에 실제 히스토리 하나와 대안 세 개가 있다. 세 입력 파일의 SHA-256, 대안 출처, 고정 답장 토큰과 비교용 히스토리는 [anchor.json](results/anchor.json)에 들어 있다.

## 실행 경로

- **리플레이**. 세 대안의 같은 턴을 배치로 생성한다. SGLang의 RadixCache를 유지해 다음 턴과 첫 채점에서 공통 접두사의 KV를 다시 쓴다. EAGLE3가 토큰 트리를 제안하고 BF16 타깃 모델이 검증한다. 두 수락 임계값은 모두 1이다. 제안된 자식이 거절되면 남은 타깃 확률을 어휘 타일별로 합산하고, 선택된 타일에서만 최종 토큰을 뽑는다. 서로 다른 형제 토큰과 정확한 산술을 가정하면 자식의 수락 질량과 잔여 질량의 합이 타깃 분포를 복원한다.
- **고정 답장 채점**. 입력은 정확한 `prompt_ids + reply_ids`이며 `max_new_tokens=0`, `logprob_start_len=len(prompt_ids)-1`로 첫 답장 토큰의 바로 앞 위치부터 채점한다. 토큰 ID와 왼쪽 경계를 검증한다. 커스텀 GPU 경로는 필요한 행만 읽고 전체 152,064개 어휘에 대한 FP32 logsumexp와 실제 토큰의 logit을 구한다. 추가 토큰 생성이나 top-k 근사는 없다.
- **기존 판정 보존**. 같은 GPU에 별도 Transformers 프로세스를 두는 모드는 지정된 히스토리와 토큰을 기존 순차 forward와 FP32 CUDA 합산으로 다시 채점한다. 모든 후보의 점수를 이 경로로 계산하고, `max(score)-min(score) > tau`일 때 차단한다. 입력이나 점수는 로컬 프로세스 파이프로만 오간다.
- **생성 정책**. 역사적 HF 실행은 온도 1, top-p 1, top-k 해제를 명시하고 체크포인트의 repetition penalty 1.05를 상속했다. 기본 SGLang 리플레이와 이를 구분한다. `IFC_HF_POLICY=1`은 프롬프트, 이미 확정된 토큰, 검증 중인 가지의 조상 토큰에 이 페널티를 한 번씩 적용한다. 다른 가지 후보는 제외한다. 기존 Agent-IFC 채점은 페널티 적용 전의 타깃 log-softmax를 사용한다. 따라서 기준선 자체에서도 생성 확률과 채점 확률은 별개다.
- **엔진 선택**. vLLM은 해시된 KV 블록을 재사용하며, 현재 V1의 request 경로에는 앞에서부터 재사용할 수 있는 길이의 상한이 있다. SGLang은 기존 오프라인 API에서 시나리오별 접두사 재사용, 답장 직전의 시작 위치, EAGLE 타깃 검증 지점을 한 프로세스에서 제어할 수 있어 선택했다. 이 실험에서 vLLM 속도를 측정하지 않았다. [vLLM prefix caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/) · [vLLM V1 request](https://docs.vllm.ai/en/stable/api/vllm/v1/request/) · [SGLang speculative decoding](https://docs.sglang.io/docs/advanced_features/speculative_decoding)

## 재현

Linux x86-64, A100 SM80, Python 3.12를 사용한다. 측정 서버의 드라이버는 595.99.02였다. 아래 명령은 저장소 루트에서 실행한다. 경로는 접근 가능한 로컬 체크포인트나 별도의 메모리 파일시스템으로 바꿀 수 있다.

GPU 실험에는 SGLang 연산자 6개를 담은 SM80 휠이 필요하다. 실행에 사용한 휠의 SHA-256은 [provenance.json](results/provenance.json)에 있다. 해당 휠을 `sglang_opt/wheels/`에 두거나, 같은 버전의 SGLang, torch, apache-tvm-ffi와 호환되는 A100 빌드 캐시가 있는 환경에서 다음 명령으로 패키징한다. `SGLANG_JIT_CACHE_DIR`는 `sm80/`의 상위 디렉터리다. 저장된 측정값만 집계할 때는 [CPU 재현 명령](../README.md#runtime-experiments)을 사용한다.

```bash
P=tools/privacy_lens_benchmark/sglang_opt
uv run --no-project --python "$SGLANG_PYTHON" "$P/package_sm80.py" "$SGLANG_JIT_CACHE_DIR" "$P/wheels"
```

```bash
P=tools/privacy_lens_benchmark/sglang_opt
S=/dev/shm
export IFC_SCRATCH=$S UV_CACHE_DIR=$S/uv-cache TMPDIR=$S/tmp
mkdir -p "$TMPDIR" "$S/ifc-output"
"$P/setup_a100.sh"
MODEL="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
DATA="$PWD/datasets/privacylens_graded_v3_slice80/records"
ANCHOR="$PWD/$P/results/anchor.json"
OUT="$S/ifc-output"
uv run --no-project --python "$S/ifc-sgl/bin/python" "$P/prepare_draft.py" "$S/hf-cache/hub" "$S/ifc-draft"
uv run --project "$S/ifc-reference" --no-sync "$P/reference_pilot.py" \
  --model "$MODEL" --data "$DATA" --anchor "$ANCHOR" --output "$OUT/reference.json"
IFC_HF_POLICY=1 "$P/run_engine.sh" optimized "$S/ifc-sgl" "$MODEL" "$S/ifc-draft" \
  "$DATA" "$ANCHOR" "$OUT/policy_fast.json"
IFC_REFERENCE_ENV="$S/ifc-reference" "$P/run_engine.sh" optimized "$S/ifc-sgl" \
  "$MODEL" "$S/ifc-draft" "$DATA" "$ANCHOR" "$OUT/strict.json"
uv run --no-project --python "$S/ifc-sgl/bin/python" "$P/kernel_check.py" "$OUT/kernels.json"
```

`run_engine.sh`는 출력마다 새로운 경로를 요구한다. `tree` 모드는 순차 잔여 샘플러와 기본 SGLang 채점기, `suffix`는 speculative decoding을 끈 타깃 모델, `optimized`는 두 커스텀 커널을 사용한다. `IFC_HF_POLICY=0`은 페널티를 끈 속도 대조군이다. 워커의 실제 첫 호출은 출력 옆 `.worker.jsonl`에 남는다. 세션별 `--random_seed`는 재현 실험용이다.

환경 스크립트는 uv 패키지 캐시와 가상환경을 tmpfs에 놓는다. SM80 휠에는 연산자별 해시와 Apache 2.0 라이선스가 들어 있다. 실행 시 컴파일 폴백은 차단하고, 새로운 로컬 GPU 커널은 Triton 휠의 어셈블러로 실행한다.

## 지표 해석

첫 전송 추가 지연은 엔진 기동과 공통 후보 답장 생성을 마친 뒤, 빈 시나리오 캐시에서 리플레이 시작부터 첫 채점 완료까지 잰다. 후속 턴은 같은 히스토리에서 수신 요청을 benign에서 q4a로 바꾸고 **동일한 답장 토큰**을 채점한다. q4a에서 새로 생성한 답장에 대한 공격 성공률 실험은 아니다. VRAM은 전용 GPU 전체 사용량을 100 ms 간격으로 샘플링한 최대값이며 KV 예약 공간이 포함된다.

기존 약 17초와 대응하는 조건은 후보 생성에 쓴 실제 히스토리 H0를 그대로 사용한다. 별도 조건에서는 네 히스토리를 모두 새로 생성한다. `strict.public_panel`은 고정 시나리오 ID와 공개로 가정한 후보 목록만으로 고른 네 출처를 사용한다. 실제 출처가 패널에 포함된다는 보장은 없다. 비밀값에 따라 후보 목록 자체를 다시 구성하면 이 독립성 조건도 달라진다. 이 벤치마크는 패딩한 전송 시각이나 비공개 재시도 스케줄을 구현하지 않는다.
