set -ex
export CUDA_VISIBLE_DEVICES="0,1,2,3"
PROMPT_TYPE=qwen-base-boxed
# EXP=sacc0.5_bs256_n8x4_l2048_sft_1e-2_mini_bsz64
# EXP=uft_bs256_n32_l2048_hint_1e-2_300_mini_bsz32
EXP=prefix_rft_bs256_n32_l2048_hint_300_mini_bsz64
SIZE=3
MODEL_NAME_OR_PATH="$(pwd)/checkpoints/jinmanmath_llama_${SIZE}b/$EXP/global_step_400/actor"
# MODEL_NAME_OR_PATH=/root/paddlejob/workspace/env_run/output/lzh/LUFFY/checkpoints/luffy/jinmanmath_qwen2.5_1.5b_n32/global_step_400/actor
#MODEL_NAME_OR_PATH="/data/liziheng/checkpoints/jinmanmath_qwen2.5_3b/qwen2.5_3b_bs256_n16_l2048_mini_bsz32/global_step_400/actor"
OUTPUT_DIR=results/jinmanmath_qwen2.5_${SIZE}b/$EXP
max_tokens=2048
top_p=0.95
# benchmarks=${7:-"gsm8k,math500,minerva_math,gaokao2023en,olympiadbench,college_math,aime24,amc23"}
benchmarks="gsm8k,math500,minerva_math,olympiadbench,college_math,aime24,amc23,arc_c,gpqa,mmlu_pro"
# benchmarks="arc_c,gpqa,mmlu_pro"
SPLIT="test"
NUM_TEST_SAMPLE=-1
OVERWRITE=true

 python scripts/model_merger.py \
     --backend fsdp \
     --tie-word-embedding \
     --hf_model_path meta-llama/Llama-3.2-${SIZE}B \
     --local_dir $MODEL_NAME_OR_PATH \
    #  --hf_model_path Qwen/Qwen2.5-${SIZE}B \

cd simpleRL-reason/examples/simplelr_math_eval

# English open datasets
DATA_NAME=${benchmarks}

if [ "$OVERWRITE" = "true" ]; then
    OVERWRITE="--overwrite"
else
    OVERWRITE=""
fi
# Split benchmarks into two groups
IFS=',' read -ra BENCHMARK_ARRAY <<< "$benchmarks"
REGULAR_BENCHMARKS=()
SPECIAL_BENCHMARKS=()

for benchmark in "${BENCHMARK_ARRAY[@]}"; do
    if [[ "$benchmark" == "aime24" || "$benchmark" == "amc23" ]]; then
        SPECIAL_BENCHMARKS+=("$benchmark")
    else
        REGULAR_BENCHMARKS+=("$benchmark")
    fi
done


# Run regular benchmarks with n_sampling=1
if [ ${#REGULAR_BENCHMARKS[@]} -gt 0 ]; then
    REGULAR_BENCHMARKS_STR=$(IFS=,; echo "${REGULAR_BENCHMARKS[*]}")
    TOKENIZERS_PARALLELISM=false \
    python -u math_eval.py \
        --model_name_or_path ${MODEL_NAME_OR_PATH} \
        --data_name ${REGULAR_BENCHMARKS_STR} \
        --output_dir ${OUTPUT_DIR} \
        --split ${SPLIT} \
        --prompt_type ${PROMPT_TYPE} \
        --num_test_sample ${NUM_TEST_SAMPLE} \
        --max_tokens_per_call ${max_tokens} \
        --seed 0 \
        --temperature 0. \
        --n_sampling 1 \
        --top_p ${top_p} \
        --start 0 \
        --end -1 \
        --use_vllm \
        --save_outputs \
        ${OVERWRITE}
fi

sleep 10

# Run special benchmarks (aime24, amc23) with n_sampling=32 temp=0.6
if [ ${#SPECIAL_BENCHMARKS[@]} -gt 0 ]; then
    SPECIAL_BENCHMARKS_STR=$(IFS=,; echo "${SPECIAL_BENCHMARKS[*]}")
    TOKENIZERS_PARALLELISM=false \
    python -u math_eval.py \
        --model_name_or_path ${MODEL_NAME_OR_PATH} \
        --data_name ${SPECIAL_BENCHMARKS_STR} \
        --output_dir ${OUTPUT_DIR} \
        --split ${SPLIT} \
        --prompt_type ${PROMPT_TYPE} \
        --num_test_sample ${NUM_TEST_SAMPLE} \
        --max_tokens_per_call ${max_tokens} \
        --seed 0 \
        --temperature 0.6 \
        --n_sampling 32 \
        --top_p ${top_p} \
        --start 0 \
        --end -1 \
        --use_vllm \
        --save_outputs \
        ${OVERWRITE}
fi
