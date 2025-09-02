set -x

if [ "$#" -lt 2 ]; then
    echo "Usage: run_qwen_05_sp2.sh <nproc_per_node> <save_path> [other_configs...]"
    exit 1
fi

nproc_per_node=$1
save_path=$2

# Shift the arguments so $@ refers to the rest
shift 2

torchrun --standalone --nnodes=1 --nproc_per_node=$nproc_per_node \
     -m verl.trainer.fsdp_sft_trainer \
    data.train_files=./data/math345/train.parquet \
    data.val_files=./data/math345/test.parquet \
    data.prompt_key=question \
    data.response_key=answer \
    data.max_length=3072 \
    optim.lr=1e-4 \
    data.micro_batch_size=4 \
    model.partial_pretrain=/model/liziheng/hf-models/Qwen2.5-0.5B-Instruct \
    model.use_liger=True \
    trainer.total_epochs=10 \
    trainer.default_local_dir=$save_path \
    trainer.project_name=verl_grpo_math345 \
    trainer.experiment_name=sft-qwen2.5_0.5b \
    trainer.logger=['console'] \
    trainer.default_hdfs_dir=null $@ \
    ulysses_sequence_parallel_size=2 \
    use_remove_padding=true
