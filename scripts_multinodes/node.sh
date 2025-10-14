# Activate your conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate best666

# Set environment variables
export TORCH_USE_CUDA_DSA=0
export CUDA_LAUNCH_BLOCKING=0
export WANDB_API_KEY=0162e19dc6318a6d9d478a5725918d81d726540a
export MASTER_PORT=29500

# This logic gets the list of your 4 nodes and picks the first as the head
nodes_array=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
head_node=${nodes_array[0]}
head_node_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname --ip-address)

# Set the port and create the head node address
port=6379
ip_head=$head_node_ip:$port
echo "IP Head will be: $ip_head"


# Start the Ray HEAD node in the background
echo "Starting HEAD node on $head_node..."
srun --nodes=1 --ntasks=1 -w "$head_node" \
    ray start --head --node-ip-address="$head_node_ip" --port=$port \
    --num-cpus "${SLURM_CPUS_PER_TASK:-192}" --num-gpus "${SLURM_GPUS_PER_TASK:-8}" --block &

# Wait a moment for the head node to start
sleep 10

# Start the Ray WORKER nodes in the background
worker_num=$((SLURM_JOB_NUM_NODES - 1))
for ((i = 1; i <= worker_num; i++)); do
    node_i=${nodes_array[$i]}
    echo "Starting WORKER $i at $node_i"
    srun --nodes=1 --ntasks=1 -w "$node_i" \
        ray start --address "$ip_head" \
        --num-cpus "${SLURM_CPUS_PER_TASK:-192}" --num-gpus "${SLURM_GPUS_PER_TASK:-8}" --block &
    sleep 5
done