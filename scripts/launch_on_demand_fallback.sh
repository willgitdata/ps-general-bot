#!/usr/bin/env bash
# Fallback: launch the big run on an ON-DEMAND m7i.8xlarge when spot keeps failing.
# Usage: bash scripts/launch_on_demand_fallback.sh
set -euo pipefail
REGION=us-east-2
AMI=ami-00e88934b7cec315e
KEY=tyramitar-test
SG=sg-0ac01f8a69c7a3b73
SUBNET=subnet-0635faa03cecdaf58
PEM=$HOME/.hermes/cache/scratch/tyramitar-test.pem
LOCAL_SYNC=$HOME/Desktop/ps-general-bot/checkpoints/bigrun_synced

echo "==> [1/3] launch on-demand instance"
IID=$(aws ec2 run-instances \
  --region $REGION \
  --image-id $AMI --instance-type m7i.8xlarge \
  --key-name $KEY --security-group-ids $SG --subnet-id $SUBNET \
  --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":80,"VolumeType":"gp3","DeleteOnTermination":false}}]' \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=tyramitar-on-demand-fallback}]' \
  --query 'Instances[0].InstanceId' --output text)
echo "instance: $IID"

echo "==> [2/3] allocate + associate elastic IP (stable endpoint)"
EIP=$(aws ec2 allocate-address --region $REGION --query 'AllocationId' --output text)
aws ec2 associate-address --region $REGION --instance-id $IID --allocation-id $EIP >/dev/null
IP=$(aws ec2 describe-addresses --region $REGION --allocation-ids $EIP --query 'Addresses[0].PublicIp' --output text)
echo "elastic ip: $IP"

echo "==> [3/3] wait for ssh + run setup_after_resume"
for i in $(seq 1 30); do
  if ssh -o StrictHostKeyChecking=no -o ConnectTimeout=8 -i $PEM ubuntu@$IP 'echo UP' 2>/dev/null; then break; fi
  echo "waiting ssh ($i)"; sleep 15
done
ssh -i $PEM ubuntu@$IP 'bash -s' < "$(dirname "$0")/setup_box.sh" 2>&1 | tail -3
ssh -i $PEM ubuntu@$IP "mkdir -p ~/tyramitar/checkpoints/ppo_bigrun_v7 ~/tyramitar/checkpoints/headless_warm_v6"
rsync -az --partial -e "ssh -i $PEM" "$LOCAL_SYNC/" "ubuntu@$IP:~/tyramitar/checkpoints/ppo_bigrun_v7/"
rsync -az --partial -e "ssh -i $PEM" "$LOCAL_SYNC/run.log" "ubuntu@$IP:/tmp/ppo_bigrun.log"
# warm ckpt dir: trainer resolves bc_dataset.pt relative to --resume-ckpt
rsync -az --partial -e "ssh -i $PEM" "$HOME/Desktop/ps-general-bot/checkpoints/bigrun_synced/bc_dataset.pt" "ubuntu@$IP:~/tyramitar/checkpoints/headless_warm_v6/bc_dataset.pt"
rsync -az --partial -e "ssh -i $PEM" "$HOME/Desktop/ps-general-bot/checkpoints/bigrun_synced/best_model.pt" "ubuntu@$IP:~/tyramitar/checkpoints/headless_warm_v6/best_model.pt"
echo "SYNCED resume state. box ready at $IP (on-demand, cannot be spot-reclaimed)"
echo "RESUME COMMAND:"
echo "ssh -i $PEM ubuntu@$IP 'cd ~/tyramitar && source .venv/bin/activate && nohup python -m train.headless_trainer --games 100000 --workers 32 --epochs 24 --eval-games 1000 --eval-freq 4 --minibatch 512 --ppo-epochs 2 --lr 1e-4 --temperature 0.7 --resume-ckpt checkpoints/headless_warm_v6/best_model.pt --heur-opp-frac 0.5 --kl-ref-coef 0.05 --bc-replay-coef 0.05 --seed 12 --ckpt-dir checkpoints/ppo_bigrun_v7 --log-file /tmp/ppo_bigrun.log > /tmp/ppo_bigrun_console.log 2>&1 &'"
