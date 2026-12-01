# AWS P4d.24xlarge training runbook

How to stand up the training box and run the pipeline from the repo. Follow
after the quota increase ("P instances", 96 vCPUs, us-east-2) is APPROVED.

## 0. Pre-flight (spend $0; do all of this first)

Local verification already done and green:

- `python -m pytest -v` — 7 tests pass (engine core + throughput).
- Headless throughput measured: **255.9 games/sec/core** → ~24k/s on 96 vCPUs.
- BC training loop verified end-to-end (epoch tracks val loss down, checkpoint loads, forward pass OK).

## 1. Launch an instance (spot)

One `p4d.24xlarge` in `us-east-2`, spot, Ubuntu 22.04 (x86_64), with the role/public
subnet you set up.

```bash
# tag/name for tracking (rolls up under $380 budget easily):
aws ec2 run-instances \
  --region us-east-2 \
  --instance-type p4d.24xlarge \
  --instance-market-options 'InstanceMarketType=spot,SpotOptions={SpotInstanceType=one-time}' \
  --image-id <ubuntu-22.04-x86_64-ami> \
  --key-name <your-key> \
  --security-group-ids <sg> \
  --subnet-id <subnet> \
  --block-device-mappings '[{"DeviceName":"/dev/sda1","EBS":{"VolumeSize":200,"VolumeType":"gp3"}}]' \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=psgbot-train},{Key=project,Value=ps-general-bot}]'
```

- **AMI:** use `ubuntu/images/hvm-ssd/ubuntu-jammy-22.04-amd64-server-*` from
  `amazon/images` owner (`--owners amazon --filters 'Name=name,Values=ubuntu/images/hvm-ssd/ubuntu-jammy-22.04-amd64-server-*'`).
- **Limit time:** spot can be reclaimed; checkpoint/resume is native (Part 3).
- Note the public/IP; you'll `ssh` in as `ubuntu`.

## 2. Move data + code onto the box

Checkpoints and processed data are NOT in git (regenerable, large). Two ways:

**a) Scrape+process on the instance (cleanest, free beyond instance cost):**
```bash
git clone https://github.com/willgitdata/ps-general-bot.git
cd ps-general-bot
bash scripts/install_deps.sh          # torcch+CUDA, poke-engine w/ terastallization
python -m scripts.data_pipeline.scrape_replays --max-replays 3000 --min-rating 1300
python -m scripts.data_pipeline.preprocess --data-dir data/processed
```

**b) Transfer existing local checkpoints/data (if you want to resume, not restart):**
```bash
# from your Mac, after you've put them in S3:
aws s3 cp --recursive checkpoints/ s3://psgbot-checkpoints/checkpoints/   # optional
# on the instance:
aws s3 cp --recursive s3://psgbot-checkpoints/checkpoints/ ./checkpoints/
```

## 3. Run training

```bash
cd ps-general-bot
# Phase 1 — behavior cloning warm-start (the local-verified recipe):
python -m train.bc_train --data-dir data/processed --checkpoint-dir checkpoints/phase1 \
  --epochs 50 --batch-size 256 --device cuda --min-rating 0

# Phase 2 — league self-play PPO (the first-model gate):
python -m train.main --resume --epochs 100 --games-per-epoch 500 --device cuda
```

Checkpoint/resume is native — every epoch writes `best_model.pt`/`final_model.pt`,
so a spot reclaim only loses the in-progress epoch. Keep `checkpoints/` synced to
S3 on a timer if you want belt-and-suspenders:

```bash
# on the instance, optional background sync:
watch -n 600 'aws s3 sync --quiet checkpoints/ s3://psgbot-checkpoints/checkpoints/'
```

## 4. Eval + the #1 decision

```bash
# M1 gate: base policy vs SimpleHeuristicsPlayer
python -m train.evaluate --checkpoint checkpoints/phase1/best_model.pt --battles 100

# benchmark (private ladder)
python -m eval.benchmark --checkpoint checkpoints/phase1/best_model.pt --games 100
```

If base policy beats the heuristic and later the league model approaches
Foul Play's 2341/88 → invest T2 (full scaled run on the same box, `--epochs` up).
If it stalls and won't clear 2557 → **stop; don't spend T2 on a dead lane.**

## 5. Tear down (stop the bleeding after the run)

```bash
aws ec2 terminate-instances --region us-east-2 --instance-ids <i-...>
# also: aws s3 rm -r s3://psgbot-checkpoints/checkpoints  # if you don't want to keep the box's S3 copy
```

## Cost guard

- Spot p4d ~$8.60/hr. 100M games ≈ 1–2h ≈ **$10–20** (at 255.9 games/sec/core × 96).
- Even a full day of steady training ≈ **~$200**, inside the $380 envelope.
- Keep `Name=psgbot-train` tagged so cost explorer filters are trivial.
