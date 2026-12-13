#!/bin/bash
# Spark standalone cluster on EC2 for the NLP/ML notebook.
#   ./cluster.sh up [N]     package the environment, create the security group, start the master here, launch N workers
#   ./cluster.sh restart    after a lab session restart: start the stopped workers and the Spark daemons again
#   ./cluster.sh status     list workers registered with the master
#   ./cluster.sh down       terminate the workers (the security group and key are kept)
set -euo pipefail
export AWS_DEFAULT_REGION=us-east-1
cd ~/reddit-nlp-ml
CFG=cluster.cfg
SG_NAME=g8-spark-cluster
KEY_NAME=g8-spark-key
KEY_FILE=~/.ssh/$KEY_NAME.pem
WORKER_TYPE=m5.large
BUNDLE=s3://hala-bucket-2/reddit-nlp-ml/cluster/bundle.tar
SPARK_HOME=$HOME/reddit-nlp-ml/.venv/lib/python3.11/site-packages/pyspark

md() { local T; T=$(curl -s -X PUT -H "X-aws-ec2-metadata-token-ttl-seconds: 60" http://169.254.169.254/latest/api/token)
       curl -s -H "X-aws-ec2-metadata-token: $T" "http://169.254.169.254/latest/meta-data/$1"; }
SELF_ID=$(md instance-id); SELF_IP=$(md local-ipv4); AMI=$(md ami-id); AZ=$(md placement/availability-zone)
MAC=$(md mac); SUBNET=$(md network/interfaces/macs/$MAC/subnet-id); VPC=$(md network/interfaces/macs/$MAC/vpc-id)
wssh() { ssh -i "$KEY_FILE" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 "ubuntu@$1" "${@:2}"; }

start_master() {
  pkill -f deploy.master.Master || true; sleep 1
  SPARK_DAEMON_MEMORY=512m nohup "$SPARK_HOME/bin/spark-class" org.apache.spark.deploy.master.Master \
     --host "$SELF_IP" --port 7077 --webui-port 8080 > ~/spark-master.log 2>&1 &
  sleep 6; echo "master: spark://$SELF_IP:7077"
}

worker_script() {   # written to each worker; starts the Spark worker daemon
cat <<EOF
#!/bin/bash
export SPARK_HOME=$SPARK_HOME
export PYSPARK_PYTHON=/home/ubuntu/reddit-nlp-ml/.venv/bin/python
export SPARK_LOCAL_DIRS=/home/ubuntu/spark_tmp HF_HOME=/home/ubuntu/.cache/huggingface HF_HUB_OFFLINE=1
mkdir -p /home/ubuntu/spark_tmp
pkill -f deploy.worker.Worker || true; sleep 1
nohup \$SPARK_HOME/bin/spark-class org.apache.spark.deploy.worker.Worker spark://\$1:7077 --cores 2 --memory 6g \
   > /home/ubuntu/spark-worker.log 2>&1 &
EOF
}

status() { curl -s "http://$SELF_IP:8080/json/" | .venv/bin/python -c "
import json,sys; d=json.load(sys.stdin); a=[w for w in d['workers'] if w['state']=='ALIVE']
print(f\"{len(a)} alive workers, {sum(w['cores'] for w in a)} cores\")"; }

case "${1:-}" in
up)
  N=${2:-8}
  echo "== packaging the Python environment and models (one time)"
  if ! aws s3 ls "$BUNDLE" > /dev/null 2>&1; then
    tar -C / -cf - home/ubuntu/.local/share/uv/python home/ubuntu/reddit-nlp-ml/.venv home/ubuntu/.cache/huggingface \
      | aws s3 cp - "$BUNDLE" --expected-size 6000000000
  fi
  URL=$(aws s3 presign "$BUNDLE" --expires-in 21600)
  echo "== security group and key"
  SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values=$SG_NAME Name=vpc-id,Values=$VPC \
         --query 'SecurityGroups[0].GroupId' --output text)
  if [ "$SG" = "None" ]; then
    SG=$(aws ec2 create-security-group --group-name $SG_NAME --description "Group 8 Spark cluster (internal traffic)" \
           --vpc-id "$VPC" --query GroupId --output text)
    aws ec2 authorize-security-group-ingress --group-id "$SG" --ip-permissions "IpProtocol=-1,UserIdGroupPairs=[{GroupId=$SG}]" > /dev/null
  fi
  CUR=$(aws ec2 describe-instances --instance-ids "$SELF_ID" --query 'Reservations[0].Instances[0].SecurityGroups[].GroupId' --output text)
  if ! echo "$CUR" | grep -q "$SG"; then
    aws ec2 modify-instance-attribute --instance-id "$SELF_ID" --groups $CUR "$SG"
  fi
  if [ ! -f "$KEY_FILE" ]; then
    aws ec2 delete-key-pair --key-name $KEY_NAME > /dev/null 2>&1 || true
    aws ec2 create-key-pair --key-name $KEY_NAME --query KeyMaterial --output text > "$KEY_FILE"; chmod 600 "$KEY_FILE"
  fi
  echo "== Spark master"
  start_master
  echo "== launching $N workers ($WORKER_TYPE)"
  UD=$(mktemp)
  cat > "$UD" <<EOF
#!/bin/bash
exec > /var/log/g8-worker-setup.log 2>&1
set -x
apt-get update -y && DEBIAN_FRONTEND=noninteractive apt-get install -y openjdk-17-jre-headless
curl -sf "$URL" | tar -xf - -C /
cat > /home/ubuntu/start-worker.sh <<'WS'
$(worker_script)
WS
chmod +x /home/ubuntu/start-worker.sh; chown -R ubuntu:ubuntu /home/ubuntu
sudo -u ubuntu /home/ubuntu/start-worker.sh $SELF_IP
echo SETUP_DONE
EOF
  IDS=$(aws ec2 run-instances --image-id "$AMI" --instance-type $WORKER_TYPE --count "$N" --key-name $KEY_NAME \
          --subnet-id "$SUBNET" --security-group-ids "$SG" --associate-public-ip-address \
          --iam-instance-profile Name=LabInstanceProfile --user-data "file://$UD" \
          --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=30,VolumeType=gp3}' \
          --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=g8-spark-worker}]' \
          --query 'Instances[].InstanceId' --output text)
  echo "WORKER_IDS=\"$IDS\"" > $CFG; echo "SG=$SG" >> $CFG
  echo "workers: $IDS"
  aws ec2 wait instance-running --instance-ids $IDS
  echo "== waiting for workers to register (setup takes a few minutes)"
  for i in $(seq 1 60); do s=$(status 2>/dev/null || true); echo "  $s"; case "$s" in "$N alive"*) break;; esac; sleep 20; done
  ;;
restart)
  source $CFG
  aws ec2 start-instances --instance-ids $WORKER_IDS > /dev/null; aws ec2 wait instance-running --instance-ids $WORKER_IDS
  start_master
  IPS=$(aws ec2 describe-instances --instance-ids $WORKER_IDS --query 'Reservations[].Instances[].PrivateIpAddress' --output text)
  for ip in $IPS; do for i in $(seq 1 18); do wssh "$ip" "/home/ubuntu/start-worker.sh $SELF_IP" && break; sleep 10; done; done
  sleep 15; status
  ;;
status) status ;;
down) source $CFG; aws ec2 terminate-instances --instance-ids $WORKER_IDS --query 'TerminatingInstances[].CurrentState.Name' --output text ;;
*) sed -n 2,6p "$0"; exit 1 ;;
esac
