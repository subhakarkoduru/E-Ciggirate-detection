#!/usr/bin/env bash
# Deploy script for eciggirate-api
# Usage:
#   ./deploy.sh              # deploy main branch
#   ./deploy.sh feature-x    # deploy a specific branch

set -euo pipefail

APP_DIR="/home/ec2-user/projects/projects/E-Ciggirate-detection/fastapivideostream"
REPO_ROOT="/home/ec2-user/projects/projects/E-Ciggirate-detection"
SERVICE_NAME="eciggirate-api"
BRANCH="${1:-main}"

echo "============================================"
echo " Deploying $SERVICE_NAME (branch: $BRANCH)"
echo "============================================"

cd "$REPO_ROOT"

echo ""
echo ">>> [1/4] Pulling latest code from origin/$BRANCH..."
git fetch origin
git checkout "$BRANCH"
git pull origin "$BRANCH"

echo ""
echo ">>> [2/4] Updating Python dependencies..."
cd "$APP_DIR"
source venv/bin/activate
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet

echo ""
echo ">>> [3/4] Restarting service..."
sudo systemctl restart "$SERVICE_NAME"

echo ""
echo ">>> [4/4] Verifying service health..."
sleep 3
if sudo systemctl is-active --quiet "$SERVICE_NAME"; then
    echo "    ✅ Service is running."

    if curl -sf -o /dev/null -w "%{http_code}" http://127.0.0.1:4000/docs | grep -q "200"; then
        echo "    ✅ Health check passed (HTTP 200 on /docs)"
    else
        echo "    ⚠️  Service is running but /docs didn't return 200. Check logs."
    fi

    echo ""
    sudo systemctl status "$SERVICE_NAME" --no-pager -l | head -8
else
    echo "    ❌ Service failed to start. Recent logs:"
    sudo journalctl -u "$SERVICE_NAME" -n 30 --no-pager
    exit 1
fi

echo ""
echo "============================================"
echo " ✅ Deploy complete at $(date)"
echo "============================================"
