#!/usr/bin/env bash
# Run once on a fresh Ubuntu 24.04 EC2 instance:   bash aws_setup.sh https://github.com/YOU/MarketMind.git
set -euo pipefail
REPO="${1:?usage: aws_setup.sh <your-github-repo-url>}"
sudo apt-get update -y && sudo apt-get install -y git cron ca-certificates curl
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"
cd ~ && [ -d MarketMind ] || git clone "$REPO" MarketMind
cd MarketMind
[ -f .env ] || cp .env.example .env
mkdir -p data results demo_data
echo
echo "Next: edit .env (nano .env) and add MM_LLM_API_KEY, then log out and back in and run:"
echo "  cd ~/MarketMind && docker compose up -d --build"
echo "  docker compose run --rm nightly        # first fill: prices, news, model reading"
echo "  crontab deploy/crontab                 # daily refresh"
