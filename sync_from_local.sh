#!/bin/bash
# sync_from_local.sh（クラウド用リポジトリのルートで実行）
# 同期後の反映コマンド: git commit -am "Sync updated apps from local" && git push
set -e

LOCAL_DIR1="$HOME/Projects/local-amedas-apps"
LOCAL_DIR2="$HOME/Projects/local-meteo-apps"

# ローカル版をそのまま pages/ 配下へ上書きコピー
cp "$LOCAL_DIR2/app_MeteoSynoptic.py" ./pages/app_MeteoSynoptic.py
cp "$LOCAL_DIR1/app_surface.py" ./pages/app_surface.py
cp "$LOCAL_DIR1/app_MetViewer.py" ./pages/app_MetViewer.py

# app_SkewT.py はローカル専用機能（ERA5/MSM）を含むためコピーしない

git status -s
git diff --stat