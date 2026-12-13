#!/bin/bash
# sync_from_local.sh（クラウド用リポジトリのルートで実行）
# 同期後の反映コマンド: git commit -am "Sync updated apps from local" && git push
set -e

LOCAL_DIR1="$HOME/Projects/local-amedas-apps/pages"
LOCAL_DIR2="$HOME/Projects/local-meteo-apps/pages"

# ローカル版をそのまま上書きコピーする3本（必要に応じて pages/ を付与）
cp "$LOCAL_DIR2/app_MeteoSynoptic.py" ./app_MeteoSynoptic.py
cp "$LOCAL_DIR1/app_surface.py" ./app_surface.py
cp "$LOCAL_DIR1/app_MetViewer.py" ./app_MetViewer.py

# app_SkewT.py はローカル専用機能（ERA5/MSM）を含むためコピーしない

git status -s
git diff --stat