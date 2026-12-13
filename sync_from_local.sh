#!/bin/bash
# sync_from_local.sh（クラウド用リポジトリのルートで実行）
set -e

LOCAL_DIR1="$HOME/Projects/local-amedas-apps/pages"
LOCAL_DIR2="$HOME/Projects/local-meteo-apps/pages"

# ローカル版をそのまま pages/ 配下へ上書きコピー
cp "$LOCAL_DIR2/app_MeteoSynoptic.py" ./pages/app_MeteoSynoptic.py
cp "$LOCAL_DIR1/app_surface.py" ./pages/app_surface.py
cp "$LOCAL_DIR1/app_MetViewer.py" ./pages/app_MetViewer.py

# ※ local-amedas-apps/pages/app_SkewT_web.py を同期対象にする場合は下の行のコメントを外す
# cp "$LOCAL_DIR1/app_SkewT_web.py" ./pages/app_SkewT.py

git status -s
git diff --stat
