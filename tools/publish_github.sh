#!/usr/bin/env bash
# 把本仓库发布到 GitHub（开源）。需要一个有 repo 权限的 Personal Access Token。
#
#   1) 生成 token：https://github.com/settings/tokens  （勾选 repo）
#   2) 运行：
#        GITHUB_TOKEN=ghp_xxx GITHUB_USER=你的用户名 bash tools/publish_github.sh
#
# 可选环境变量：
#   REPO_NAME   仓库名，默认 airplane_pv
#   PRIVATE     1 = 私有仓库，默认 0（开源）
#   DESCRIPTION 仓库简介
set -euo pipefail

: "${GITHUB_TOKEN:?需要 GITHUB_TOKEN 环境变量（有 repo 权限的 PAT）}"
: "${GITHUB_USER:?需要 GITHUB_USER 环境变量（GitHub 用户名）}"
REPO_NAME="${REPO_NAME:-airplane_pv}"
PRIVATE="${PRIVATE:-0}"
DESCRIPTION="${DESCRIPTION:-手势操控的 3D 星际飞行躲避游戏 · Python + OpenGL + MediaPipe，全程序化美术}"

cd "$(dirname "$0")/.."
API="https://api.github.com"

echo "==> 检查是否已登录（/user）"
login=$(curl -sS -H "Authorization: Bearer $GITHUB_TOKEN" \
             -H "Accept: application/vnd.github+json" "$API/user" \
        | python -c "import sys,json;print(json.load(sys.stdin).get('login',''))")
if [ -z "$login" ]; then
  echo "token 无效或没有权限" >&2
  exit 1
fi
echo "    已认证为：$login"
[ "$login" != "$GITHUB_USER" ] && echo "    注意：token 属于 $login，与 GITHUB_USER=$GITHUB_USER 不同，按 $login 建仓库"

echo "==> 创建仓库 $login/$REPO_NAME"
code=$(curl -sS -o /tmp/gh_create.json -w "%{http_code}" \
  -X POST -H "Authorization: Bearer $GITHUB_TOKEN" \
  -H "Accept: application/vnd.github+json" "$API/user/repos" \
  -d "$(python - "$REPO_NAME" "$DESCRIPTION" "$PRIVATE" <<'PY'
import json, sys
print(json.dumps({
    "name": sys.argv[1],
    "description": sys.argv[2],
    "private": sys.argv[3] == "1",
    "has_issues": True,
    "has_wiki": False,
    "has_projects": False,
}))
PY
)")
case "$code" in
  201) echo "    创建成功" ;;
  422) echo "    仓库已存在，直接推送" ;;
  *)   echo "    创建失败 HTTP $code"; cat /tmp/gh_create.json; exit 1 ;;
esac

echo "==> 设置 remote 并推送"
git remote remove origin 2>/dev/null || true
git remote add origin "https://${login}:${GITHUB_TOKEN}@github.com/${login}/${REPO_NAME}.git"
git push -u origin main

# 推完把 token 从 remote 里抹掉，别留在 .git/config
git remote set-url origin "https://github.com/${login}/${REPO_NAME}.git"

echo
echo "完成：https://github.com/${login}/${REPO_NAME}"
