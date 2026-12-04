#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$SCRIPT_DIR"
VENV_DIR="${FACE_ACCESS_VENV:-$SCRIPT_DIR/.venv-pi313}"
PYTHON="$VENV_DIR/bin/python"

usage() {
    echo '사용법: bash run_pi.sh [gui|run|enroll|users|delete|check|test] [옵션]'
    echo '옵션 없이 실행하면 화면이 있을 때 GUI, 없을 때 콘솔 인증을 실행합니다.'
    echo '등록: bash run_pi.sh enroll --name "이름"'
    echo '카메라 진단: bash run_pi.sh check --camera 0'
}

MODE="${1:-auto}"
if [[ $# -gt 0 ]]; then shift; fi
case "$MODE" in
    -h|--help) usage; exit 0 ;;
    auto|gui|run|enroll|users|delete|check|test) ;;
    *) usage >&2; exit 2 ;;
esac
case "$MODE" in
    auto|gui|run|enroll|users|delete)
        FINAL_DIR="$SCRIPT_DIR/../5-result"
        if [[ ! -f "$FINAL_DIR/run_pi.sh" ]]; then
            echo '최종 앱은 저장소의 5-result 폴더에 있습니다. 저장소 전체를 받은 뒤 다시 실행하세요.' >&2
            exit 2
        fi
        if [[ -n "${FACE_ACCESS_VENV:-}" ]]; then
            case "$FACE_ACCESS_VENV" in
                /*|[a-zA-Z]:/*) ;;
                *) export FACE_ACCESS_VENV="$SCRIPT_DIR/$FACE_ACCESS_VENV" ;;
            esac
        elif [[ ! -x "$FINAL_DIR/.venv-pi313/bin/python" && -x "$PYTHON" ]]; then
            export FACE_ACCESS_VENV="$VENV_DIR"
        fi
        exec bash "$FINAL_DIR/run_pi.sh" "$MODE" "$@"
        ;;
esac
if [[ ! -x "$PYTHON" ]]; then
    echo 'Pi용 설치를 먼저 실행하세요: bash setup_pi.sh' >&2
    exit 2
fi
"$PYTHON" check_pi.py --platform-only
export PYTHONUNBUFFERED=1
export PYTHONUTF8=1
case "$MODE" in
    check) exec "$PYTHON" check_pi.py "$@" ;;
    test) exec "$PYTHON" -m unittest discover -s tests -v "$@" ;;
esac
