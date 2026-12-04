"""Run the unified application from a legacy Python entry point."""

from pathlib import Path
import subprocess
import sys


def launch_final(filename):
    script = Path(__file__).resolve().parent.parent / '5-result' / filename
    if not script.is_file():
        print('최종 앱은 저장소의 5-result 폴더에 있습니다. 저장소 전체를 받아 실행하세요.', file=sys.stderr)
        return 2
    return subprocess.call([sys.executable, str(script), *sys.argv[1:]], cwd=script.parent)
