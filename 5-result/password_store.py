# 비밀번호 2차 인증용 저장·검증. 필수 모듈: 없음(파이썬 기본 모듈만 사용).
# 비밀번호 글자는 파일에 저장하지 않는다. password.json에는 PBKDF2-SHA256 해시와 salt만 둔다.
# 파일이 없으면 기본 비밀번호(1234)로 처음 한 번 만든다. 시연 전에 꼭 바꿀 것.
# 변경: python password_store.py   (새 비밀번호를 두 번 입력)

from pathlib import Path
import getpass
import hashlib
import hmac
import json
import os
import secrets
import sys

PASSWORD_PATH = Path(__file__).with_name('password.json')
DEFAULT_PASSWORD = '1234'
MIN_LENGTH, MAX_LENGTH = 4, 8     # 화면 숫자패드로 넣을 수 있는 길이
ALGORITHM = 'pbkdf2_sha256'
ITERATIONS = 200_000


class PasswordError(RuntimeError):
    """비밀번호 파일을 읽거나 쓸 수 없음. 부르는 쪽은 문을 열지 않는다."""


def valid_password(password):
    return (isinstance(password, str) and password.isascii() and password.isdigit()
            and MIN_LENGTH <= len(password) <= MAX_LENGTH)


def _digest(password, salt, iterations):
    return hashlib.pbkdf2_hmac('sha256', password.encode('ascii'), salt, iterations)


def save_password(password, path=PASSWORD_PATH):
    if not valid_password(password):
        raise PasswordError(f'비밀번호는 숫자 {MIN_LENGTH}~{MAX_LENGTH}자리여야 합니다.')
    path = Path(path)
    salt = secrets.token_bytes(16)
    record = {'algorithm': ALGORITHM, 'iterations': ITERATIONS, 'salt': salt.hex(),
              'hash': _digest(password, salt, ITERATIONS).hex()}
    temporary = path.with_name(path.name + '.tmp')
    try:
        temporary.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
        if os.name == 'posix':
            os.chmod(temporary, 0o600)   # 다른 계정이 읽지 못하게
        os.replace(temporary, path)      # 쓰다가 꺼져도 이전 파일이 남도록 한 번에 교체
    except OSError as exc:
        raise PasswordError(f'비밀번호 파일을 저장할 수 없습니다: {path} ({exc})') from exc


def _load(path):
    path = Path(path)
    if not path.exists():
        save_password(DEFAULT_PASSWORD, path)
    try:
        record = json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(record, dict) or record.get('algorithm') != ALGORITHM:
            raise ValueError('지원하지 않는 형식')
        iterations = record['iterations']
        if type(iterations) is not int or not 10_000 <= iterations <= 10_000_000:
            raise ValueError('반복 횟수 오류')
        salt, expected = bytes.fromhex(record['salt']), bytes.fromhex(record['hash'])
        if len(salt) < 8 or len(expected) != 32:
            raise ValueError('salt 또는 해시 길이 오류')
        return salt, expected, iterations
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PasswordError(f'비밀번호 파일을 읽을 수 없습니다: {path} ({exc})') from exc


def ensure_password(path=PASSWORD_PATH):
    """파일이 없으면 기본 비밀번호로 만들고, 있으면 형식만 확인."""
    _load(path)


def verify_password(password, path=PASSWORD_PATH):
    """맞으면 True. 형식이 틀린 입력은 파일을 읽지 않고 False. 파일 오류는 PasswordError."""
    if not valid_password(password):
        return False
    salt, expected, iterations = _load(path)
    return hmac.compare_digest(_digest(password, salt, iterations), expected)


def uses_default_password(path=PASSWORD_PATH):
    return verify_password(DEFAULT_PASSWORD, path)


if __name__ == '__main__':
    try:
        first = getpass.getpass(f'새 비밀번호(숫자 {MIN_LENGTH}~{MAX_LENGTH}자리, 화면에 표시되지 않음): ')
        if first != getpass.getpass('한 번 더 입력: '):
            raise PasswordError('두 입력이 서로 다릅니다. 비밀번호를 바꾸지 않았습니다.')
        save_password(first)
        print(f'비밀번호를 바꿨습니다: {PASSWORD_PATH.name}')
    except PasswordError as exc:
        print(f'안내: {exc}', file=sys.stderr)
        raise SystemExit(1)
    except (KeyboardInterrupt, EOFError):
        raise SystemExit(1)
