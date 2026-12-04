# 비밀번호 2차 인증용 저장·검증. 필수 모듈: 없음(파이썬 기본 모듈만 사용).
# 비밀번호는 숫자 4자리. 글자는 파일에 저장하지 않고 PBKDF2-SHA256 해시와 salt만 password.json에 둔다.
#   공용 비밀번호: 개인 비밀번호가 없는 등록자에게 쓴다. 파일이 없으면 기본값(1234)으로 처음 한 번 만든다.
#   개인 비밀번호: 등록자 이름별로 따로 저장한다. 개인 비밀번호가 있는 사람은 공용 비밀번호로 통과할 수 없다.
# 변경 (5-result 폴더에서):
#   python password_store.py                 공용 비밀번호 변경
#   python password_store.py --name 홍길동    홍길동의 개인 비밀번호 설정·변경
#   python password_store.py --name 홍길동 --delete   개인 비밀번호 삭제(공용으로 돌아감)
#   python password_store.py --list          개인 비밀번호가 있는 이름 목록

from pathlib import Path
import argparse
import getpass
import hashlib
import hmac
import json
import os
import secrets
import sys

PASSWORD_PATH = Path(__file__).with_name('password.json')
DEFAULT_PASSWORD = '1234'
MIN_LENGTH = MAX_LENGTH = 4       # 숫자 4자리 고정
ALGORITHM = 'pbkdf2_sha256'
ITERATIONS = 200_000


class PasswordError(RuntimeError):
    """비밀번호 파일을 읽거나 쓸 수 없음. 부르는 쪽은 문을 열지 않는다."""


def valid_password(password):
    return (isinstance(password, str) and password.isascii() and password.isdigit()
            and MIN_LENGTH <= len(password) <= MAX_LENGTH)


def _digest(password, salt, iterations):
    return hashlib.pbkdf2_hmac('sha256', password.encode('ascii'), salt, iterations)


def _entry(password, iterations):
    salt = secrets.token_bytes(16)
    return {'salt': salt.hex(), 'hash': _digest(password, salt, iterations).hex()}


def _parse(entry):
    salt, expected = bytes.fromhex(entry['salt']), bytes.fromhex(entry['hash'])
    if len(salt) < 8 or len(expected) != 32:
        raise ValueError('salt 또는 해시 길이 오류')
    return salt, expected


def _write(record, path):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    try:
        temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        if os.name == 'posix':
            os.chmod(temporary, 0o600)   # 다른 계정이 읽지 못하게
        os.replace(temporary, path)      # 쓰다가 꺼져도 이전 파일이 남도록 한 번에 교체
    except OSError as exc:
        raise PasswordError(f'비밀번호 파일을 저장할 수 없습니다: {path} ({exc})') from exc


def _load(path):
    """파일 전체를 읽어 형식을 확인. 없으면 기본 공용 비밀번호로 만든다."""
    path = Path(path)
    if not path.exists():
        _write({'algorithm': ALGORITHM, 'iterations': ITERATIONS, **_entry(DEFAULT_PASSWORD, ITERATIONS), 'users': {}}, path)
    try:
        record = json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(record, dict) or record.get('algorithm') != ALGORITHM:
            raise ValueError('지원하지 않는 형식')
        iterations = record['iterations']
        if type(iterations) is not int or not 10_000 <= iterations <= 10_000_000:
            raise ValueError('반복 횟수 오류')
        _parse(record)
        users = record.setdefault('users', {})   # 예전 파일에는 개인 비밀번호 칸이 없음
        if not isinstance(users, dict):
            raise ValueError('개인 비밀번호 형식 오류')
        for entry in users.values():
            _parse(entry)
        return record
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PasswordError(f'비밀번호 파일을 읽을 수 없습니다: {path} ({exc})') from exc


def ensure_password(path=PASSWORD_PATH):
    """파일이 없으면 기본 공용 비밀번호로 만들고, 있으면 형식만 확인."""
    _load(path)


def save_password(password, path=PASSWORD_PATH, name=None):
    """name이 없으면 공용 비밀번호, 있으면 그 등록자의 개인 비밀번호를 저장."""
    if not valid_password(password):
        raise PasswordError(f'비밀번호는 숫자 {MAX_LENGTH}자리여야 합니다.')
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise PasswordError('등록자 이름이 비어 있습니다.')
    record = _load(path)
    if name is None:
        record.update(_entry(password, record['iterations']))
    else:
        record['users'][name] = _entry(password, record['iterations'])
    _write(record, path)


def delete_password(name, path=PASSWORD_PATH):
    """개인 비밀번호 삭제. 있었으면 True. 그 사람은 다시 공용 비밀번호를 쓴다."""
    if not Path(path).exists():
        return False
    record = _load(path)
    if record['users'].pop(name, None) is None:
        return False
    _write(record, path)
    return True


def has_personal_password(name, path=PASSWORD_PATH):
    return name in _load(path)['users']


def personal_names(path=PASSWORD_PATH):
    return sorted(_load(path)['users'])


def verify_password(password, path=PASSWORD_PATH, name=None):
    """맞으면 True. 개인 비밀번호가 있는 name은 그 비밀번호로만, 없으면 공용 비밀번호로 확인.
    형식이 틀린 입력은 파일을 읽지 않고 False. 파일 오류는 PasswordError."""
    if not valid_password(password):
        return False
    record = _load(path)
    salt, expected = _parse(record['users'][name] if name is not None and name in record['users'] else record)
    return hmac.compare_digest(_digest(password, salt, record['iterations']), expected)


def uses_default_password(path=PASSWORD_PATH):
    return verify_password(DEFAULT_PASSWORD, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description='비밀번호 2차 인증의 공용·개인 비밀번호 관리 (숫자 4자리)')
    parser.add_argument('--name', help='개인 비밀번호를 정할 등록자 이름 (없으면 공용 비밀번호)')
    parser.add_argument('--delete', action='store_true', help='--name의 개인 비밀번호 삭제')
    parser.add_argument('--list', action='store_true', help='개인 비밀번호가 있는 이름 목록')
    args = parser.parse_args(argv)
    path = PASSWORD_PATH
    try:
        if args.list:
            names = personal_names(path)
            print('\n'.join(names) if names else '개인 비밀번호가 있는 등록자가 없습니다.')
            return 0
        if args.delete:
            if not args.name:
                raise PasswordError('--delete는 --name과 함께 씁니다.')
            print(f'{args.name}: 개인 비밀번호를 지웠습니다. 공용 비밀번호를 씁니다.' if delete_password(args.name, path)
                  else f'{args.name}: 개인 비밀번호가 없습니다.')
            return 0
        target = f'{args.name}의 개인 비밀번호' if args.name else '공용 비밀번호'
        first = getpass.getpass(f'새 {target}(숫자 {MAX_LENGTH}자리, 화면에 표시되지 않음): ')
        if first != getpass.getpass('한 번 더 입력: '):
            raise PasswordError('두 입력이 서로 다릅니다. 비밀번호를 바꾸지 않았습니다.')
        save_password(first, path, name=args.name)
        print(f'{target}를 저장했습니다: {path.name}')
        return 0
    except PasswordError as exc:
        print(f'안내: {exc}', file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
