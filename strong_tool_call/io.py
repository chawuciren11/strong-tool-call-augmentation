"""Input validation and atomic JSON writes."""
import hashlib
import json
from pathlib import Path
from .runtime import extract_events, no_duplicate_keys


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_trajectory(path):
    row = json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=no_duplicate_keys)
    if not isinstance(row, dict) or not isinstance(row.get('instance_id'), str) or not row['instance_id']:
        raise ValueError('Expected a trajectory object with a nonempty instance_id')
    messages = row.get('messages')
    if not isinstance(messages, list) or not messages:
        raise ValueError('Expected a nonempty messages list')
    assistants = 0
    for m in messages:
        if not isinstance(m, dict) or m.get('role') not in ('system', 'user', 'assistant', 'tool'):
            raise ValueError('Every message must have role system/user/assistant/tool')
        if m.get('content') is not None and not isinstance(m['content'], str):
            raise ValueError('Message content must be a string or null')
        if m['role'] == 'assistant':
            assistants += 1
            if not isinstance(m.get('parts'), list):
                raise ValueError('Assistant messages require parts; see examples or use convert-eval for supported evaluation traces')
            for part in m['parts']:
                if not isinstance(part, dict) or part.get('type') not in ('text', 'python') or not isinstance(part.get('text'), str):
                    raise ValueError('Assistant parts require type text/python and a string text')
    if not assistants:
        raise ValueError('No assistant turns found')
    if 'n_toolcalls' in row and row['n_toolcalls'] != assistants:
        raise ValueError('n_toolcalls must count assistant turns, including malformed ones')
    extract_events(row)
    return row


def discover(input_dir, samples):
    root = Path(input_dir)
    if not root.is_dir():
        raise ValueError('input-dir must be an existing directory')
    if samples:
        if len(set(samples)) != len(samples):
            raise ValueError('Duplicate sample names')
        if any(not n or n in ('.', '..') or '/' in n or '\\' in n or n.endswith('.json') for n in samples):
            raise ValueError('samples must be basenames without .json')
        files = [root / (n + '.json') for n in samples]
    else:
        files = sorted(root.glob('*.json'))
    if not files:
        raise ValueError('No input JSON files selected')
    for path in files:
        if not path.is_file():
            raise ValueError(f'Missing sample: {path.name}')
        try:
            read_trajectory(path)
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f'{path.name}: {exc}') from exc
    return files
