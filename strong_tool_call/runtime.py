"""Trajectory parsing and conservative observed-failure filtering."""
import json
import re

def no_duplicate_keys(pairs):
    d={}
    for k,v in pairs:
        if k in d:raise ValueError('duplicate JSON key '+k)
        d[k]=v
    return d

def extract_events(row):
    events = []
    messages = row['messages']
    for j, message in enumerate(messages):
        if message['role'] != 'assistant':
            continue
        parts = message.get('parts') or []
        raw_calls = [p['text'] for p in parts if p['type'] == 'python']
        calls, malformed = [], []
        for raw in raw_calls:
            try:
                call = json.loads(raw, object_pairs_hook=no_duplicate_keys)
                if not isinstance(call, dict) or not isinstance(call.get('name'), str) or not isinstance(call.get('arguments'), dict):
                    raise ValueError('invalid tool call shape')
                calls.append(call)
            except (ValueError, TypeError) as exc:
                malformed.append({'raw': raw, 'error': str(exc)})
        returns = []
        for after in messages[j+1:]:
            if after['role'] == 'assistant':
                break
            returns.append(after)
        events.append({'step': len(events)+1, 'assistant': message,
                       'calls': calls, 'malformed_calls': malformed, 'returns': returns})
    return events

def classify(event):
    """Conservative observable failure rules, not a proof of semantic correctness."""
    reasons, evidence = [], []
    if event['malformed_calls'] or len(event['calls']) != 1:
        reasons.append('malformed_or_unsupported_tool_call')
    if not event['returns']:
        reasons.append('missing_observed_result')
    for result in event['returns']:
        text = result.get('content') or ''
        codes = re.findall(r'<returncode>\s*(-?\d+)\s*</returncode>', text)
        if not codes:
            reasons.append('unknown_return_status')
        for code in codes:
            if int(code) != 0:
                reasons.append('nonzero_returncode')
                evidence.append('returncode='+code)
        # Look only for recognizable diagnostic output lines, not arbitrary
        # occurrences of exception names in viewed source code.
        patterns = [
            r'^Traceback \(most recent call last\):\s*$',
            r'^\s*ERROR:\s+.+$',
            r'^\s*FAILED\s+\S+.*$',
            r'^\s*\S+::[^\n]*\s(?:FAILED|ERROR)(?:\s+\[[^\n]*\])?\s*$',
            r'^=+.*\b\d+\s+(?:failed|errors?)\b.*=+\s*$',
            r'^\s*(?:bash|sh):[^\n]*(?:syntax error|command not found).*$'
        ]
        for pattern in patterns:
            matches = re.findall(pattern, text, re.MULTILINE)
            if matches:
                reasons.append('observed_error_diagnostic')
                evidence.extend(matches[:3])
    return {'eligible': not reasons, 'reasons': sorted(set(reasons)), 'evidence': evidence,
            'scope': 'observable_execution_failures_only_not_semantic_validation'}
