"""Command-line interface; no model deployment or cluster integration."""
import argparse
import json
import math
import os
from pathlib import Path
from .convert import normalize
from .export import export_pairs
from .io import discover, read_trajectory, save
from .runner import run
from .transport import endpoint


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return value


def positive_float(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError('must be finite and positive')
    return value


def seed_value(text):
    return None if text.lower() == 'none' else int(text)


def parser():
    p = argparse.ArgumentParser(description='Expand reasoning before recorded tool calls using the v2.4 prompt.')
    sub = p.add_subparsers(dest='command', required=True)
    g = sub.add_parser('generate', help='Generate expansions from JSON trajectories')
    g.add_argument('--input-dir', type=Path, required=True)
    g.add_argument('--samples', nargs='+', help='Basenames without .json; omitted = all top-level *.json')
    g.add_argument('--out', type=Path, required=True, help='New output directory; existing paths are refused')
    g.add_argument('--base-url', required=True, help='API root, e.g. http://localhost:8000/v1')
    g.add_argument('--model', required=True, help='Served model ID, not a local weight path')
    g.add_argument('--backend', choices=['generic', 'inkling', 'qwen'], default='generic')
    g.add_argument('--api-key-env', default='OPENAI_API_KEY', help='Name of environment variable; absent/empty means no authentication')
    g.add_argument('--response-format', choices=['json_schema', 'json_object', 'none'], default='json_schema')
    g.add_argument('--prompt', type=Path, help='Optional replacement English system prompt')
    g.add_argument('--max-tokens', type=positive_int, default=8192)
    g.add_argument('--concurrency', type=positive_int, default=3)
    g.add_argument('--request-timeout', type=positive_float, default=360)
    g.add_argument('--trajectory-budget', type=positive_float, default=3600)
    g.add_argument('--temperature', type=float, default=0)
    g.add_argument('--top-p', type=float, default=1)
    g.add_argument('--seed', type=seed_value, default=1002, help='Integer or none to omit the API seed field')
    c = sub.add_parser('check-input', help='Validate trajectories and report eligible calls without inference')
    c.add_argument('--input-dir', type=Path, required=True)
    c.add_argument('--samples', nargs='+')
    e = sub.add_parser('export', help='Export successful description/call/return pairs as JSONL')
    e.add_argument('--run', type=Path, required=True)
    e.add_argument('--out', type=Path, required=True)
    a = sub.add_parser('convert-eval', help='Convert supported recorded evaluation JSON into parts format')
    a.add_argument('--source', type=Path, required=True)
    a.add_argument('--out', type=Path, required=True, help='New .json file')
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        if args.command in ('generate', 'check-input'):
            sources = discover(args.input_dir, args.samples)
        if args.command == 'generate':
            endpoint(args.base_url)
            if not math.isfinite(args.temperature) or args.temperature < 0:
                raise ValueError('temperature must be finite and nonnegative')
            if not math.isfinite(args.top_p) or not 0 < args.top_p <= 1:
                raise ValueError('top-p must be in (0, 1]')
            key = os.environ.get(args.api_key_env) or None
            if key and ('\n' in key or '\r' in key):
                raise ValueError('API key environment variable contains a newline')
            summary = run(args, sources, key)
            print(json.dumps({k: v for k, v in summary.items() if k != 'samples'}, indent=2))
        elif args.command == 'check-input':
            from .runtime import extract_events, classify
            for source in sources:
                events = extract_events(read_trajectory(source))
                print(json.dumps({'sample': source.stem, 'turns': len(events),
                                  'eligible_calls': sum(classify(e)['eligible'] for e in events)}))
        elif args.command == 'export':
            print(json.dumps({'exported_pairs': export_pairs(args.run, args.out)}))
        elif args.command == 'convert-eval':
            row, _ = normalize(json.loads(args.source.read_text(encoding='utf-8')))
            if args.out.exists():
                raise FileExistsError(args.out)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open('x', encoding='utf-8') as stream:
                json.dump(row, stream, ensure_ascii=False, indent=2)
                stream.write('\n')
            print(json.dumps({'assistant_turns': row['n_toolcalls'], 'converted': True}))
    except (ValueError, OSError, KeyError, TypeError, AssertionError) as exc:
        p.exit(2, f'Error: {exc}\n')
