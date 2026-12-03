"""Sequential calls within a trajectory, concurrent independent trajectories."""
from concurrent.futures import ThreadPoolExecutor
from importlib.resources import files
import hashlib
import http.client
import time
from pathlib import Path
from . import __version__
from .io import save, digest, read_trajectory
from .request import build_request, validate
from .runtime import extract_events, classify
from .transport import post, APIError


def generate_one(source, args, prompt, api_key):
    row = read_trajectory(source)
    events = extract_events(row)
    folder = args.out / source.stem
    folder.mkdir()
    save(folder / 'original.json', row)
    decisions = [{'step': e['step'], **classify(e)} for e in events]
    save(folder / 'selection.json', decisions)
    results = []
    spent = 0.0
    started = time.monotonic()
    terminal = None
    salt = 'strong-v2.4:' + digest(source) + ':' + hashlib.sha256(prompt.encode()).hexdigest()
    for event, decision in zip(events, decisions):
        step = event['step']
        item = {'step': step, 'tool_call': event['calls'][0] if len(event['calls']) == 1 else None}
        if not decision['eligible']:
            results.append({**item, 'status': 'skipped', 'reasons': decision['reasons']})
            continue
        if terminal or spent >= args.trajectory_budget:
            results.append({**item, 'status': 'skipped', 'reasons': [terminal or 'trajectory_request_budget']})
            continue
        request = build_request(row, step, prompt, model=args.model, max_tokens=args.max_tokens,
                                backend=args.backend, salt=salt, response_format=args.response_format,
                                temperature=args.temperature, top_p=args.top_p, seed=args.seed)
        save(folder / f'step_{step:03d}.request.json', request)
        t = time.monotonic()
        result = {**item, 'status': 'failed'}
        try:
            response = post(args.base_url, request, api_key=api_key,
                            timeout=min(args.request_timeout, args.trajectory_budget - spent))
            save(folder / f'step_{step:03d}.response.json', response)
            text = validate(response)
            result.update(status='success', expanded_description=text, words=len(text.split()), usage=response.get('usage', {}))
        except TimeoutError:
            result.update(error_kind='timeout', error='request deadline exceeded')
            terminal = 'trajectory_timeout'
        except APIError as exc:
            result.update(error_kind='http', http_status=exc.status, error=f'HTTP {exc.status}')
            if exc.status >= 500 or exc.status in (401, 403, 429):
                terminal = 'service_error'
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            result.update(error_kind='format_or_length', error=type(exc).__name__)
        except (OSError, ConnectionError, http.client.HTTPException) as exc:
            result.update(error_kind='infrastructure', error=type(exc).__name__)
            terminal = 'infrastructure_error'
        result['seconds'] = time.monotonic() - t
        spent += result['seconds']
        results.append(result)
        save(folder / f'step_{step:03d}.result.json', result)
        save(folder / 'checkpoint.json', {'results': results, 'saved_request_seconds': spent})
        print(f'{source.stem} step={step} status={result["status"]} seconds={result["seconds"]:.2f}', flush=True)
    summary = {'sample': source.stem, 'instance_id': row['instance_id'], 'source_name': source.name,
               'source_sha256': digest(source), 'total_steps': len(events),
               'eligible_steps': sum(d['eligible'] for d in decisions),
               'successes': sum(r['status'] == 'success' for r in results),
               'failures': sum(r['status'] == 'failed' for r in results),
               'skipped': sum(r['status'] == 'skipped' for r in results),
               'seconds': time.monotonic() - started, 'semantic_acceptance': False, 'results': results}
    save(folder / 'results.json', summary)
    return {k: v for k, v in summary.items() if k != 'results'}


def run(args, sources, api_key):
    prompt = args.prompt.read_text(encoding='utf-8') if args.prompt else files('strong_tool_call').joinpath('prompts/prompt.txt').read_text(encoding='utf-8')
    if not prompt.strip():
        raise ValueError('Prompt is empty')
    args.out.mkdir(parents=True, exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(version=__version__, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                  selected_samples=[p.stem for p in sources], generation_retries=0, semantic_acceptance=False,
                  started_at=time.time(), input_mode='completed_history_and_separate_pending_action')
    save(args.out / 'config.json', config)  # Credentials never enter args/config.
    (args.out / 'prompt.txt').write_text(prompt, encoding='utf-8')
    if args.prompt is None:
        (args.out / 'prompt.zh-CN.txt').write_text(files('strong_tool_call').joinpath('prompts/prompt.zh-CN.txt').read_text(encoding='utf-8'), encoding='utf-8')
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        samples = list(pool.map(lambda path: generate_one(path, args, prompt, api_key), sources))
    summary = {'complete': True, 'seconds': time.monotonic() - started, 'samples': samples,
               'successes': sum(s['successes'] for s in samples), 'failures': sum(s['failures'] for s in samples),
               'skipped': sum(s['skipped'] for s in samples), 'semantic_acceptance': False}
    save(args.out / 'summary.json', summary)
    return summary
