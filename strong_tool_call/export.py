"""Export successful descriptions with unmodified tool calls and recorded returns."""
import json
from pathlib import Path
from .runtime import extract_events


def export_pairs(run, output):
    run, output = Path(run), Path(output)
    summary = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
    if not summary.get('complete'):
        raise ValueError('Cannot export an incomplete run')
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    # Exclusive creation prevents accidental replacement of a previous export.
    try:
        with output.open('x', encoding='utf-8') as stream:
            for sample in summary['samples']:
                folder = run / sample['sample']
                row = json.loads((folder / 'original.json').read_text(encoding='utf-8'))
                events = extract_events(row)
                results = json.loads((folder / 'results.json').read_text(encoding='utf-8'))
                for item in results['results']:
                    if item['status'] != 'success':
                        continue
                    event = events[item['step'] - 1]
                    if event['calls'] != [item['tool_call']]:
                        raise ValueError('Tool call does not match original source')
                    pair = {'sample': sample['sample'], 'instance_id': row['instance_id'], 'step': item['step'],
                            'expanded_description': item['expanded_description'], 'tool_call': item['tool_call'],
                            'tool_result': event['returns'], 'source_sha256': sample['source_sha256'],
                            'tool_result_for_review_only': True, 'semantic_acceptance': False}
                    stream.write(json.dumps(pair, ensure_ascii=False) + '\n')
                    count += 1
    except FileExistsError:
        raise
    except Exception:
        output.unlink(missing_ok=True)
        raise
    return count
