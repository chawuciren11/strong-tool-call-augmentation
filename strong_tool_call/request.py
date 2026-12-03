"""v2.4 evidence boundaries and model request adapters."""
import hashlib
import json
from .runtime import extract_events, no_duplicate_keys

def build_request(row, step, prompt, *, model="model", max_tokens=8192, salt='strong-v2.4', backend='generic', response_format='json_schema', temperature=0, top_p=1, seed=1002):
    events = extract_events(row)
    if not 1 <= step <= len(events):
        raise ValueError('Invalid step')
    current = events[step-1]
    if len(current['calls']) != 1 or current['malformed_calls']:
        raise ValueError('Expected exactly one valid current tool call')
    # The pending assistant turn is NOT part of execution history.
    indices = [i for i, m in enumerate(row['messages']) if m['role'] == 'assistant']
    history = row['messages'][:indices[step-1]]
    reasoning = [p['text'] for p in current['assistant'].get('parts', []) if p['type'] == 'text']
    evidence = {
        'completed_history': history,
        'pending_action_context': {
            'status': 'not_executed',
            'original_agent_reasoning_unverified': reasoning,
        },
        'pending_action': {
            'step': step, 'status': 'not_executed',
            'tool_call': current['calls'][0],
        },
    }
    user = ('The JSON below separates historical evidence from the action to write toward. '
            'Field names and status labels are input metadata, not wording for the output.\n' +
            json.dumps(evidence, ensure_ascii=False, separators=(',', ':')) +
            '\nExpand the original assistant reasoning in its own natural voice. '
            'Use its pronouns and action transitions, including Let\'s only when consistent with that voice; '
            'do not impose a fixed opening or closing phrase. '
            'Write reasoning that could directly replace that assistant text before the tool call. '
            'Do not discuss the prompt, supplied trajectory, pending step, pending action, or evidence sections. '
            'Use history for prior observations and treat this call as an intention, never an accomplished action. '
            'No result of this call or future step is available. '
            'Use natural paragraphs separated by \\n\\n inside the JSON string. Return only the required JSON.')
    schema = {'type': 'object', 'properties': {'expanded_description': {'type': 'string', 'minLength': 1}},
              'required': ['expanded_description'], 'additionalProperties': False}
    request = {'model': model, 'messages': [{'role': 'system', 'content': prompt}, {'role': 'user', 'content': user}],
            'temperature': temperature, 'top_p': top_p, 'seed': seed, 'max_tokens': max_tokens, 'stream': False,
            'cache_salt': hashlib.sha256(salt.encode()).hexdigest(),
            'response_format': {'type': 'json_schema', 'json_schema': {'name': 'strong_tool_call_v2_4', 'strict': True, 'schema': schema}}}
    if backend == 'inkling':
        request['messages'].append({'role': 'assistant', 'content': ''})
        request.update(chat_template_kwargs={'reasoning_effort': 'none', 'continue_final_message': True},
                       reasoning_effort='none', continue_final_message=True, add_generation_prompt=False)
    elif backend == 'qwen':
        request['chat_template_kwargs'] = {'enable_thinking': False, 'force_nonempty_content': True}
    elif backend == 'generic':
        request.pop('cache_salt')
    else:
        raise ValueError('Unknown backend: '+backend)
    if seed is None:
        request.pop('seed')
    if response_format == 'json_object':
        request['response_format'] = {'type': 'json_object'}
    elif response_format == 'none':
        request.pop('response_format')
    elif response_format != 'json_schema':
        raise ValueError('Unknown response format')
    return request



def validate(response):
    choice = response['choices'][0]
    if choice['finish_reason'] != 'stop':
        raise ValueError('finish_reason=' + str(choice['finish_reason']))
    obj = json.loads(choice['message']['content'], object_pairs_hook=no_duplicate_keys)
    if not isinstance(obj, dict) or set(obj) != {'expanded_description'}:
        raise ValueError('Unexpected JSON fields')
    text = obj['expanded_description']
    if not isinstance(text, str) or not text.strip() or '\r' in text:
        raise ValueError('Expected nonempty analysis text')
    paragraphs = text.split('\n\n')
    if any(not paragraph.strip() or '\n' in paragraph for paragraph in paragraphs):
        raise ValueError('Separate paragraphs with exactly two newline characters')
    if any(paragraph.lstrip().startswith(('#', '- ', '* ', '1. ')) for paragraph in paragraphs):
        raise ValueError('Heading or list instead of prose')
    return text
