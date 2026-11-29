"""Gemini calls with a disk cache, retries and token/latency bookkeeping.

The key comes from the GEMINI_API_KEY environment variable. There is no .env file in the repo.
"""
import json
import os
import re
import time

from google import genai
from google.genai import errors, types

MODEL = 'gemini-3.5-flash-lite'
# Paid-tier list price per million tokens, used only to report cost. These runs used the free tier.
PRICE_INPUT = 0.30
PRICE_OUTPUT = 2.50
# The free tier allows a few requests per minute, so calls are spaced out.
MIN_SECONDS_BETWEEN_CALLS = 4.0

LABEL_SCHEMA = types.Schema(
    type='OBJECT',
    properties={
        'label': types.Schema(type='STRING', enum=['flag', 'allow']),
        'confidence': types.Schema(type='NUMBER'),
        'reason': types.Schema(type='STRING'),
    },
    required=['label', 'confidence', 'reason'],
)

_client = None
_last_call = 0.0


class QuotaExhausted(Exception):
    pass


def client():
    global _client
    if _client is None:
        _client = genai.Client(api_key=os.environ['GEMINI_API_KEY'])
    return _client


def load_prompt(version):
    with open(f'prompts/{version}.txt') as f:
        return f.read()


def load_policy():
    with open('prompts/policy.md') as f:
        return f.read()


def violated_quotas(error_text):
    return re.findall(r"quotaId'?\"?:\s*'?\"?([A-Za-z-]+)", error_text)


def generate(contents, config):
    """One API call. Returns (response, seconds spent in the successful call)."""
    global _last_call
    for attempt in range(6):
        wait = MIN_SECONDS_BETWEEN_CALLS - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.time()
        start = time.time()
        try:
            response = client().models.generate_content(model=MODEL, contents=contents, config=config)
            return response, time.time() - start
        except errors.APIError as e:
            # The 429 body lists every quota it touched, per-day ones included, even when only the
            # per-minute limit was hit. Stop only when every violated quota is a daily one.
            violated = violated_quotas(str(e))
            if e.code == 429 and violated and all('PerDay' in q for q in violated):
                raise QuotaExhausted(', '.join(violated))
            if e.code in (429, 500, 503) and attempt < 5:
                time.sleep(5 * 2 ** attempt)
                continue
            raise


def tokens(response):
    usage = response.usage_metadata
    output = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
    return usage.prompt_token_count or 0, output


def parse_label(text):
    """Returns (label, confidence, reason) or None if the model broke the format."""
    try:
        data = json.loads(text)
        label = data['label']
        confidence = float(data['confidence'])
    except (TypeError, ValueError, KeyError):
        return None
    if label not in ('flag', 'allow') or not 0 <= confidence <= 1:
        return None
    return label, confidence, str(data.get('reason', ''))


def empty_record():
    return {'label': None, 'confidence': None, 'reason': None, 'error': None,
            'input_tokens': 0, 'output_tokens': 0, 'latency_s': 0.0, 'api_calls': 0}


def classify_no_tools(question, prompt_version):
    system = load_prompt(prompt_version).replace('{policy}', load_policy())
    config = types.GenerateContentConfig(
        system_instruction=system, temperature=0,
        response_mime_type='application/json', response_schema=LABEL_SCHEMA,
    )
    record = empty_record()
    try:
        response, seconds = generate(question, config)
    except QuotaExhausted:
        raise
    except errors.APIError as e:
        record['error'] = f'api_error: {e.code}'
        return record
    record['api_calls'] = 1
    record['latency_s'] = seconds
    record['input_tokens'], record['output_tokens'] = tokens(response)
    parsed = parse_label(response.text)
    if parsed is None:
        record['error'] = 'invalid_json'
    else:
        record['label'], record['confidence'], record['reason'] = parsed
    return record


def cached(prompt_version, qid, fn):
    """Run fn() once per (model, prompt version, question) and keep the answer on disk."""
    path = f'cache/{MODEL}/{prompt_version}/{qid}.json'
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    record = fn()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(record, f)
    return record


def cost_per_1000(input_tokens, output_tokens, n_questions):
    dollars = input_tokens / 1e6 * PRICE_INPUT + output_tokens / 1e6 * PRICE_OUTPUT
    return 1000 * dollars / n_questions
