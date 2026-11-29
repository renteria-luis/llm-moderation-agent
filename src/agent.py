"""The agent: the model decides when to call get_policy and find_similar, we run the tools
and send the results back, and it answers once it has what it needs.

The loop is written by hand (no framework) so every API call is visible and counted.
"""
import time

from google.genai import errors, types

from llm import LABEL_SCHEMA, QuotaExhausted, empty_record, generate, load_policy, load_prompt, parse_label, tokens
from retrieval import find_similar

MAX_STEPS = 4

TOOLS = types.Tool(function_declarations=[
    types.FunctionDeclaration(
        name='get_policy',
        description='Returns the moderation policy that defines an insincere question.',
        parameters=types.Schema(type='OBJECT', properties={}),
    ),
    types.FunctionDeclaration(
        name='find_similar',
        description='Returns the k most similar past questions, each with the label a human moderator gave it (insincere or sincere).',
        parameters=types.Schema(
            type='OBJECT',
            properties={
                'question': types.Schema(type='STRING', description='The question to look up.'),
                'k': types.Schema(type='INTEGER', description='How many examples to return, 1 to 10. Default 5.'),
            },
            required=['question'],
        ),
    ),
])


def run_tool(name, args):
    if name == 'get_policy':
        return {'policy': load_policy()}
    if name == 'find_similar':
        return {'examples': find_similar(args.get('question', ''), args.get('k', 5))}
    return {'error': f'unknown tool {name}'}


def classify_agent(question, prompt_version):
    config = types.GenerateContentConfig(
        system_instruction=load_prompt(prompt_version), temperature=0, tools=[TOOLS],
        response_mime_type='application/json', response_schema=LABEL_SCHEMA,
    )
    contents = [types.Content(role='user', parts=[types.Part(text=question)])]
    record = empty_record()
    record['tool_calls'] = []

    for _ in range(MAX_STEPS):
        try:
            response, seconds = generate(contents, config)
        except QuotaExhausted:
            raise
        except errors.APIError as e:
            record['error'] = f'api_error: {e.code}'
            return record
        record['api_calls'] += 1
        record['latency_s'] += seconds
        input_tokens, output_tokens = tokens(response)
        record['input_tokens'] += input_tokens
        record['output_tokens'] += output_tokens

        calls = response.function_calls
        if not calls:
            parsed = parse_label(response.text)
            if parsed is None:
                record['error'] = 'invalid_json'
            else:
                record['label'], record['confidence'], record['reason'] = parsed
            return record

        # Send the model's own turn back as-is: Gemini 3 needs the thought signatures inside it.
        contents.append(response.candidates[0].content)
        parts = []
        for call in calls:
            start = time.time()
            result = run_tool(call.name, dict(call.args or {}))
            record['latency_s'] += time.time() - start
            record['tool_calls'].append(call.name)
            parts.append(types.Part.from_function_response(name=call.name, response=result))
        contents.append(types.Content(role='user', parts=parts))

    record['error'] = 'too_many_steps'
    return record
