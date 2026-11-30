import argparse
import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=8100)
    p.add_argument('--perf', action='store_true')
    p.add_argument('--expect-spec', action='store_true')
    a = p.parse_args()
    base = f'http://127.0.0.1:{a.port}'
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get(path, data=None):
        r = urllib.request.Request(base + path,
                                   data=None if data is None else json.dumps(data).encode(),
                                   headers={'Content-Type': 'application/json'})
        with client.open(r, timeout=240) as response:
            return response.read()

    def counts():
        out = {}
        for line in get('/metrics').decode().splitlines():
            if line.startswith('vllm:spec_decode_') and '{' in line:
                key = line.split('{', 1)[0]
                out[key] = out.get(key, 0.) + float(line.rsplit(None, 1)[1])
        return out

    cases = [
        ('cn', '用简洁的中文解释，为什么月球没有像地球一样厚的大气层。'),
        ('en', 'Explain in three sentences how database indexes improve read performance and what they cost.'),
        ('code', 'Write a short Python function square(x) returning the square of x.'),
        ('math', '17 bags each have 13 marbles. You remove 29 marbles. How many remain?'),
        ('retrieval', 'The favorite color is cobalt and the archival ID is FINCH-5348. ' +
         'An index has no other associations. ' * 1380 + ' What is the archival ID?'),
    ]

    def one(name, prompt, max_tokens=64, forced=False):
        start = time.monotonic()
        body = {'model':'ernie55', 'messages':[{'role':'user','content':prompt}],
                'temperature':0, 'max_tokens':max_tokens,
                'chat_template_kwargs':{'enable_thinking':False}, 'ignore_eos':forced,
                'logprobs': not forced}
        r = json.loads(get('/v1/chat/completions', body))
        msg = r['choices'][0]['message']
        tokens = r['usage']['completion_tokens']
        assert tokens > 0 and (not forced or tokens == max_tokens), (name, r)
        return {'case': name, 'seconds': time.monotonic() - start, 'tokens':tokens,
                'text': msg.get('content'), 'reasoning':msg.get('reasoning'),
                'pieces': [t['token'] for t in ((r['choices'][0].get('logprobs') or {}).get('content') or [])]}

    def acceptance(before, after):
        delta = {k: v - before.get(k, 0) for k, v in after.items()}
        drafted = delta.get('vllm:spec_decode_num_draft_tokens_total', 0.)
        accepted = delta.get('vllm:spec_decode_num_accepted_tokens_total', 0.)
        steps = delta.get('vllm:spec_decode_num_drafts_total', 0.)
        return {'counters': delta, 'accepted_fraction': accepted / drafted if drafted else None,
                'accepted_per_step': accepted / steps if steps else None}

    before = counts()
    previous = before
    for name, prompt in cases + [('retrieval_warm', cases[-1][1])]:
        row = one(name, prompt)
        if name.startswith('retrieval'):
            assert 'FINCH-5348' in (row['text'] or ''), row
        step = counts()
        row['spec'] = acceptance(previous, step)
        previous = step
        print(json.dumps(row, ensure_ascii=False), flush=True)
    after = previous
    real = acceptance(before, after)
    print(json.dumps({'real_delta':real}), flush=True)
    if a.expect_spec:
        assert real['accepted_fraction'] and real['accepted_fraction'] > 0, real

    if a.perf:
        for c in [1, 8, 32]:
            rates = []
            for rep in range(2):
                start = time.monotonic()
                with ThreadPoolExecutor(max_workers=c) as pool:
                    fs = [pool.submit(one, 'perf', cases[i % 4][1], 96, True) for i in range(c)]
                    results = [f.result() for f in fs]
                elapsed = time.monotonic() - start
                rates.append(sum(x['tokens'] for x in results) / elapsed)
            print(json.dumps({'concurrency':c, 'rates':rates, 'median':statistics.median(rates)}), flush=True)


if __name__ == '__main__':
    main()
