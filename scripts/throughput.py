#!/usr/bin/env python3
import argparse
import concurrent.futures
import json
import statistics
import threading
import time
import urllib.request
import uuid


def run(url, model, concurrency, length, prompt_repeats, trials):
    url = url.rstrip('/') + '/completions'
    for trial in range(trials):
        salt = uuid.uuid4().hex
        barrier = threading.Barrier(concurrency + 1)

        def request(i):
            prefix = f'Run {salt} lane {i}. ' + ('The archive has shelves of historical records. ' * prompt_repeats)
            prompt = prefix + '\nCount from one to one hundred in words: one, two, three,'
            data = dict(model=model, prompt=prompt, max_tokens=length, ignore_eos=True,
                        temperature=0, stream=True, stream_options={'include_usage': True})
            req = urllib.request.Request(url, json.dumps(data).encode(), {'Content-Type': 'application/json'})
            barrier.wait(timeout=30)
            start = time.monotonic()
            first = last = None
            usage = None
            with urllib.request.urlopen(req, timeout=180) as res:
                for line in res:
                    if not line.startswith(b'data: {'):
                        continue
                    event = json.loads(line[6:])
                    if event.get('usage'):
                        usage = event['usage']
                    if any(c.get('text') for c in event.get('choices', [])):
                        last = time.monotonic()
                        if first is None:
                            first = last
            if first is None or usage is None or usage['completion_tokens'] != length:
                raise RuntimeError((i, first, usage))
            return first-start, (last-first)/(length-1), usage['prompt_tokens'], time.monotonic()

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            jobs = [pool.submit(request, i) for i in range(concurrency)]
            start = time.monotonic()
            barrier.wait(timeout=30)
            result = [f.result() for f in jobs]
        dur = max(r[3] for r in result)-start
        p50 = lambda index: round(1000*statistics.median(r[index] for r in result), 2)
        print(json.dumps(dict(concurrency=concurrency, trial=trial, prompt_tokens_median=statistics.median(r[2] for r in result),
                              output_tokens=concurrency*length, seconds=round(dur, 3),
                              tok_s=round(concurrency*length/dur, 2), ttft_p50_ms=p50(0), tpot_p50_ms=p50(1))), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--url', default='http://127.0.0.1:8100/v1')
    p.add_argument('--model', default='ernie55')
    p.add_argument('--concurrency', type=int, nargs='+', default=[1, 8, 32, 64, 128])
    p.add_argument('--trials', type=int, default=3)
    p.add_argument('--output-len', type=int, default=96)
    p.add_argument('--prompt-repeats', type=int, default=8)
    a = p.parse_args()
    run(a.url, a.model, 1, 8, a.prompt_repeats, 1)
    for concurrency in a.concurrency:
        run(a.url, a.model, concurrency, a.output_len, a.prompt_repeats, a.trials)


if __name__ == '__main__':
    main()
