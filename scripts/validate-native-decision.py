#!/usr/bin/env python3
"""Exercise trained-layout native decision routing with synthetic CPU fixtures.

This validates numerical execution, HTTP routing and bounded ownership. The
fixtures have deliberately controlled output rows: they do not establish the
classification quality of any pretrained model or hardware performance.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import time
from make_tdecision_fixture import build, read_fixture, write_fixture

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('native_router_validation', ROOT/'scripts/validate-native-router.py')
router = importlib.util.module_from_spec(spec)
spec.loader.exec_module(router)


def run(binary: Path, output: Path, backend: str):
    checks = []
    with tempfile.TemporaryDirectory(prefix='nextora-decision-') as temporary:
        directory = Path(temporary)
        for name, token in [('a.gguf', 'A'), ('b.gguf', 'B')]:
            router.make_fixture(directory/name, token, context=1024)
        metadata, weights = read_fixture(build()[0])
        dims, _ = weights['output.weight']
        weights['output.weight'] = (dims, [1.0 if row == ord('A') else 0.0 for row in range(dims[1]) for _ in range(dims[0])])
        (directory/'router.gguf').write_bytes(write_fixture(metadata, weights))
        profile = json.loads((ROOT/'tests/fixtures/tdecision-new256-profile.json').read_text())
        profile['token_ids'] = [ord('A'), ord('B')] + [i for i in range(256) if i not in [ord('A'), ord('B')]]
        profile['model_id'] = 'synthetic-untrained-validation-only'
        (directory/'labels.json').write_text(json.dumps(profile))
        config = {
            'version': 1, 'ram_budget_mib': 1536, 'vram_budget_mib': 512,
            'max_resident_models': 3, 'max_waiters': 8,
            'models': [
                {'id': 'router.gguf', 'backend': 'cpu', 'ctx': 1024, 'max_tokens': 1, 'parallel': 1, 'pinned': True},
                {'id': 'a.gguf', 'ctx': 1024, 'max_tokens': 32, 'parallel': 1},
                {'id': 'b.gguf', 'ctx': 1024, 'max_tokens': 32, 'parallel': 1},
            ],
            'decision': {
                'model': 'router.gguf', 'label_profile': 'labels.json',
                'instruction': 'Choose the specialist appropriate for this request.',
                'routes': [{'model': 'a.gguf', 'description': 'Short questions'},
                           {'model': 'b.gguf', 'description': 'Complex questions'}],
                'fallback': 'b.gguf', 'max_input_tokens': 900,
            },
        }
        with router.server(binary, directory, config, backend=backend, queue_timeout=30) as service:
            request = router.body('auto')
            router.check(service.json('/api/router/decide', request, auth=False)[0] == 401, 'unauthenticated preview accepted')
            invalid = dict(request, unsupported_field=True)
            router.check(service.json('/api/router/decide', invalid)[0] == 400, 'invalid protocol accepted')
            router.check(router.router_status(service)['resident_models'] == 0, 'invalid request caused a cold load')
            checks.append('Authentication and strict validation precede cold loading')
            status, preview = service.json('/api/router/decide', request)
            router.check(status == 200, 'preview failed: '+json.dumps(preview))
            router.check(preview['model'] == 'a.gguf' and not preview['target_loaded'], 'preview loaded the target or selected incorrectly')
            router.check(preview['decision']['probability'] > .8, 'native label logits were not scored')
            snapshot = router.router_status(service)
            router.check(snapshot['resident_models'] == 1 and snapshot['active_leases'] == 0, 'preview leaked residency ownership')
            router.check(snapshot['decision']['execution'].startswith('native_cpu_full_question'), 'classifier execution misreported')
            checks.append('Preview runs the native bidirectional classifier and releases its lease without loading the target')
            summary = {'model': 'router.gguf', 'messages': [
                {'role': 'user', 'content': 'A completed old question.'},
                {'role': 'assistant', 'content': 'A completed old answer.'},
                {'role': 'user', 'content': 'Continue the conversation.'}],
                'end': 2, 'max_tokens': 1, 'max_summary_tokens': 1}
            status, rejected = service.json('/api/context/summarize', summary)
            router.check(status == 400 and 'decision classifier' in rejected['error']['message'], 'noncausal summary did not fail before state allocation')
            status, repeated = service.json('/api/router/decide', request)
            router.check(status == 200 and repeated['decision']['reason'] == 'native_label_probability', 'rejected summary poisoned the sole classifier state slot')
            checks.append('Rejected classifier summarization leaves its only managed decision slot usable')
            result = router.response(service, 'auto', 'AAAA')
            router.check(result['model'] == 'a.gguf' and result['routing']['decision']['classifier'] == 'router.gguf', 'automatic routing provenance missing')
            router.check(result['routing']['requested_model'] == 'auto', 'requested alias was lost')
            checks.append('Automatic chat uses the selected specialist and reports concrete model plus native decision provenance')
            router.check(service.json('/v1/chat/completions', router.body('router.gguf'))[0] == 400, 'classifier accepted causal chat generation')
            checks.append('Noncausal decision checkpoints cannot be used as ordinary chat models')
            status, preview = service.json('/api/router/decide', router.body('auto', messages=[{'role':'user','content':'x'*1800}]))
            router.check(status == 200 and preview['model'] == 'b.gguf' and preview['decision']['reason'] == 'classifier_prompt_exceeds_limit', 'overlong question was truncated or mishandled')
            checks.append('Overlong classifier questions fall back without truncating the user request')
            exact = router.response(service, 'b.gguf', 'BBBB')
            router.check('decision' not in exact['routing'], 'exact model request invoked classifier')
            snapshot = router.router_status(service)
            router.check(snapshot['active_leases'] == 0 and snapshot['loading'] == 0 and snapshot['waiters'] == 0, 'decision ownership remained after requests')
            checks.append('Explicit IDs bypass classification and all request leases are released')
        weights['output.weight'] = (dims, [0.0] * (dims[0]*dims[1]))
        (directory/'router.gguf').write_bytes(write_fixture(metadata, weights))
        with router.server(binary, directory, config, backend=backend, queue_timeout=30) as service:
            response = router.response(service, 'auto', 'BBBB')
            report = response['routing']['decision']
            router.check(report['probability'] == .5 and report['reason'] == 'below_probability_threshold', 'ambiguous logits failed fallback')
            checks.append('Tied model label scores select the configured fallback')
        profile['token_ids'][0], profile['token_ids'][1] = profile['token_ids'][1], profile['token_ids'][0]
        (directory/'labels.json').write_text(json.dumps(profile))
        with router.server(binary, directory, config, backend=backend, queue_timeout=30) as service:
            status, result = service.json('/api/router/decide', router.body('auto'))
            router.check(status == 400 and 'exact assistant prefix' in result['error']['message'], 'wrong label profile was used')
            checks.append('Checkpoint label IDs must match the exact rendered assistant-prefix tokenization')
    report = {'status': 'passed', 'checks': checks, 'target_backend': backend,
              'classifier_backend': 'cpu', 'pretrained_quality_verified': False,
              'physical_gpu_performance_verified': False}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', choices=['cpu','vulkan'], default='cpu')
    args = parser.parse_args()
    run(args.binary.resolve(), args.output, args.backend)


if __name__ == '__main__':
    main()
