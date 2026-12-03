#!/usr/bin/env python3
"""Gate native MTP CLI correctness on committed, untrained CPU fixtures.

Requires a binary built with experimental-mtp (or --all-features). Runs exact
12-token ordinary-greedy parity and four fail-closed cases. No network, model
download, pretrained validation or GPU/performance measurement is involved.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MTP_MODEL = 'tests/fixtures/tiny-qwen35-mtp.gguf'
PLAIN_MODEL = 'tests/fixtures/tiny-qwen35.gguf'
METHOD = 'native_qwen35_trained_nextn_mtp'
VERIFICATION = 'serial_target_reference_with_recurrent_checkpoint_and_prefix_replay'


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def command(model=MTP_MODEL, *, maximum=2, draft=3, ram=8, baseline=False) -> list[str]:
    args = ['mtp-generate', '--backend', 'cpu', '--threads', '1', '--ctx', '64',
            '--prompt', 'abc', '--max-tokens', str(maximum), '--ram-margin-mib', '0',
            '--model', model, '--draft-tokens', str(draft), '--mtp-ram-mib', str(ram)]
    return args + (['--verify-baseline'] if baseline else [])


def validate_generation(document: dict) -> dict:
    require(document['engine'] == 'nextora-native', 'unexpected inference engine')
    require(document['method'] == METHOD, 'actual trained NextN head was not used')
    require(document['experimental'] is True, 'missing experimental disclosure')
    require(document['sampling'] == 'exact_greedy_only', 'wrong sampling mode')
    require(document['verification'] == VERIFICATION, 'wrong target verification method')
    require(document['draft_layers'] == 1 and document['maximum_draft_tokens'] == 3,
            'wrong trained-head/draft configuration')
    require(document['runtime']['backend_selection']['selected'] == 'cpu'
            and document['runtime']['execution']['backend'] == 'cpu', 'CPU backend changed')
    require(document['physical_gpu_performance_verified'] is False
            and document['pretrained_mtp_parity_verified'] is False, 'unsupported validation claim')
    generation, baseline = document['generation'], document['baseline']
    tokens = generation['token_ids']
    require(document['prompt_tokens'] == 3 and document['generated_tokens'] == len(tokens) == 12,
            'fixture prompt or exact 12-token output changed')
    vocab = document['runtime']['config']['vocab_size']
    require(all(type(token) is int and 0 <= token < vocab for token in tokens), 'invalid token IDs')
    require(generation['finish_reason'] == 'length', 'generation finished before the 12-token limit')
    require(baseline['greedy_tokens_equal'] is True, 'ordinary greedy baseline differs')
    require(baseline['token_ids'] == tokens and baseline['finish_reason'] == generation['finish_reason'],
            'baseline equality flag disagrees with recorded tokens/finish reason')
    counters = generation['counters']
    for key in ['draft_proposal_steps', 'target_verification_steps', 'rejection_events',
                'target_rollback_replay_steps']:
        require(type(counters[key]) is int and counters[key] > 0, f'{key} was not exercised')
    require(generation['final_target_position'] == generation['final_draft_position'] == 15,
            'target/draft state did not finish aligned with the verified prefix')
    return {'method': document['method'], 'verification': document['verification'],
            'prompt_tokens': 3, 'generated_tokens': 12, 'token_ids': tokens,
            'finish_reason': generation['finish_reason'], 'counters': counters,
            'baseline': {key: baseline[key] for key in ['greedy_tokens_equal', 'token_ids', 'finish_reason']}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    binary, output = args.binary.resolve(), args.output.resolve()
    fixtures = [ROOT/MTP_MODEL, ROOT/PLAIN_MODEL]
    if not binary.is_file() or not all(path.is_file() for path in fixtures):
        parser.error('provide a built experimental-mtp binary and the committed Qwen35 fixtures')
    if output in {binary, Path(__file__).resolve(), *fixtures}:
        parser.error('--output must not overwrite the binary, validator or fixtures')

    def portable(text: str) -> str:
        for path, label in [(binary, '<binary>'), (output, '<output>'), (ROOT, '<repository>')]:
            text = text.replace(str(path), label)
        return text

    report = {'schema': 'nextora.mtp_cli_validation.v1', 'status': 'running',
              'binary_sha256': sha256(binary),
              'fixture_sha256': {path.name: sha256(path) for path in fixtures},
              'backend': 'cpu', 'network_used': False,
              'pretrained_mtp_parity_verified': False, 'physical_gpu_performance_verified': False,
              'scope': 'Actual native CLI execution with untrained synthetic fixtures; no speedup or pretrained quality claim.',
              'checks_passed': 0, 'cases': []}

    def execute(name: str, arguments: list[str], expected_error: str | None = None) -> dict | None:
        case = {'case': name, 'command': ['nextora', *arguments]}
        report['cases'].append(case)
        process = subprocess.run([str(binary), *arguments], cwd=ROOT, stdin=subprocess.DEVNULL,
                                 capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=60)
        case['exit_code'] = process.returncode
        stderr = portable(process.stderr.strip())
        if expected_error is not None:
            case['error'] = stderr
            require(process.returncode != 0, f'{name}: invalid input succeeded')
            require(expected_error in stderr, f'{name}: unexpected failure: {stderr}')
            require(not process.stdout.strip(), f'{name}: invalid input printed a success report')
            result = None
        else:
            require(process.returncode == 0, f'{name}: executable failed: {stderr}')
            result = validate_generation(json.loads(process.stdout))
            case['result'] = result
        report['checks_passed'] += 1
        return result

    try:
        execute('exact_12_token_baseline', command(maximum=12, baseline=True))
        execute('zero_draft_tokens', command(draft=0), 'MTP draft tokens must be 1..=32')
        execute('too_many_draft_tokens', command(draft=33), 'MTP draft tokens must be 1..=32')
        execute('zero_ram_budget', command(ram=0), 'invalid MTP RAM budget')
        execute('missing_trained_head', command(PLAIN_MODEL),
                'native Qwen35 MTP requires exactly one trained NextN block in the GGUF')
        require({path.name: sha256(path) for path in fixtures} == report['fixture_sha256'],
                'fixture contents changed during validation')
        report['status'] = 'passed'
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as error:
        report['status'] = 'failed'
        report['error'] = portable(str(error))
    output.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(report, indent=2, allow_nan=False) + '\n'
    output.write_text(encoded, encoding='utf-8')
    print(encoded, end='')
    if report['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
