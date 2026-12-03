"""Audit native-size interventions through the real inference input path, without weights."""

import argparse
import csv
import html
import random
import time
from pathlib import Path

import numpy as np

from src.config import load_config, validate_config
from src.data.microvqa import load_samples
from src.data.pilot import apply_pilot
from src.data.splits import select_partition
from src.evaluation.input_audit import audit_identity, gradient_energy, montage, to_image, unpack_image
from src.models.base import ModelRequest, build_prompt
from src.models.local import LocalVLM
from src.models.preprocessing import processor_report, tensor_digest
from src.perturbations.transforms import apply_condition
from src.utils import digest, file_digest, image_digest, read_json, stable_seed, write_json


VISUAL = ('baseline', 'blur_weak', 'blur_strong', 'resolution_weak', 'resolution_strong')
EXPECTED = {'baseline': 'baseline', 'text_only': 'text_only', 'blur_weak': 'blur',
            'blur_strong': 'blur', 'resolution_weak': 'resolution', 'resolution_strong': 'resolution'}


def difference(base, other):
    if base.shape != other.shape:
        raise ValueError('Paired actual input dimensions differ')
    energy = gradient_energy(base)
    return {'rgb_mae_0_1': float(np.abs(other - base).mean()),
            'gradient_ratio': gradient_energy(other) / energy if energy else None,
            'rounded_rgb_changed': not np.array_equal(np.asarray(to_image(base)), np.asarray(to_image(other)))}


def html_page(title, body):
    return ('<!doctype html><meta charset="utf-8"><title>' + html.escape(title) + '</title>'
            '<style>body{font:16px system-ui;max-width:1900px;margin:24px auto;padding:12px}'
            'summary{padding:14px;cursor:pointer}img{max-width:100%}.triplet{display:flex;gap:16px}'
            '.triplet>div{flex:1;min-width:0}details{border-bottom:1px solid #ddd}</style>'
            '<h1>' + html.escape(title) + '</h1>' + body)


def review_packet(output, samples, actual_paths, seed):
    """Blinded triplets for every pilot image; no answer labels or condition names in reviewer files."""
    review = output / 'review'
    (review / 'images').mkdir(parents=True)
    forms, keys, sections = [], [], []
    groups = {s.sample_id: s.metadata['key_image'] for s in samples}
    group_codes = {g: f'G{i + 1:03}' for i, g in enumerate(sorted(set(groups.values())))}
    for sid, paths in actual_paths.items():
        for index, images in enumerate(paths):
            for family in ('blur', 'resolution'):
                code = 'R' + digest([seed, sid, index, family])[:12]
                names = ['baseline', family + '_weak', family + '_strong']
                random.Random(stable_seed(seed, code)).shuffle(names)
                tiles = []
                for label, name in zip('ABC', names):
                    # Opaque copies: do not leak condition via filenames, alt text, or hyperlinks.
                    target = review / 'images' / f'{code}-{label}.png'
                    target.write_bytes((output / images[name]).read_bytes())
                    tiles.append(f'<div><h3>{label}</h3><a href="images/{target.name}"><img loading="lazy" src="images/{target.name}"></a></div>')
                group = group_codes[groups[sid]]
                sections.append(f'<details><summary>{code} / {group} / image {index + 1}</summary>'
                                '<div class="triplet">' + ''.join(tiles) + '</div></details>')
                keys.append({'review_id': code, 'source_group': groups[sid], 'group_code': group,
                             'sample_id': sid, 'image_index': index, 'family': family,
                             'labels': dict(zip('ABC', names))})
                for reviewer in ('reviewer_1', 'reviewer_2', 'adjudicator'):
                    forms.append({'review_id': code, 'group_code': group, 'reviewer_slot': reviewer,
                                  'reviewer_name': '', 'key_panels_xyxy': '', 'clarity_order_best_to_worst': '',
                                  'A_detail_visible': '', 'B_detail_visible': '', 'C_detail_visible': '',
                                  'A_outline_visible': '', 'B_outline_visible': '', 'C_outline_visible': '',
                                  'all_key_panels_assessed': '', 'notes': ''})
    with (review / 'ratings.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(forms[0])); writer.writeheader(); writer.writerows(forms)
    (review / 'index.html').write_text(html_page('Blinded input clarity review',
        '<p>Two independent reviewers use separate copies of ratings.csv. Do not open the technical gallery or answer key. '
        'Open each image at its native pixel size. First mark all relevant panels using normalized [x0,y0,x1,y1] boxes '
        'in key_panels_xyxy; without biological expertise these are visual panels, not validated answer evidence. '
        'Rank A/B/C clarity (allow ties), then rate each label detail_visible and outline_visible as yes/no/uncertain. '
        'Use all_key_panels_assessed=yes only after every marked panel is examined. Adjudicator handles disagreements. '
        'No answers are supplied. Empty or uncertain ratings are not passes.</p>' + ''.join(sections)), encoding='utf-8')
    write_json(output / 'review-answer-key.json', {'visibility': 'coordinator only; keep outside reviewer handoff', 'items': keys})
    write_json(review / 'instructions.json', {
        'status': 'pending_two_independent_human_reviewers', 'n_triplets': len(keys),
        'n_source_groups': len(group_codes), 'n_rating_rows': len(forms),
        'reviewer_handoff': 'copy only review/; retain independent reviewer files before adjudication',
        'group_pass_rule': 'per family, all images and marked key panels in every audited question of the group must pass',
        'image_pass_rule': 'baseline >= weak >= strong clarity with weak > strong; weak details visible; strong outlines visible; two independent reviews or documented adjudication',
        'acceptance_fraction_per_family': 0.8,
        'pending_is_failure_to_establish_acceptance': True,
        'scope': 'visual clarity only; no expert confirmation of biological answerability'})
    return {'status': 'pending', 'n_triplets': len(keys), 'n_source_groups': len(group_codes),
            'n_independent_reviews_required': 2, 'acceptance_fraction_per_family': 0.8,
            'n_completed_reviews': 0}


def run_audit(config, output, root):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor

    validate_config(config)
    if ('study_preprocessing' in config or len(config['conditions']) != 6
            or {c['name']: c['kind'] for c in config['conditions']} != EXPECTED):
        raise ValueError('Expected six named proposal conditions on original RGB sizes')
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(4)
    data = root / config['data']['path']
    split = read_json(root / config['data']['split_manifest'])
    selection = read_json(root / config['data']['sample_manifest'])
    samples = apply_pilot(select_partition(load_samples(data), split, 'dev', data), selection, split)
    model = config['model']
    snapshot = snapshot_download(model['name'], revision=model['revision'], local_files_only=True)
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False,
        use_fast=model['processor']['use_fast'], min_pixels=model['min_pixels'], max_pixels=model['max_pixels'],
        size={'shortest_edge': model['min_pixels'], 'longest_edge': model['max_pixels']},
        **model['processor']['parameters'])
    # prepare_inputs is the inference adapter's CPU method and requires no model weights.
    adapter = LocalVLM.__new__(LocalVLM)
    adapter.processor, adapter.config = processor, model
    report = {'schema': 'proposal-input-audit-1', 'status': 'running', 'technical_status': 'running',
              'identity': audit_identity(config, selection), 'processor': processor_report(processor, model),
              'pipeline': 'decoded original RGB -> intervention -> LocalVLM.prepare_inputs',
              'rounding': 'max(1, Python round(original dimension * scale)); ties to even',
              'blur_implementation': 'Pillow GaussianBlur: radius is sigma, extended box-filter approximation',
              'execution': {'device': 'cpu', 'model_weights_loaded': False, 'model_inference_calls': 0,
                            'gpu_memory_bytes': 0},
              'provenance': {'config_sha256': digest(config), 'source_split_sha256': file_digest(root / config['data']['split_manifest']),
                             'code_sha256': {p: file_digest(root / p) for p in (
                                 'src/evaluation/proposal_input_audit.py', 'src/evaluation/input_audit.py',
                                 'src/models/local.py', 'src/models/preprocessing.py', 'src/perturbations/transforms.py')}},
              'cases': {}, 'images': [], 'failures': [], 'warnings': []}
    (output / 'images').mkdir(parents=True)
    sections, actual_paths = [], {}
    started = time.perf_counter()
    try:
        for sample in samples:
            source = sample.load_images()
            source_hashes = [image_digest(im) for im in source]
            prompt = build_prompt(sample.question, sample.choices, config['protocol'])
            cases, arrays = {}, {}
            for condition in config['conditions']:
                name = condition['name']
                images, transform = apply_condition(source, (), condition, stable_seed(config['seed'], sample.sample_id))
                adapter.last_generation = {}
                tick = time.perf_counter()
                inputs = adapter.prepare_inputs(ModelRequest(sample.sample_id, prompt, images, len(sample.choices), config['seed']))
                elapsed = time.perf_counter() - tick
                telemetry = adapter.last_generation
                cases[name] = {'image_hashes': [image_digest(im) for im in images],
                               'submitted_sizes_wh': [list(im.size) for im in images],
                               'grids': telemetry['image_grid_thw'],
                               'tensor_hashes': [e['pixel_values_sha256'] for e in telemetry['images']],
                               'visual_tokens': telemetry['visual_tokens'], 'input_tokens': telemetry['input_tokens'],
                               'prompt_sha256': telemetry['prompt_sha256'],
                               'rendered_prompt_sha256': telemetry['rendered_prompt_sha256'],
                               'processor_seconds': elapsed, 'study': None, 'perturbation': transform,
                               'grid_report': telemetry['images'], 'order_verified_by_single_image_processing': True}
                arrays[name] = []
                offset = 0
                for i, (im, entry) in enumerate(zip(images, telemetry['images'])):
                    pixels = inputs['pixel_values'][offset:offset + entry['patches']]
                    offset += entry['patches']
                    solo = processor.image_processor(images=[im], return_tensors='pt', device='cpu')
                    if (solo['image_grid_thw'].tolist() != [entry['grid_thw']]
                            or tensor_digest(solo['pixel_values']) != entry['pixel_values_sha256']):
                        raise ValueError('Batch image order or tensor differs from single-image processing')
                    arrays[name].append(unpack_image(pixels, entry['grid_thw'], model['processor']['parameters']))
                if name == 'text_only' and (images or telemetry['visual_tokens'] or 'pixel_values' in inputs):
                    raise ValueError('Text-only unexpectedly carries visual input')
            if source_hashes != [image_digest(im) for im in source]:
                raise ValueError('Intervention mutated original RGB')
            if any(cases[n]['grids'] != cases['baseline']['grids'] for n in VISUAL):
                raise ValueError('Paired image grids differ')
            if any(cases[n]['submitted_sizes_wh'] != cases['baseline']['submitted_sizes_wh'] for n in VISUAL):
                raise ValueError('Intervention changed submitted size')
            report['cases'][sample.sample_id] = cases
            actual_paths[sample.sample_id] = []
            links = []
            for i, original in enumerate(source):
                key = digest([sample.sample_id, i])[:16]
                paths = {n: f'images/{key}-{n}.png' for n in VISUAL}
                actual = [to_image(arrays[n][i]) for n in VISUAL]
                for n, image in zip(VISUAL, actual):
                    image.save(output / paths[n])
                actual_paths[sample.sample_id].append(paths)
                item = {'sample_id': sample.sample_id, 'source_group': sample.metadata['key_image'],
                        'image_index': i, 'original_size_wh': list(original.size), 'source_rgb_sha256': source_hashes[i],
                        'source_file_sha256': file_digest(sample.image_paths[i]), 'actual_images': paths, 'comparisons': {}}
                pairs = [('baseline', n) for n in VISUAL[1:]] + [('blur_weak', 'blur_strong'), ('resolution_weak', 'resolution_strong')]
                for left, right in pairs:
                    metric = difference(arrays[left][i], arrays[right][i])
                    metric['tensor_changed'] = cases[left]['tensor_hashes'][i] != cases[right]['tensor_hashes'][i]
                    item['comparisons'][left + ':' + right] = metric
                    if not metric['tensor_changed']:
                        report['failures'].append({'sample_id': sample.sample_id, 'image_index': i, 'pair': [left, right],
                                                   'reason': 'identical actual processor tensor'})
                    if metric['rgb_mae_0_1'] < 1 / 255:
                        report['warnings'].append({'sample_id': sample.sample_id, 'image_index': i, 'pair': [left, right],
                                                   'reason': 'mean change below 1/255; numerical diagnostic, not a visibility threshold'})
                preview = f'images/{key}-preview.png'
                montage([original, *actual], ['Original RGB (fitted)', *VISUAL], output / preview)
                item['preview'] = preview
                report['images'].append(item)
                links.append(f'<p>Image {i + 1}; actual PNGs: ' + ' | '.join(f'<a href="{paths[n]}">{n}</a>' for n in VISUAL) +
                             f'</p><a href="{preview}"><img loading="lazy" src="{preview}"></a>')
            sections.append(f'<details><summary>Question {html.escape(sample.sample_id)} / source {sample.metadata["key_image"][:12]}</summary>' + ''.join(links) + '</details>')
            write_json(output / 'audit.json', report)
            print(f'Audited {len(report["cases"])}/{len(samples)} questions', flush=True)
        report['human_review'] = review_packet(output, samples, actual_paths, config['seed'])
        report['technical_status'] = 'passed' if not report['failures'] else 'failed'
        report['status'] = 'human_review_pending' if not report['failures'] else 'failed'
        times = [c['processor_seconds'] for cases in report['cases'].values() for c in cases.values()]
        report['summary'] = {'n_questions': len(samples), 'n_source_groups': len({s.metadata['key_image'] for s in samples}),
                             'n_conditions': 6, 'n_cases': 6 * len(samples), 'n_image_references': len(report['images']),
                             'n_solo_order_checks': 5 * len(report['images']), 'n_tensor_pair_checks': 6 * len(report['images']),
                             'n_identical_tensor_pairs': len(report['failures']), 'n_low_mae_warnings': len(report['warnings']),
                             'processor_seconds_total': sum(times), 'processor_seconds_median': float(np.median(times)),
                             'total_wall_seconds': time.perf_counter() - started,
                             'same_submitted_size_and_actual_grids': True, 'all_text_only_visual_tokens_zero': True,
                             'human_acceptance_established': False}
        (output / 'index.html').write_text(html_page('Proposal six-condition actual input audit',
            '<p>Development only. Original-size intervention before processor resize. PNGs reconstruct actual packed inputs; '
            'montages are display-fitted. Tensor difference does not prove visible detail loss or biological answerability. '
            'Human review is pending. No model inference was run.</p>' + ''.join(sections)), encoding='utf-8')
    except BaseException as error:
        report.update(status='failed', technical_status='failed', error_type=type(error).__name__, error=str(error))
        raise
    finally:
        write_json(output / 'audit.json', report)
    write_json(output / 'build.json', {'artifacts_sha256': {
        p.relative_to(output).as_posix(): file_digest(p) for p in sorted(output.rglob('*')) if p.is_file() and p.name != 'build.json'}})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/proposal_inputs.json')
    parser.add_argument('--output', default='outputs/input-audit/proposal50-v1')
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    report = run_audit(load_config(args.config), args.output, args.root)
    print(report.get('summary'))
    if report['technical_status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
