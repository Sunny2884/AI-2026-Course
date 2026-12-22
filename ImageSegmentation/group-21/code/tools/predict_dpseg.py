#!/usr/bin/env python3
"""Run Swin-Large DPSeg or its ablations on an RGB-D pair or a course ZIP.

Inference uses CUDA:0 (select the physical GPU with CUDA_VISIBLE_DEVICES).
The check-manifest command and help do not initialize CUDA.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_MANIFEST = ROOT / 'configs/dpseg_current.json'


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def resolve(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    temporary = Path(path).with_suffix(Path(path).suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def verify_reference(item, label):
    path = resolve(item['path'])
    if not path.is_file():
        raise FileNotFoundError(f'{label} requires the original local file: {path}')
    if digest(path) != item['sha256']:
        raise ValueError(f'{label} SHA256 differs: {path}')
    return path


def test_order_digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


def verified_weights(manifest, config, stage, base=None, heads=None):
    """Accept either pinned file representation, never an unverified replacement."""
    from rgbd_seg.dpseg_inference import required_weights
    keys = required_weights(stage)
    if heads and 'heads' not in keys:
        raise ValueError(f'{stage} does not use a point head')
    result = {}
    for name in keys:
        override = heads if name == 'heads' else base
        published = config['weights'][name]
        local = manifest['weights'].get(name)
        path = resolve(published['path'])
        if override:
            path = Path(override).expanduser().resolve()
        elif not path.exists() and local:
            path = resolve(local['path'])
        if not path.is_file():
            raise FileNotFoundError(
                f'Missing {name} weights. Place {Path(published["path"]).name} in '
                f'{resolve(published["path"]).parent} (see docs/model_weights.md).')
        sha = digest(path)
        if sha == published['sha256'] and path.stat().st_size == published['bytes']:
            fmt = 'safetensors'
        elif local and sha == local['sha256'] == published['source_sha256']:
            fmt = 'torch'
        else:
            raise ValueError(f'{name} weight SHA256 differs: {path}')
        result[name] = dict(path=str(path), sha256=sha, format=fmt)
    return result


def check_manifest(path, *, verify_weights=False, verify_evidence=False, stage='S4',
                   base=None, heads=None, inference_config=False):
    """Check bundled sources offline and authenticate local originals when present."""
    from rgbd_seg.course_dpseg import DEFAULT_MERGE, DEFAULT_OVERLAP, OVERLAP_CONFIGS
    from rgbd_seg.course_guarded_merge import POLICY
    from rgbd_seg.course_portable import source_path, TRANSFORMERS_SOURCE, verify_sources

    path = resolve(path)
    manifest = read(path)
    if manifest['schema'] != 'dpseg-current-v1':
        raise ValueError('Unsupported DPSeg manifest schema')
    if (manifest['default']['strategy'] != DEFAULT_MERGE
            or manifest['default']['overlap'] != DEFAULT_OVERLAP
            or manifest['overlap_configs'] != json.loads(json.dumps(OVERLAP_CONFIGS))
            or manifest['guarded_merge_policy'] != json.loads(json.dumps(POLICY))):
        raise ValueError('Manifest strategy, merge policy or geometry differs from the inference module')
    required = {'tools/predict_dpseg.py', 'rgbd_seg/course_dpseg.py', 'rgbd_seg/dpseg_inference.py',
                'rgbd_seg/course_guarded_merge.py', 'tools/evaluate_course_swinl_removal.py'}
    if not required <= manifest['source_sha256'].keys():
        raise ValueError('Manifest omits required inference sources')
    for name, checksum in manifest['source_sha256'].items():
        source = resolve(name)
        if not source.is_relative_to(ROOT) or digest(source) != checksum:
            raise ValueError(f'Current source SHA256 differs: {name}')
    config = read(verify_reference(manifest['inference'], 'Bundled inference configuration'))
    if (config['schema'] != 'dpseg-inference-v1'
            or config['protocol_sha256'] != manifest['protocol']['sha256']
            or config['system_protocol_sha256'] != manifest['system_protocol']['sha256']
            or config['test_count'] != manifest['dataset']['split_counts']['test']):
        raise ValueError('Bundled configuration differs from the frozen protocol lineage')
    if digest(source_path('/' + TRANSFORMERS_SOURCE)) != config['transformers_mask2former_sha256']:
        raise ValueError('Install the pinned Transformers implementation from requirements.txt')
    for name, checksum in config['new_source_sha256'].items():
        if manifest['source_sha256'].get(name) != checksum:
            raise ValueError(f'Frozen reference source omitted or changed: {name}')
    if set(manifest['weights']) != {'base', 'heads'}:
        raise ValueError('Expected base and heads weights')
    for name, item in manifest['weights'].items():
        if item['sha256'] != config['weights'][name]['source_sha256']:
            raise ValueError(f'Weight lineage differs: {name}')

    # The complete research protocols contain private paths. If supplied, keep
    # their original byte checks in addition to the portable inference checks.
    originals = {}
    for key in ('protocol', 'system_protocol'):
        item = manifest[key]
        if verify_evidence or resolve(item['path']).exists():
            originals[key] = read(verify_reference(item, key))
    if 'protocol' in originals:
        reference = originals['protocol']
        if (reference['new_source_sha256'] != config['new_source_sha256']
                or reference['system_protocol']['sha256'] != config['system_protocol_sha256']
                or test_order_digest(reference['image_ids']) != config['test_ids_sha256']
                or any(reference['weights'][k]['sha256'] != v['sha256']
                       for k, v in manifest['weights'].items())):
            raise ValueError('Bundled settings differ from the original experiment')
    if 'system_protocol' in originals:
        verify_sources(originals['system_protocol']['system_source_sha256'])
    if verify_evidence:
        for name, item in manifest['test_evidence']['artifacts'].items():
            verify_reference(item, f'Test evidence {name}')
    receipt = dict(status='passed', manifest=str(path), manifest_sha256=digest(path),
                   sources_verified=True, weights_verified=verify_weights,
                   original_protocols_verified=sorted(originals), evidence_files_verified=verify_evidence,
                   archive_sha256_verified=False, stage=stage, default=manifest['default'])
    if verify_weights:
        receipt['weights'] = verified_weights(manifest, config, stage, base, heads)
    # Existing experiment tools consume the original plan when available.
    plan = config if inference_config else originals.get('protocol', config)
    return manifest, plan, receipt



def selected_indices(raw, count):
    try:
        values = [int(part.strip()) for part in raw.split(',')]
    except ValueError as error:
        raise ValueError('--indices must be comma-separated integer positions') from error
    if not values or len(set(values)) != len(values) or any(i < 0 or i >= count for i in values):
        raise ValueError('--indices must be unique, nonnegative, in-range positions')
    return sorted(values)


@contextmanager
def prediction_inputs(args, manifest, config):
    """Provide ordered image records and a lazy sample reader for both input modes."""
    from rgbd_seg.dpseg_inference import load_pair

    if args.command == 'pair':
        sample = load_pair(args.rgb, args.depth, args.depth_scale_m, args.depth_invalid, args.stage)
        details = dict(split='pair', full_split=False, archive_sha256_verified=False,
                       rgb=str(args.rgb), depth=str(args.depth) if args.stage != 'S0' else None,
                       depth_scale_m=args.depth_scale_m, depth_invalid_code=args.depth_invalid)
        yield [(args.image_id, args.rgb.name)], lambda _: sample, None, details
        return

    from rgbd_seg.course_archive import CourseArchive
    from rgbd_seg.course_depth_backbone import load_sample

    archive = args.archive.expanduser().resolve() if args.archive else resolve(manifest['dataset']['archive'])
    if not archive.is_file():
        raise FileNotFoundError('Provide a local course ZIP with --archive or use pair for your own images.')
    if args.verify_archive and digest(archive) != manifest['dataset']['archive_sha256']:
        raise ValueError('Archive SHA256 differs from the recorded course dataset')
    with CourseArchive(archive, split=args.split) as data:
        if len(data) != manifest['dataset']['split_counts'][args.split]:
            raise ValueError('Archive image count differs from the official split')
        if args.split == 'test' and test_order_digest(data.image_ids) != config['test_ids_sha256']:
            raise ValueError('Test IDs/order differ from the reference protocol')
        if any((row['height'], row['width']) != (1024, 1024) for row in data.images):
            raise ValueError('DPSeg requires original 1024 by 1024 images')
        indices = range(len(data)) if args.all else selected_indices(args.indices, len(data))
        records = [(data.image_ids[i], data.images[i]['file_name']) for i in indices]

        def sample_for(index):
            if args.stage == 'S0':
                return data.load_rgb(indices[index])
            return load_sample(data, records[index][0], 'depth')

        details = dict(archive=str(archive), archive_bytes=archive.stat().st_size,
                       archive_sha256_verified=args.verify_archive,
                       expected_archive_sha256=manifest['dataset']['archive_sha256'],
                       split=args.split, full_split=args.all)
        yield records, sample_for, data, details


def dataset(args):
    if args.evaluate and not args.all:
        raise ValueError('--evaluate requires --all and an explicitly selected --split')
    if args.overlap is not None and args.stage != 'S4':
        raise ValueError('Only S4 uses --overlap')
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f'Output must be a new directory: {output}')
    manifest, config, receipt = check_manifest(args.manifest, stage=args.stage, inference_config=True)
    overlap = manifest['default']['overlap'] if args.overlap is None else args.overlap
    tiled = args.stage == 'S4'
    import torch
    from rgbd_seg.course_dpseg import four_tile_geometry
    from rgbd_seg.dpseg_inference import configure_cuda, load_models, predict_stage
    from rgbd_seg.course_submission import SubmissionWriter
    from rgbd_seg.course_dafusion_eval import score_predictions, validate_csv_fast

    with prediction_inputs(args, manifest, config) as (records, sample_for, data, details):
        ids = [image_id for image_id, _ in records]
        weights = verified_weights(manifest, config, args.stage, args.base_weights, args.head_weights)
        configure_cuda()
        output.mkdir(parents=True, exist_ok=False)
        started = time.monotonic()
        run = dict(receipt, **details)
        run.update(status='loading', created_at_utc=datetime.now(timezone.utc).isoformat(),
            images=len(ids), image_ids=ids, weights=weights, weights_verified=True,
            strategy=manifest['default']['strategy'] if tiled else 'whole_image',
            geometry=four_tile_geometry(overlap) if tiled else None,
            is_current_default=tiled and overlap == manifest['default']['overlap'],
            submission_ready=False, evaluation_requested=args.evaluate, camera_intrinsics_used=False,
            prediction_input_keys=['image'] if args.stage == 'S0' else ['image', 'depth_m', 'depth_valid'],
            source_sha256=manifest['source_sha256'])

        try:
            write(output / 'run.json', run)
            write(output / 'manifest_snapshot.json', manifest)
            adapter, heads = load_models(config, weights, args.stage)
            run.update(status='predicting', weights_verified=True, gpu=torch.cuda.get_device_name(0))
            write(output / 'run.json', run)
            predicted = 0
            with (output / 'predictions.jsonl').open('x') as stream, \
                    SubmissionWriter(output / 'submission.csv', ids) as writer, torch.inference_mode():
                for position, (image_id, file_name) in enumerate(records, 1):
                    sample = sample_for(position - 1)
                    predictions, statistics = predict_stage(args.stage, adapter, heads, sample, overlap)
                    writer.write(image_id, predictions)
                    stream.write(json.dumps(dict(image_id=image_id,
                        file_name=file_name, predictions=predictions,
                        statistics=statistics), allow_nan=False) + '\n')
                    stream.flush()
                    predicted += len(predictions)
                    if position == 1 or position % 25 == 0 or position == len(ids):
                        print(json.dumps(dict(stage='predicting', completed=position,
                            images=len(ids), predicted_instances=predicted)), flush=True)
            validation = validate_csv_fast(output / 'submission.csv', ids)
            write(output / 'csv_validation.json', validation)
            metrics = None
            if args.evaluate:
                evaluation = score_predictions(data, output / 'predictions.jsonl', output)
                evaluation.update(camera_intrinsics_used=False, merge_strategy=run['strategy'],
                    overlap=overlap if tiled else None, stage=args.stage, manifest_sha256=receipt['manifest_sha256'])
                write(output / 'evaluation.json', evaluation)
                metrics = evaluation['metrics']
            _, _, final_receipt = check_manifest(args.manifest)
            if final_receipt['manifest_sha256'] != receipt['manifest_sha256']:
                raise ValueError('Manifest changed during prediction')
            run.update(status='completed', submission_ready=details['split'] == 'test' and args.all,
                elapsed_seconds=time.monotonic() - started,
                predicted_instances=predicted, metrics=metrics,
                predictions_sha256=digest(output / 'predictions.jsonl'),
                csv_sha256=digest(output / 'submission.csv'))
            write(output / 'run.json', run)
        except BaseException as error:
            run.update(status='failed', error=f'{type(error).__name__}: {error}',
                elapsed_seconds=time.monotonic() - started)
            write(output / 'run.json', run)
            raise
    print(json.dumps(dict(status='completed', output=str(output), images=len(ids),
        submission_ready=run['submission_ready'], metrics=metrics), ensure_ascii=False))


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest='command', required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--manifest', default=str(DEFAULT_MANIFEST))
    common.add_argument('--stage', choices=('S0', 'S1', 'S2', 'S3', 'S4'), default='S4',
                        help='cumulative ablation row, default S4 (full DPSeg)')
    common.add_argument('--base-weights', help='verified RGB (S0) or RGB-D base checkpoint')
    common.add_argument('--head-weights', help='verified point-head checkpoint for S2–S4')
    check = commands.add_parser('check-manifest', parents=[common], help='verify sources on CPU')
    check.add_argument('--verify-weights', action='store_true', help='also hash the selected model weights')
    check.add_argument('--verify-evidence', action='store_true', help='requires the original local experiment files')

    infer = argparse.ArgumentParser(add_help=False, parents=[common])
    infer.add_argument('--output', required=True, type=Path, help='new output directory, never overwritten')
    infer.add_argument('--overlap', type=float, choices=(0., .2, .4, .6, .8),
                       help='S4 only, default 0.4, changing this also changes crop size')
    pair = commands.add_parser('pair', parents=[infer], help='predict one 1024-square RGB-D pair on CUDA')
    pair.add_argument('--rgb', type=Path, required=True, help='1024 by 1024 RGB image')
    pair.add_argument('--depth', type=Path, help='aligned uint16 camera-axis Z PNG (S1–S4)')
    pair.add_argument('--depth-scale-m', type=float, help='metres per stored depth unit (S1–S4)')
    pair.add_argument('--depth-invalid', type=int, default=0, help='invalid depth code, default 0')
    pair.add_argument('--image-id', type=int, default=1, help='numeric ID for the output row')
    pair.set_defaults(evaluate=False, all=False)
    predict = commands.add_parser('dataset', parents=[infer], help='predict course val/test images on CUDA')
    predict.add_argument('--archive', type=Path, help='local course ZIP')
    predict.add_argument('--verify-archive', action='store_true', help='hash the entire archive before inference')
    predict.add_argument('--split', choices=('val', 'test'), required=True)
    scope = predict.add_mutually_exclusive_group(required=True)
    scope.add_argument('--all', action='store_true', help='predict the complete selected split')
    scope.add_argument('--indices', help='comma-separated zero-based indices, emitted in official order')
    predict.add_argument('--evaluate', action='store_true', help='score the full labeled split, requires --all')
    return result


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        if args.command == 'check-manifest':
            if (args.base_weights or args.head_weights) and not args.verify_weights:
                cli.error('Use --verify-weights when supplying checkpoint paths')
            _, _, receipt = check_manifest(args.manifest, stage=args.stage,
                verify_weights=args.verify_weights, verify_evidence=args.verify_evidence,
                base=args.base_weights, heads=args.head_weights)
            print(json.dumps(receipt, indent=2, ensure_ascii=False))
        else:
            dataset(args)
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        cli.error(str(error))


if __name__ == '__main__':
    main()
