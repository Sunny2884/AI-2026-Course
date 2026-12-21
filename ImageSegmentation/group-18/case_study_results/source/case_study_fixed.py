"""128-image, fixed-T4-weight intervention study. Use run_corex.sh.

T0..T4 here are NEW display aliases, not the retrained T0..T4 in CASE_STUDY_PLAN.
Inference reads image-only metadata; annotations are used for scoring afterwards.
"""
import argparse
import contextlib
import csv
import gzip
import io
import json
import logging
from pathlib import Path
import random
import time
import types

import settings
import numpy as np
import torch
from torch.nn import functional as F
from pycocotools import mask as mu
from io_utils import atomic_json, sha
from eval_local import NativeInputs, encode, merge, read


VARIANTS = {
    'T0': dict(name='Complete T4: five views + mask NMS', mode='full', views=5, nms=True),
    'T1': dict(name='T4 with geometry residual disabled', mode='no_geometry', views=5, nms=True),
    'T2': dict(name='T4 with all fusion gates fixed to one', mode='unit_gate', views=5, nms=True),
    'T3': dict(name='T4 full-image inference only', mode='full', views=1, nms=False),
    'T4': dict(name='T4 five views, top-100 without NMS', mode='full', views=5, nms=False),
}
SOURCE_FILES = ('case_study_fixed.py', 'eval_local.py', 'geometry_fusion.py',
                'geometry_signals.py', 'train_maskdino_extra.py')


def clean(p):
    return {k: p[k] for k in ('image_id', 'category_id', 'score', 'segmentation')}


def prepare(a):
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    checkpoint = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    state = checkpoint['run_state']
    root = Path(state['config']['data_root']).resolve()
    stats = Path(state['config']['geometry_stats'])
    assert sha(stats) == state['geometry_stats_sha256']
    (out/'geometry_stats.json').write_bytes(stats.read_bytes())
    rng = random.Random(a.seed)
    shards = sorted((root/'annotations/val').glob('*.json.gz'))
    assert 0 < a.limit <= len(shards)
    selected = sorted(rng.sample(shards, a.limit))
    records, anns, selection, hashes = [], [], [], {}
    required = ('id', 'file_name', 'depth_file_name', 'height', 'width',
                'depth_scale_m', 'depth_invalid_code', 'depth_semantics')
    for path in selected:
        hashes[str(path)] = sha(path)
        raw = json.loads(gzip.decompress(path.read_bytes()))
        image = rng.choice(sorted(raw['images'], key=lambda r: r['id']))
        record = {k: image[k] for k in required}
        record['camera'] = {'K': image['camera']['K']}
        assert record['height'] == record['width'] == 1024
        assert record['depth_semantics'] == 'camera_axis_z'
        records.append(record)
        selection.append(dict(image_id=image['id'], scene_id=image['scene_id'],
                              source=str(path), view=image['view'],
                              composition=image.get('composition'), density=image.get('density')))
        for ann in raw['annotations']:
            if ann['image_id'] != image['id'] or ann['area'] <= 0:
                continue
            assert ann['category_id'] == 1
            copied = {k: ann[k] for k in ('image_id', 'category_id', 'segmentation', 'area', 'bbox')}
            copied.update(id=len(anns)+1, source_annotation_id=ann['id'], iscrowd=ann.get('iscrowd', 0))
            anns.append(copied)
    ids = [r['id'] for r in records]
    assert len(set(ids)) == len(ids) == a.limit
    assert not set(ids) & set(state['training_image_ids'])
    assert len({r['scene_id'] for r in selection}) == a.limit
    for r in records:
        assert (root/r['file_name']).is_file() and (root/r['depth_file_name']).is_file()
    atomic_json(out/'images.json', dict(images=records))
    atomic_json(out/'selection.json', selection)
    atomic_json(out/'ground_truth.json', dict(info={}, images=[
        {k: r[k] for k in ('id', 'height', 'width')} for r in records],
        annotations=anns, categories=[dict(id=1, name='component')]))
    torch.save(dict(model=checkpoint['model'], step=checkpoint['step']), out/'model_weights.pth')
    manifest = dict(study='fixed_weight_interventions', split='val_subset', data_root=str(root), images=len(records),
                    instances=len(anns), image_ids=ids, selection_seed=a.seed,
                    sampling='Uniform sample of 128 distinct validation shards/scenes, one random image per scene; no GT-based selection',
                    checkpoint=str(a.checkpoint.resolve()), checkpoint_sha256=sha(a.checkpoint),
                    checkpoint_step=checkpoint['step'], retrained=False, variants=VARIANTS,
                    model_weights_sha256=sha(out/'model_weights.pth'),
                    images_sha256=sha(out/'images.json'), ground_truth_sha256=sha(out/'ground_truth.json'),
                    geometry_stats_sha256=sha(out/'geometry_stats.json'), annotation_shards=hashes,
                    source_hashes={name: sha(Path(__file__).parent/name) for name in SOURCE_FILES},
                    native_side=1024, input_side=2048, crop_side=640, crop_max_area=2048,
                    crop_border_clearance=8, nms_iou=.5, max_detections=100, precision='FP32',
                    class_name='component', heads_used=False, no_training_id_overlap=True,
                    display_score_threshold=.25, case_match_iou=.5,
                    alias_note='T0..T4 are display aliases for this fixed-weight study, not separately trained models or an original RGB baseline')
    atomic_json(out/'manifest.json', manifest)
    print(json.dumps({k: manifest[k] for k in ('images', 'instances', 'checkpoint_step', 'selection_seed')}), flush=True)


def no_geometry(self, x):
    assert not self.training and x.shape[1] == 10
    return self.rgb(x[:, :3])


def unit_gate(self, x):
    assert not self.training and x.shape[1] == 10
    features, g = self.rgb(x[:, :3]), self.entry(x[:, 3:])
    for level, stage in zip(self.levels, self.stages):
        g = stage(g)
        aligned = F.interpolate(g, size=features[level].shape[-2:], mode='bilinear', align_corners=False)
        features[level] = features[level] + self.outputs[level](aligned)
    return features


@torch.inference_mode()
def raw_predict(model, sample, mode):
    native = sample['image'].to('cuda')
    proposals = []
    locations = [('full', 0, 0, 1024), ('TL', 0, 0, 640), ('TR', 384, 0, 640),
                 ('BL', 0, 384, 640), ('BR', 384, 384, 640)]
    for view_name, x, y, side in locations:
        view = native[:, y:y+side, x:x+side]
        resized = torch.cat((F.interpolate(view[None, :3], (2048, 2048), mode='bilinear', align_corners=False)[0],
                             F.interpolate(view[None, 3:], (2048, 2048), mode='nearest')[0]))
        pred = model([dict(image=resized, height=side, width=side)])[0]['instances']
        assert pred.pred_classes.eq(0).all()
        for j, (mask, score) in enumerate(zip(pred.pred_masks.bool().cpu().numpy(), pred.scores.cpu().tolist())):
            area = int(mask.sum())
            if not area or (side != 1024 and area > 2048):
                continue
            if side != 1024:
                yy, xx = np.nonzero(mask)
                if ((x > 0 and xx.min() < 8) or (y > 0 and yy.min() < 8)
                        or (x+side < 1024 and xx.max() >= side-8)
                        or (y+side < 1024 and yy.max() >= side-8)):
                    continue
                full = np.zeros((1024, 1024), np.uint8)
                full[y:y+side, x:x+side] = mask
            else:
                full = mask
            assert np.isfinite(score) and 0 <= score <= 1
            proposals.append(dict(image_id=sample['image_id'], category_id=1, score=score,
                                  segmentation=encode(full), _view=view_name,
                                  _candidate_id=f'{mode}:{view_name}:{j}'))
        del pred, resized
    return proposals


def infer(a):
    import train_maskdino_extra as base
    from geometry_fusion import install
    out = a.output.resolve()
    manifest = read(out/'manifest.json')
    for name, expected in manifest['source_hashes'].items():
        assert sha(Path(__file__).parent/name) == expected, f'Inference source changed: {name}'
    for name, key in [('model_weights.pth', 'model_weights_sha256'), ('images.json', 'images_sha256'),
                      ('geometry_stats.json', 'geometry_stats_sha256')]:
        assert sha(out/name) == manifest[key]
    worker = out/f'worker_{a.shard:02d}'
    worker.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(worker/'inference.log')])
    torch.set_num_threads(4)
    records = read(out/'images.json')['images']
    indices = list(range(a.shard, len(records), a.shards))
    pending = [i for i in indices if not all((out/v/'images'/f'{i:05d}.json').exists() for v in VARIANTS)]
    with contextlib.redirect_stdout(io.StringIO()):
        model_dir = worker/'model'
        model_dir.mkdir(exist_ok=True)
        model, _ = base.build(model_dir, 'rgb')
    install(model)
    checkpoint = torch.load(out/'model_weights.pth', map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'], strict=True)
    del checkpoint
    model.eval()
    assert model.num_queries == 300 and model.test_topk_per_image == 100
    original = model.backbone.forward
    forwards = dict(full=original, no_geometry=types.MethodType(no_geometry, model.backbone),
                    unit_gate=types.MethodType(unit_gate, model.backbone))
    dataset = NativeInputs(manifest['data_root'], records, read(out/'geometry_stats.json'), pending)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, collate_fn=list, num_workers=a.workers,
                                        **({'multiprocessing_context': 'spawn', 'prefetch_factor': 2} if a.workers else {}))
    started = time.monotonic()
    logging.info('Strictly loaded step=%s; GPU=%s; shard=%s/%s; pending=%s',
                 manifest['checkpoint_step'], torch.cuda.get_device_name(0), a.shard, a.shards, len(pending))
    for count, batch in enumerate(loader, 1):
        sample = batch[0]
        filename = f"{sample['index']:05d}.json"
        for mode in ('full', 'no_geometry', 'unit_gate'):
            raw_path = out/'raw'/mode/filename
            model.backbone.forward = forwards[mode]
            if raw_path.exists():
                raw = read(raw_path)
            else:
                raw = raw_predict(model, sample, mode)
                atomic_json(raw_path, raw)
            if mode == 'full':
                results = dict(T0=merge(raw), T3=[p for p in raw if p['_view']=='full'],
                               T4=sorted(raw, key=lambda p:p['score'], reverse=True)[:100])
                if a.check_reference and count == 1:
                    from eval_local import predict
                    reference = predict(model, sample, 'five')
                    tested = results['T0']
                    assert len(tested) == len(reference)
                    assert all(x['segmentation']==y['segmentation'] and abs(x['score']-y['score'])<=1e-5
                               for x,y in zip(tested, reference)), 'Complete variant differs from previous evaluation'
                    atomic_json(worker/'reference_check.json', dict(status='passed', image_id=sample['image_id'],
                                                                    masks_equal=True, score_tolerance=1e-5))
            else:
                results = {('T1' if mode=='no_geometry' else 'T2'):merge(raw)}
            for variant, predictions in results.items():
                assert len(predictions) <= 100
                atomic_json(out/variant/'images'/filename, predictions)
        progress = dict(done=count, cached_at_start=len(indices)-len(pending), total=len(indices),
                        seconds=time.monotonic()-started,
                        peak_gpu_mib=torch.cuda.max_memory_allocated()/1024**2)
        atomic_json(worker/'progress.json', progress)
        if count == 1 or count % 4 == 0 or count == len(pending):
            logging.info('Images %s/%s; %.2f seconds/image (all five variants)', count, len(pending), progress['seconds']/count)
    atomic_json(worker/'completed.json', dict(images=len(indices), shard=a.shard, shards=a.shards))


def score(a):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    out = a.output.resolve()
    manifest = read(out/'manifest.json')
    assert sha(out/'ground_truth.json') == manifest['ground_truth_sha256']
    gt = COCO(str(out/'ground_truth.json'))
    results = {}
    names = ('AP', 'AP50', 'AP75', 'APs', 'APm', 'APl', 'AR1', 'AR10', 'AR100', 'ARs', 'ARm', 'ARl')
    for variant, config in VARIANTS.items():
        predictions = []
        for i, image_id in enumerate(manifest['image_ids']):
            items = read(out/variant/'images'/f'{i:05d}.json')
            assert len(items) <= 100 and all(p['image_id']==image_id for p in items)
            predictions.extend(clean(p) for p in items)
        atomic_json(out/variant/'predictions.json', predictions)
        dt = gt.loadRes(predictions)
        evaluator = COCOeval(gt, dt, 'segm')
        evaluator.params.imgIds = manifest['image_ids']
        evaluator.params.catIds = [1]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        values = {k:float(v*100) if v>=0 else None for k,v in zip(names, evaluator.stats)}
        result = dict(variant=variant, **config, images=manifest['images'],
                      instances=manifest['instances'], predictions=len(predictions),
                      metric_scale='0-100 percent', mask_metrics=values)
        atomic_json(out/variant/'metrics.json', result)
        results[variant] = result
        print(json.dumps(result), flush=True)
    atomic_json(out/'metrics.json', dict(study=manifest['study'], retrained=False,
                                        checkpoint_sha256=manifest['checkpoint_sha256'], results=results))
    with (out/'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['variant','name',*names,'predictions'])
        writer.writeheader()
        for variant, result in results.items():
            writer.writerow(dict(variant=variant,name=result['name'],predictions=result['predictions'],**result['mask_metrics']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit', type=int, default=128)
    p.add_argument('--seed', type=int, default=20261110)
    p = sub.add_parser('infer')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--check-reference', action='store_true')
    p = sub.add_parser('score')
    p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'infer' and not 0 <= args.shard < args.shards:
        parser.error('Invalid shard')
    dict(prepare=prepare, infer=infer, score=score)[args.command](args)
