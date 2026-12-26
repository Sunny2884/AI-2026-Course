# =============================================================================
# Import required libraries
# =============================================================================
import os
import random
import numpy as np
import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.transforms import transforms

def parse_args():
    parser = argparse.ArgumentParser(description="")

    parser.add_argument('--source_dir',
                        default="assets/datasets/CelebA-HQ/female",
                        type=str,
                        help="source images folder path")
    parser.add_argument('--target_path',
                        default="assets/target_images/syn_tar_1_female.png",
                        type=str,
                        help="path to the target image")
    parser.add_argument('--anonymized_image_dir',
                        default="results",
                        type=str)

    parser.add_argument('--MTCNN_cropping',
                        default=True,
                        type=bool)

    parser.add_argument('--image_size',
                        default=512,
                        type=int)
    parser.add_argument('--seed',
                        default=0,
                        type=int,
                        help='random seed used for candidate generation')
    parser.add_argument('--diffusion_steps',
                        default=45,
                        type=int)

    parser.add_argument('--sim_weight',
                        default=1,
                        type=int)
    parser.add_argument('--dissim_weight',
                        default=0.0,
                        type=int)
    parser.add_argument('--optim_weight',
                        default=0.8,
                        type=float)
    parser.add_argument('--skip_reid',
                        action='store_true',
                        help='skip FaceNet re-identification evaluation')
    parser.add_argument('--simple_mask',
                        action='store_true',
                        help='use a centered elliptical face mask (baseline fallback)')
    parser.add_argument('--resume',
                        action='store_true',
                        help='skip samples whose image, mask and latent outputs already exist')
    parser.add_argument('--joint_loss_config', type=str, default=None,
                        help='JSON config for explicit joint supervision; requires CUDA for generation')
    
    '''
    label_list = ['1: skin', '2: nose', '3: eye_glasses', '4: l_eye', 
                  '5: r_eye', '6: l_brow', '7:r_brow', '10: mouth', 
                  '11: u_lip', '12: l_lip']
    '''
    parser.add_argument('--masks',
                        default=[1, 2, 3, 4, 5, 6, 7, 10, 11, 12],
                        type=list,
                        help="")
    parser.add_argument('--excluded_masks',
                        default=[3],
                        type=list,
                        help="")
                
    args = parser.parse_args()
    return args


def initialize_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


if __name__ == "__main__":
    #
    args = parse_args()
    args.joint_config = None
    if args.joint_loss_config:
        from criteria.joint_loss import load_config
        args.joint_config = load_config(args.joint_loss_config)
        if not torch.cuda.is_available():
            raise RuntimeError('No CUDA GPU. Run scripts/preflight_joint.py for CPU validation; generate when GPU is available.')
        output_path = Path(args.anonymized_image_dir).resolve()
        allowed_root = (Path.cwd() / 'results').resolve()
        if allowed_root not in output_path.parents:
            raise ValueError('Joint outputs must be a fresh directory inside this copy/results/')
        code_files = ['main.py', 'optimization.py', 'criteria/joint_loss.py',
                      'ldm/models/diffusion/ddim.py', 'dataset.py', 'criteria/expression_loss.py']
        manifest = {
            'joint_config': asdict(args.joint_config),
            'source_dir': str(Path(args.source_dir).resolve()),
            'target_path': str(Path(args.target_path).resolve()),
            'seed': args.seed, 'diffusion_steps': args.diffusion_steps,
            'image_size': args.image_size, 'simple_mask': args.simple_mask,
            'masks': args.masks, 'excluded_masks': args.excluded_masks,
            'code_sha256': {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in code_files},
            'storage_policy': 'FULL_STORAGE_V1',
        }
        payload = json.dumps(manifest, sort_keys=True, indent=2)
        args.joint_run_id = hashlib.sha256(payload.encode()).hexdigest()
        manifest_path = output_path / 'run_manifest.json'
        if manifest_path.exists():
            if json.loads(manifest_path.read_text()) != manifest:
                raise ValueError('Output belongs to a different configuration/code version. Choose a new output directory.')
        else:
            if output_path.exists() and any(output_path.iterdir()):
                raise ValueError('Refusing to mix new joint run with existing files without a run manifest')
            output_path.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(payload, encoding='utf-8')
    initialize_seed(args.seed)
    # Defer CUDA-dependent legacy utilities until after --help and GPU checks.
    from omegaconf import OmegaConf
    from ldm.models.diffusion.ddim import DDIMSampler
    from ldm.util import instantiate_from_config
    from dataset import ImageDataset
    from optimization import Optimization
    #
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    #
    config = OmegaConf.load(
        'configs/stable-diffusion/v2-inpainting-inference.yaml')
    model = instantiate_from_config(config.model)
    model.load_state_dict(torch.load(
        'assets/ldm/512-inpainting-ema.ckpt')["state_dict"], strict=False)
    for param in model.parameters():
        param.requires_grad = False
    model.eval()
    model = model.to(args.device)
    sampler = DDIMSampler(model, args.device)

    # Load the dataset
    dataset = ImageDataset(
        args.source_dir,
        args.target_path,
        transforms.Compose([transforms.Resize((args.image_size, args.image_size)),
                            transforms.ToTensor(),
                            transforms.Normalize([0.5, 0.5, 0.5],
                                                 [0.5, 0.5, 0.5])]
                           )
    )
    if args.resume:
        before = len(dataset.source_dir)

        def is_complete(item):
            image_name, _ = item
            complete = all([
                os.path.isfile(os.path.join(args.anonymized_image_dir,
                                            'images', f'{image_name}.png')),
                os.path.isfile(os.path.join(args.anonymized_image_dir,
                                            'masks', f'{image_name}_m.png')),
                # FULL_STORAGE_V1
                (os.environ.get('FULL_SAVE_LATENTS', '1') == '0' or
                 os.path.isfile(os.path.join(os.environ['FULL_SHARED_STATE'],
                                             'latents', f'{image_name}_z0.npz'))),
            ])
            if complete:
                try:
                    from PIL import Image
                    with Image.open(Path(args.anonymized_image_dir) / 'images' / f'{image_name}.png') as saved:
                        saved.verify()
                except (OSError, ValueError):
                    complete = False
            if args.joint_config:
                marker = Path(args.anonymized_image_dir) / 'completed' / f'{image_name}.json'
                if not marker.is_file():
                    return False
                try:
                    return complete and json.loads(marker.read_text())['run_id'] == args.joint_run_id
                except (KeyError, ValueError):
                    return False
            return complete

        dataset.source_dir = [item for item in dataset.source_dir
                              if not is_complete(item)]
        print(f'Resume: {before - len(dataset.source_dir)} complete, '
              f'{len(dataset.source_dir)} remaining')
    args.dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

    opt = Optimization(args, sampler, initialize_seed)
    opt.run()
    if args.device.type == 'cuda':
        stats = {'gpu': torch.cuda.get_device_name(0),
                 'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
                 'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20,
                 'torch_version': torch.__version__,
                 'cuda_version': torch.version.cuda}
        Path(args.anonymized_image_dir, 'gpu_stats.json').write_text(
            json.dumps(stats, indent=2), encoding='utf-8')

    if not args.skip_reid:
        from re_id import Re_Identification_Rate
        Re_Identification_Rate(args)
