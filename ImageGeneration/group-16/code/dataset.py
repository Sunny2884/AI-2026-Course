import os
from PIL import Image
from torch.utils.data import Dataset


IMG_EXTENSIONS = [
    '.jpg', '.JPG', '.jpeg', '.JPEG',
    '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP', '.tiff'
]


def is_image_file(filename):
    return any(filename.endswith(extension) for extension in IMG_EXTENSIONS)


def make_dataset(directory):
    images = []
    assert os.path.isdir(directory), '%s is not a valid directory' % directory
    for root, _, fnames in sorted(os.walk(directory)):
        for fname in fnames:
            if is_image_file(fname):
                path = os.path.join(root, fname)
                images.append((os.path.splitext(fname)[0], path))
    return images


class ImageDataset(Dataset):
    def __init__(self, source_dir, target_path, transform=None):
        self.source_dir = sorted(make_dataset(source_dir))
        self.target_path = target_path
        self.transform = transform

    def __len__(self):
        return len(self.source_dir)

    def _resolve_target(self, image_name):
        if not os.path.isdir(self.target_path):
            return self.target_path
        for extension in IMG_EXTENSIONS:
            candidate = os.path.join(self.target_path, image_name + extension)
            if os.path.isfile(candidate):
                return candidate
        raise FileNotFoundError(
            f'No matching target image for {image_name} in {self.target_path}')

    def __getitem__(self, index):
        image_name, source_path = self.source_dir[index]
        image = Image.open(source_path).convert('RGB')
        target_image = Image.open(
            self._resolve_target(image_name)).convert('RGB')

        if self.transform:
            image = self.transform(image)
            target_image = self.transform(target_image)

        return image_name, image, target_image
