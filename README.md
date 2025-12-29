【煤矿安全帽检测数据集】 7242张 1类![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/534ecbfb3f674caf9cbd1dc619b8ce78.png)

names: ['Mine_Safety_Helmet ']
名称：：['煤矿安全帽']
共7242张，8:1:1比例划分，（train：5793张，val：724张，test：725张标注文件为YOLO适用的txt格式或xml格式。可以直接用于模型训练。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/119be323f0044f20916d37a0afa141c2.png)

研究意义:
该数据集共包含7242张带有安全帽标注的图像，经过8:1:1比例划分，适用于训练、验证和测试，标注格式兼容YOLO和XML。这种标注数据的标准化便于直接用于模型训练，并为矿井智能安全系统的开发提供了重要的数据基础。通过利用深度学习和计算机视觉技术，煤矿可以在无人值守的情况下监测矿工的安全帽佩戴情况，及时发现并提醒不规范的佩戴行为，从而提高安全生产水平并有效降低矿井事故率。这项研究也为煤矿智能化、无人化安全监控提供了宝贵的应用场景和数据支持。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d2b44b01b52f40baa06d998f1a8c18d5.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/06715bdf0cec4ec399f9926fbd6ab95a.png)
煤矿安全帽检测数据集旨在通过深度学习和计算机视觉技术，提高煤矿矿工的安全帽佩戴监测能力。该数据集包含7242张带有安全帽标注的图像，经过8:1:1的比例划分，适用于训练、验证和测试。标注格式兼容YOLO和XML，便于直接用于模型训练。这种标准化的标注数据为矿井智能安全系统的开发提供了重要的数据基础。

研究意义
提高安全生产水平：通过实时监测矿工的安全帽佩戴情况，及时发现并提醒不规范的佩戴行为，减少安全事故的发生。
无人值守监测：利用深度学习和计算机视觉技术，实现矿井的无人值守安全监控，降低人力成本。
智能化管理：为煤矿智能化、无人化安全监控提供应用场景和数据支持，推动煤矿行业的科技进步。
数据集结构
深色版本
mine_safety_helmet_dataset/
├── images/
│   ├── train/
│   │   ├── 000001.jpg
│   │   ├── 000002.jpg
│   │   └── ...
│   ├── val/
│   │   ├── 000001.jpg
│   │   ├── 000002.jpg
│   │   └── ...
│   ├── test/
│   │   ├── 000001.jpg
│   │   ├── 000002.jpg
│   │   └── ...
├── labels/
│   ├── train/
│   │   ├── 000001.txt
│   │   ├── 000002.txt
│   │   └── ...
│   ├── val/
│   │   ├── 000001.txt
│   │   ├── 000002.txt
│   │   └── ...
│   ├── test/
│   │   ├── 000001.txt
│   │   ├── 000002.txt
│   │   └── ...
├── classes.txt
├── README.txt
├── models/
│   └── yolov5/
├── src/
│   ├── train_yolov5.py
│   ├── predict_yolov5.py
│   ├── utils.py
│   ├── dataset.py
├── weights/
│   └── best_model.pt
├── requirements.txt
└── README.md
数据说明
数据集规模：共包含7242张图像，其中：
训练集：5793张
验证集：724张
测试集：725张
图像格式：JPG
标注格式：YOLO格式（txt）或XML格式
类别：1类（煤矿安全帽）
1. 安装依赖
首先，确保你已经安装了必要的库。创建一个requirements.txt文件，内容如下：

深色版本
torch
torchvision
numpy
pandas
matplotlib
tqdm
pyyaml
opencv-python
yolov5
然后，使用以下命令安装依赖：

bash
深色版本
pip install -r requirements.txt
2. 数据集准备
确保你的数据集已经按照以下结构组织：

深色版本
mine_safety_helmet_dataset/
├── images/
│   ├── train/
│   │   ├── 000001.jpg
│   │   ├── 000002.jpg
│   │   └── ...
│   ├── val/
│   │   ├── 000001.jpg
│   │   ├── 000002.jpg
│   │   └── ...
│   ├── test/
│   │   ├── 000001.jpg
│   │   ├── 000002.jpg
│   │   └── ...
├── labels/
│   ├── train/
│   │   ├── 000001.txt
│   │   ├── 000002.txt
│   │   └── ...
│   ├── val/
│   │   ├── 000001.txt
│   │   ├── 000002.txt
│   │   └── ...
│   ├── test/
│   │   ├── 000001.txt
│   │   ├── 000002.txt
│   │   └── ...
├── classes.txt
├── README.txt
3. 数据集类
创建一个数据集类，用于加载和预处理数据。

3.1 src/dataset.py
python
深色版本
import os
import cv2
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import numpy as np

class MineSafetyHelmetDataset(Dataset):
    def __init__(self, image_dir, label_dir, transform=None):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.transform = transform
        self.image_files = os.listdir(image_dir)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, index):
        image_file = self.image_files[index]
        image_path = os.path.join(self.image_dir, image_file)
        label_path = os.path.join(self.label_dir, image_file.replace('.jpg', '.txt'))

        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        with open(label_path, 'r') as f:
            labels = f.readlines()
            boxes = []
            for label in labels:
                class_id, x_center, y_center, width, height = map(float, label.split())
                x_min = int((x_center - width / 2) * image.shape[1])
                y_min = int((y_center - height / 2) * image.shape[0])
                x_max = int((x_center + width / 2) * image.shape[1])
                y_max = int((y_center + height / 2) * image.shape[0])
                boxes.append([x_min, y_min, x_max, y_max, class_id])

        if self.transform:
            transformed = self.transform(image=image, bboxes=boxes)
            image = transformed['image']
            boxes = transformed['bboxes']

        return image, boxes

def get_data_loaders(image_dir, label_dir, batch_size=16, num_workers=4):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = MineSafetyHelmetDataset(os.path.join(image_dir, 'train'), os.path.join(label_dir, 'train'), transform=transform)
    valid_dataset = MineSafetyHelmetDataset(os.path.join(image_dir, 'val'), os.path.join(label_dir, 'val'), transform=transform)
    test_dataset = MineSafetyHelmetDataset(os.path.join(image_dir, 'test'), os.path.join(label_dir, 'test'), transform=transform)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=lambda x: tuple(zip(*x)))
    valid_loader = torch.utils.data.DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=lambda x: tuple(zip(*x)))
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=lambda x: tuple(zip(*x)))

    return train_loader, valid_loader, test_loader
4. YOLOv5训练代码
4.1 src/train_yolov5.py
python
深色版本
import torch
from yolov5.models.experimental import attempt_load
from yolov5.utils.datasets import LoadImagesAndLabels
from yolov5.utils.general import check_img_size, non_max_suppression, scale_coords, xyxy2xywh
from yolov5.utils.torch_utils import select_device, time_synchronized
from yolov5.utils.loss import ComputeLoss
from yolov5.models.yolo import Model
from yolov5.utils.plots import plot_images
from yolov5.utils.metrics import fitness
from yolov5.utils.augmentations import Albumentations, augment_hsv, random_perspective, copy_paste
import yaml
import os
import numpy as np
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

def train_yolov5(data_dir, epochs=100, batch_size=16, img_size=640, device='cuda'):
    device = select_device(device)
    model = Model('yolov5s.yaml').to(device)
    model.hyp = model.hyp.copy()  # update model hyps
    model.nc = 1  # number of classes
    model.names = ['Mine_Safety_Helmet']

    train_loader, valid_loader, _ = get_data_loaders(os.path.join(data_dir, 'images'), os.path.join(data_dir, 'labels'), batch_size=batch_size)

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    compute_loss = ComputeLoss(model)

    writer = SummaryWriter()

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for images, targets in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}"):
            images = torch.stack(images).to(device)
            targets = [torch.tensor(t, dtype=torch.float32).to(device) for t in targets]

            optimizer.zero_grad()
            pred = model(images)
            loss, loss_items = compute_loss(pred, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        train_loss = running_loss / len(train_loader)
        writer.add_scalar('Training Loss', train_loss, epoch)

        model.eval()
        running_valid_loss = 0.0

        with torch.no_grad():
            for images, targets in valid_loader:
                images = torch.stack(images).to(device)
                targets = [torch.tensor(t, dtype=torch.float32).to(device) for t in targets]

                pred = model(images)
                loss, loss_items = compute_loss(pred, targets)
                running_valid_loss += loss.item()

        valid_loss = running_valid_loss / len(valid_loader)
        writer.add_scalar('Validation Loss', valid_loss, epoch)

        print(f"Epoch {epoch + 1}/{epochs}, Train Loss: {train_loss:.4f}, Valid Loss: {valid_loss:.4f}")

    torch.save(model.state_dict(), "weights/best_model.pt")
    writer.close()

if __name__ == "__main__":
    data_dir = "mine_safety_helmet_dataset"
    train_yolov5(data_dir)
5. 模型评估
训练完成后，可以通过测试集来评估模型的性能。示例如下：

5.1 src/predict_yolov5.py
python
深色版本
import torch
import matplotlib.pyplot as plt
from yolov5.models.experimental import attempt_load
from yolov5.utils.datasets import LoadImages
from yolov5.utils.general import check_img_size, non_max_suppression, scale_coords, xyxy2xywh
from yolov5.utils.torch_utils import select_device
from yolov5.utils.plots import Annotator
import os

def predict_and_plot_yolov5(image_dir, model_path, num_samples=5):
    device = select_device('cuda' if torch.cuda.is_available() else 'cpu')
    model = attempt_load(model_path, map_location=device)
    model.eval()

    dataset = LoadImages(image_dir, img_size=640, stride=32)

    fig, axes = plt.subplots(num_samples, 2, figsize=(10, 5 * num_samples))
    with torch.no_grad():
        for i, (path, img, im0s, _) in enumerate(dataset):
            if i >= num_samples:
                break

            img = torch.from_numpy(img).to(device)
            img = img.float()  # uint8 to fp16/32
            img /= 255.0  # 0 - 255 to 0.0 - 1.0
            if img.ndimension() == 3:
                img = img.unsqueeze(0)

            pred = model(img)[0]
            pred = non_max_suppression(pred, 0.25, 0.45)

            for i, det in enumerate(pred):  # detections per image
                annotator = Annotator(im0s, line_width=3, example=str(model.names))
                if len(det):
                    det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0s.shape).round()
                    for *xyxy, conf, cls in reversed(det):
                        c = int(cls)  # integer class
                        label = f'{model.names[c]} {conf:.2f}'
                        annotator.box_label(xyxy, label, color=colors(c, True))

                im0 = annotator.result()

                ax = axes[i] if num_samples > 1 else axes
                ax[0].imshow(im0s)
                ax[0].set_title("Input Image")
                ax[0].axis('off')

                ax[1].imshow(im0)
                ax[1].set_title("Predicted Bounding Boxes")
                ax[1].axis('off')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    image_dir = "mine_safety_helmet_dataset/images/test"
    model_path = "weights/best_model.pt"
    predict_and_plot_yolov5(image_dir, model_path)
6. 运行项目
确保你的数据集已经放在相应的文件夹中。
在项目根目录下运行以下命令启动训练：
bash
深色版本
python src/train_yolov5.py
训练完成后，运行以下命令进行评估和可视化：
bash
深色版本
python src/predict_yolov5.py
7. 功能说明
数据集类：MineSafetyHelmetDataset类用于加载和预处理数据。
数据加载器：get_data_loaders函数用于创建训练、验证和测试数据加载器。
YOLOv5训练：train_yolov5.py脚本用于训练YOLOv5模型。
YOLOv5评估：predict_yolov5.py脚本用于评估YOLOv5模型性能，并可视化输入图像和预测结果。
