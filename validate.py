import torch
import numpy as np
from networks.resnet import resnet50
from sklearn.metrics import average_precision_score, accuracy_score
from options.test_options import TestOptions
from data import create_dataloader


def validate(model, opt):
    data_loader = create_dataloader(opt)

    with torch.no_grad():
        y_true, y_pred = [], []
        for img, label in data_loader:
            in_tens = img.cuda()
            output = model(in_tens)
            
            # 处理不同输出格式的模型
            if output.dim() == 2:
                # 如果是二分类输出 (batch_size, 2)，取第二个类别的概率
                if output.shape[1] == 2:
                    # 使用softmax获取概率，然后取fake类别的概率
                    prob = torch.softmax(output, dim=1)[:, 1]
                elif output.shape[1] == 1:
                    # 如果是单输出 (batch_size, 1)，使用sigmoid
                    prob = output.sigmoid().squeeze(-1)
                else:
                    raise ValueError(f"Unexpected output shape: {output.shape}")
            else:
                # 如果是1维输出 (batch_size,)，直接使用sigmoid
                prob = output.sigmoid()
            
            y_pred.extend(prob.cpu().tolist())
            y_true.extend(label.flatten().tolist())

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    
    # 确保y_true和y_pred长度相同
    min_len = min(len(y_true), len(y_pred))
    y_true = y_true[:min_len]
    y_pred = y_pred[:min_len]
    
    # 处理y_true中的值，确保是0和1
    y_true = np.where(y_true > 0, 1, 0).astype(int)
    
    r_acc = accuracy_score(y_true[y_true==0], y_pred[y_true==0] > 0.5)
    f_acc = accuracy_score(y_true[y_true==1], y_pred[y_true==1] > 0.5)
    acc = accuracy_score(y_true, y_pred > 0.5)
    ap = average_precision_score(y_true, y_pred)
    return acc, ap, r_acc, f_acc, y_true, y_pred


if __name__ == '__main__':
    opt = TestOptions().parse(print_options=False)
    model = resnet50(num_classes=1)
    state_dict = torch.load(opt.model_path, map_location='cpu')
    model.load_state_dict(state_dict['model'])
    model.cuda()
    model.eval()

    acc, avg_precision, r_acc, f_acc, y_true, y_pred = validate(model, opt)

    print("accuracy:", acc)
    print("average precision:", avg_precision)

    print("accuracy of real images:", r_acc)
    print("accuracy of fake images:", f_acc)
