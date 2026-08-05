import argparse
import os
import time

import torch
import util


class BaseOptions:
    def __init__(self):
        self.initialized = False

    def initialize(self, parser):
        # ==================================================
        # Basic settings
        # ==================================================
        parser.add_argument(
            "--mode",
            default="binary",
        )

        parser.add_argument(
            "--arch",
            type=str,
            default="res50",
            help="architecture for binary classification",
        )

        # ==================================================
        # 原有随机数据增强参数
        # ==================================================
        parser.add_argument(
            "--rz_interp",
            default="bilinear",
        )

        parser.add_argument(
            "--blur_prob",
            type=float,
            default=0.0,
            help="probability of random Gaussian blur",
        )

        parser.add_argument(
            "--blur_sig",
            default="0.5",
            help="sigma of random Gaussian blur",
        )

        parser.add_argument(
            "--jpg_prob",
            type=float,
            default=0.0,
            help="probability of random JPEG compression",
        )

        parser.add_argument(
            "--jpg_method",
            default="cv2",
            help="JPEG implementation: cv2 or pil",
        )

        parser.add_argument(
            "--jpg_qual",
            default="75",
            help="JPEG quality",
        )

        # ==================================================
        # 确定性鲁棒性测试参数
        #
        # 仅保留：
        #   1. Gaussian Blur
        #   2. Resize
        #   3. Random Cropping
        #
        # Clean 设置：
        #   blur_val        = 0.0
        #   resize_val      = 1.0
        #   random_crop_val = 1.0
        # ==================================================
        parser.add_argument(
            "--blur_val",
            type=float,
            default=0.0,
            help=(
                "Gaussian blur radius. "
                "0 is clean."
            ),
        )

        parser.add_argument(
            "--resize_val",
            type=float,
            default=1.0,
            help=(
                "Resize scale followed by restoration. "
                "Values below 1 downsample first; "
                "values above 1 upsample first; "
                "1 is clean."
            ),
        )

        parser.add_argument(
            "--random_crop_val",
            type=float,
            default=1.0,
            help=(
                "Random crop retain ratio for both width and height, "
                "followed by Bicubic restoration; 1 is clean."
            ),
        )

        parser.add_argument(
            "--random_crop_seed",
            type=int,
            default=100,
            help=(
                "Fixed seed for deterministic random cropping. "
                "Crop position is determined by seed, image path, "
                "and random_crop_val."
            ),
        )

        # ==================================================
        # Dataset settings
        # ==================================================
        parser.add_argument(
            "--dataroot",
            default="/data/DeepfakeDatasets/AIGCdata/aigc/",
            help="path to images",
        )

        parser.add_argument(
            "--classes",
            default="",
            help="image classes",
        )

        parser.add_argument(
            "--class_bal",
            action="store_true",
        )

        parser.add_argument(
            "--batch_size",
            type=int,
            default=64,
            help="input batch size",
        )

        # 保留 FalconNet 原有输入预处理设置
        parser.add_argument(
            "--loadSize",
            type=int,
            default=256,
            help="scale images to this size",
        )

        parser.add_argument(
            "--cropSize",
            type=int,
            default=224,
            help="then crop to this size",
        )

        parser.add_argument(
            "--gpu_ids",
            type=str,
            default="0",
            help=(
                "GPU ids: e.g. 0, 0,1,2, or -1 for CPU"
            ),
        )

        parser.add_argument(
            "--name",
            type=str,
            default="experiment_name",
            help="name of the experiment",
        )

        parser.add_argument(
            "--epoch",
            type=str,
            default="latest",
            help="which epoch to load",
        )

        parser.add_argument(
            "--num_threads",
            default=8,
            type=int,
            help="number of data loading threads",
        )

        parser.add_argument(
            "--checkpoints_dir",
            type=str,
            default="./checkpoints",
            help="models are saved here",
        )

        parser.add_argument(
            "--serial_batches",
            action="store_true",
            help="load images in deterministic order",
        )

        parser.add_argument(
            "--resize_or_crop",
            type=str,
            default="scale_and_crop",
            help="image resize and crop mode",
        )

        parser.add_argument(
            "--no_flip",
            action="store_true",
            help="disable random horizontal flipping",
        )

        parser.add_argument(
            "--init_type",
            type=str,
            default="normal",
            help="network initialization type",
        )

        parser.add_argument(
            "--init_gain",
            type=float,
            default=0.02,
            help="initialization scaling factor",
        )

        parser.add_argument(
            "--suffix",
            default="",
            type=str,
            help="customized experiment suffix",
        )

        parser.add_argument(
            "--delr_freq",
            type=int,
            default=20,
            help="frequency of changing learning rate",
        )

        self.initialized = True

        return parser

    def gather_options(self):
        if not self.initialized:
            parser = argparse.ArgumentParser(
                formatter_class=(
                    argparse.ArgumentDefaultsHelpFormatter
                )
            )

            parser = self.initialize(parser)

        opt, _ = parser.parse_known_args()

        self.parser = parser

        return opt

    def print_options(self, opt):
        message = ""

        message += (
            "----------------- Options ---------------\n"
        )

        for key, value in sorted(
            vars(opt).items()
        ):
            comment = ""

            default = self.parser.get_default(
                key
            )

            if value != default:
                comment = (
                    f"\t[default: {default}]"
                )

            message += (
                f"{str(key):>25}: "
                f"{str(value):<30}"
                f"{comment}\n"
            )

        message += (
            "----------------- End -------------------"
        )

        print(message)

        expr_dir = os.path.join(
            opt.checkpoints_dir,
            opt.name,
        )

        util.mkdirs(expr_dir)

        file_name = os.path.join(
            expr_dir,
            "opt.txt",
        )

        with open(
            file_name,
            "wt",
            encoding="utf-8",
        ) as opt_file:
            opt_file.write(message)
            opt_file.write("\n")

    def parse(self, print_options=True):
        opt = self.gather_options()

        opt.isTrain = self.isTrain

        opt.name = (
            opt.name
            + time.strftime(
                "%Y_%m_%d_%H_%M_%S",
                time.localtime(),
            )
        )

        if opt.suffix:
            suffix = (
                "_"
                + opt.suffix.format(
                    **vars(opt)
                )
            )

            opt.name = opt.name + suffix

        if print_options:
            self.print_options(opt)

        # ==================================================
        # GPU IDs
        # ==================================================
        str_ids = opt.gpu_ids.split(",")

        opt.gpu_ids = []

        for str_id in str_ids:
            gpu_id = int(str_id)

            if gpu_id >= 0:
                opt.gpu_ids.append(
                    gpu_id
                )

        if len(opt.gpu_ids) > 0:
            torch.cuda.set_device(
                opt.gpu_ids[0]
            )

        # ==================================================
        # Parse list arguments
        # ==================================================
        opt.classes = opt.classes.split(",")

        opt.rz_interp = [
            value.strip()
            for value in opt.rz_interp.split(",")
            if value.strip()
        ]

        opt.blur_sig = [
            float(value)
            for value in opt.blur_sig.split(",")
            if value.strip()
        ]

        opt.jpg_method = [
            value.strip()
            for value in opt.jpg_method.split(",")
            if value.strip()
        ]

        opt.jpg_qual = [
            int(value)
            for value in opt.jpg_qual.split(",")
            if value.strip()
        ]

        if len(opt.jpg_qual) == 2:
            opt.jpg_qual = list(
                range(
                    opt.jpg_qual[0],
                    opt.jpg_qual[1] + 1,
                )
            )

        elif len(opt.jpg_qual) > 2:
            raise ValueError(
                "Should not have more than two "
                "values for --jpg_qual."
            )

        self.opt = opt
         
        return self.opt