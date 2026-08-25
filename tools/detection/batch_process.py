import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

from constellid.detection.detector import PointDetector


class ImageProcessor:
    def __init__(
        self,
        input_dir: str,
        output_dir: str,
        *,
        model_path: str,
        device: str,
    ):
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.detector = PointDetector(model_path, device=device)
        self.file_list = self._collect_image_files()
        self._prepare_output_dir()

    def _collect_image_files(self) -> list[str]:
        """收集所有待处理的图像文件路径"""
        valid_extensions = (".jpg", ".jpeg", ".png", ".bmp")
        return [
            os.path.join(root, file)
            for root, _, files in os.walk(self.input_dir)
            for file in files
            if file.lower().endswith(valid_extensions)
        ]

    def _prepare_output_dir(self):
        """预先创建所有可能的输出目录结构"""
        for img_path in self.file_list:
            rel_path = os.path.relpath(os.path.dirname(img_path), self.input_dir)
            save_dir = os.path.join(self.output_dir, rel_path)
            os.makedirs(save_dir, exist_ok=True)

    def _process_single_image(self, img_path: str) -> tuple[bool, int]:
        """处理单个图像的核心逻辑"""
        try:
            # 检测处理
            bboxes = self.detector.detect(img_path)
            centers = self.detector.bbox_to_points(bboxes)

            # 修改条件判断方式
            if centers is None or centers.size == 0:  # 使用size属性代替len检查
                return False, 0

            # 保存点集文件
            self._save_points(img_path, centers)

            # 生成并保存可视化结果
            self._save_visualization(img_path, centers)

            return True, centers.shape[0]  # 使用shape属性获取点数更可靠
        except Exception as e:
            print(f"处理文件 {img_path} 时出错: {str(e)}")
            return False, 0

    def _save_points(self, img_path: str, centers: np.ndarray):
        """保存点集坐标文件"""
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        rel_path = os.path.relpath(os.path.dirname(img_path), self.input_dir)
        save_dir = os.path.join(self.output_dir, rel_path)
        np.savetxt(
            os.path.join(save_dir, f"{base_name}_points.txt"),
            centers,
            fmt="%.2f",
            header="x y",
            comments="",
        )

    def _save_visualization(self, img_path: str, centers: np.ndarray):
        """生成并保存可视化结果图"""
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        rel_path = os.path.relpath(os.path.dirname(img_path), self.input_dir)
        save_dir = os.path.join(self.output_dir, rel_path)

        with Image.open(img_path).convert("RGB") as img:
            draw = ImageDraw.Draw(img)
            # 根据图片大小动态确定点的大小
            w, h = img.size
            point_radius = max(3, int(min(w, h) * 0.005))  # 最小3像素，按短边0.5%计算
            for x, y in centers:
                draw.ellipse(
                    [(x - point_radius, y - point_radius), (x + point_radius, y + point_radius)],
                    fill="red",
                    outline="#CC0000",
                )
            img.save(
                os.path.join(save_dir, f"{base_name}_result.jpg"), "JPEG", optimize=True, quality=50
            )

    def process(self, workers: int = 4):
        """多线程处理所有图像"""
        success_count = 0
        total_points = 0
        exception_count = 0

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(self._process_single_image, path): path for path in self.file_list
            }

            with tqdm(total=len(futures), desc="处理进度", unit="img") as pbar:
                for future in as_completed(futures):
                    try:
                        success, points = future.result()
                        if success:
                            success_count += 1
                            total_points += points
                    except Exception as e:
                        exception_count += 1
                        path = futures[future]
                        print(f"任务处理异常 {path}: {str(e)}")
                    finally:
                        pbar.update(1)
                        pbar.set_postfix(
                            {
                                "成功率": f"{success_count / (pbar.n):.1%}",
                                "总点数": total_points,
                                "异常数": exception_count,
                            }
                        )

        print(f"\n处理完成: 成功 {success_count}/{len(self.file_list)}")
        print(f"总检测点数: {total_points}")
        print(f"异常文件数: {exception_count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="高性能图像处理脚本")
    parser.add_argument("--input_dir", required=True, help="输入目录路径")
    parser.add_argument("--output_dir", required=True, help="输出目录路径")
    parser.add_argument("--workers", type=int, default=4, help="并行工作线程数 (默认: 4)")
    parser.add_argument(
        "--model",
        default=".local/models/point_detector/end2end.onnx",
        help="detector ONNX path",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()

    processor = ImageProcessor(
        args.input_dir,
        args.output_dir,
        model_path=args.model,
        device=args.device,
    )
    processor.process(workers=args.workers)

    # Example: python -m tools.detection.batch_process --input_dir IMAGES --output_dir POINTS
