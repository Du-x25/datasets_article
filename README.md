# M-SWIR-RGB

**Paired visible and five-band shortwave infrared image mosaics from ten outdoor sites**

[English manuscript](output/pdf/main_en_latest.pdf) · [Supplementary information](output/pdf/supplementary_en_latest.pdf) · [中文主文](output/pdf/main_zh_latest.pdf) · [中文补充材料](output/pdf/supplementary_zh_latest.pdf)

M-SWIR-RGB pairs an RGB mosaic with five shortwave infrared (SWIR) mosaics at each of ten outdoor sites. It supports image registration, fusion and SWIR-to-RGB synthesis. Each selected frame has a recorded transformation to the final mosaic. For tests on unseen locations, the five folds assign entire sites to training, validation or testing.

每个地点都有一幅可见光拼接图和五幅短波红外拼接图。研究者可以从源帧追溯到成图，在同一片有效区域比较波段，也可以按地点划分训练、验证和测试集，检验方法在新地点的表现。

**Availability · 数据状态**　Version **1.0.1** is prepared locally. Zenodo DOI `10.5281/zenodo.24575028` is reserved. The updated files have not been uploaded or made public. [This repository](https://github.com/Du-x25/datasets_article) contains the [English](main_en.tex) and [Chinese](main_zh.tex) sources, figures, [validation tables](figures/source_data/descriptor/) and scripts. 本仓库不含完整影像。新版数据包尚待替换 Zenodo 草稿中的文件，预留 DOI 目前不能用于公开下载。

![Matching RGB and SWIR crops at sites C1 to C10](figures/descriptor/en/sites.png)

*Corresponding crops, adjusted for display. The wavelengths are nominal filter centres. 每行是同一地点的对应区域，显示拉伸仅用于预览。*

## Data and scope · 数据与适用范围

| Quantity | Coverage |
| --- | --- |
| Acquisition · 采集 | 10 sites, 140 overlapping views, 840 selected frames (140 RGB + 700 SWIR) |
| Mosaics · 成图 | 60 TIFFs, 8-bit RGB and single-band SWIR, 88,861,466 jointly usable pixels |
| Sampling · 采样 | 5,893 overlapping 256 × 256 windows, 128-pixel stride, final legal start included |
| Site splits · 地点划分 | 5 folds, each with 6 training, 2 validation and 2 test sites |

SWIR bands were acquired sequentially. Motion can cause local misalignment. The images contain uncalibrated digital numbers. 五波段为分时曝光，运动区域可能错位。像素值未经辐射定标，不宜直接解释为地物反射率。相邻窗口有重叠，独立地点数为十个。

The [earlier study](https://doi.org/10.1364/AO.590489) used the same imaging platform. In a [comparison with a seven-scene archive](figures/source_data/bench_20261124/archive_rgb_correspondence.json), 67 of 70 sampled RGB crops matched content in C1–C7. The matches establish spatial overlap. They cannot identify the original exposures. 与七场景旧归档相比，本数据集新增 C8–C10，并为十个地点统一提供成图、选中源帧、变换矩阵、掩膜与评价划分。

## Alignment checks · 配准检查

The [gradient phase-correlation audit](figures/source_data/descriptor/portable_geometry_summary.csv) covers all 15 modality pairs on 432 tiles. With a maximum shift of 16 pixels and gradient correlation ≥ 0.25, **1,076 of 2,160 RGB–SWIR checks (49.8%)** passed both criteria. Their median displacement was **2.37** mosaic pixels and their 95th percentile was **7.97** pixels.

上述位移统计只涵盖通过筛选的图块与波段组合。[分地点结果](figures/descriptor/zh/geometry.png)显示各地点可判定比例不同。[已知位移测试](figures/source_data/descriptor/portable_shift_summary.csv)中，施加位移前后均可判定的 1,036 组里，1,006 组测得的位移变化与预设变化相差不超过 1 像素。这项测试检验算法能否识别新增位移，无法确定绝对配准精度。

## Reproduce the checks · 复算

Extract the three v1.0.1 archives into one directory and run the following commands **from the extracted dataset root** with Python 3.11 or 3.12. 在解压后的数据根目录运行，确认当前目录含 `data/`、`metadata/`、`support/`、`usability_masks/` 和 `benchmarks/`。

```sh
python -m pip install -r benchmarks/scripts/portable_requirements.txt
python benchmarks/scripts/portable_validate.py --root . --out ../mswir_validation
python benchmarks/scripts/map_frame.py --check
```

For the manuscript build and the figure scripts, see the [reproduction instructions](docs/usage.md). See the [validation guide](scripts/portable_README.md) for a paired C1 example. To replay a single mosaic, install `benchmarks/mosaicking/requirements.txt` and run `python benchmarks/mosaicking/replay_mosaic.py C3 B1`. The C10 source frames and mosaics were redacted separately, so a replay can differ from the distributed TIFF.

`support/windows.csv` 给出窗口坐标，按地点与 `support/folds.csv` 关联。以 C1 为例，`usability_masks/C1/joint.png` 中 255 表示保留，`redaction.png` 中 255 表示排除。复算输出写入相邻目录 `mswir_validation/`。源帧到成图的坐标变换见数据包内的 `metadata/frame_transforms.csv`。

## Dataset citation · 数据引用

Hu Du, Xiao Liu, Lili Du and Hu Cui. *M-SWIR-RGB: Scene-Level Paired RGB and Five-Band Short-Wave Infrared Dataset for Cross-Spectral Synthesis*. Zenodo, version 1.0.1. [Bibliographic entry](refs.bib#L605) · [Zenodo preparation notes](docs/zenodo_upload_guide.md)

Data · 数据许可 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)　|　Authors’ accompanying code · 作者配套代码 [MIT](https://opensource.org/license/mit/)
