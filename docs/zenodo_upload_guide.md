# M-SWIR-RGB v1.0.1 · Zenodo 草稿与同行评审

**当前状态**　数据包已在本地准备，尚未替换 Zenodo 草稿中的旧文件，也未公开发布。`10.5281/zenodo.24575028` 是本项目草稿的预留 DOI。首轮评审需要另行提供编辑和审稿人可用的下载入口。

**Status**　Version 1.0.1 is a local preparation. The Zenodo draft still needs its files and metadata updated. The DOI is reserved. No confidential review link is included here.

## 1　更新现有草稿 · Update the existing draft

在 [Zenodo](https://zenodo.org/) 登录作者账户，按预留 DOI 核对草稿。保留同一个记录，使用本地 `zenodo_upload_v1.0.1/` 目录中的整套文件替换旧版，避免混用新旧校验表。保存为草稿并核对实际显示的文件名、大小与版本。对应的[数据引文](../refs.bib#L605)使用原数据集题名。论文题名为 *Paired visible and five-band shortwave infrared image mosaics from ten outdoor sites*。

| 草稿字段 · Field | 内容 · Value |
| --- | --- |
| Resource type | Dataset |
| Title | M-SWIR-RGB: Scene-Level Paired RGB and Five-Band Short-Wave Infrared Dataset for Cross-Spectral Synthesis |
| Creators, in order | Du, Hu · Liu, Xiao · Du, Lili · Cui, Hu |
| Version | 1.0.1 |
| Licences | CC BY 4.0 for the data and MIT for the authors’ accompanying code |
| Related software and manuscript files | [Du-x25/datasets_article](https://github.com/Du-x25/datasets_article) |

### English description for Zenodo

M-SWIR-RGB contains co-registered visible and shortwave infrared (SWIR) mosaics from ten outdoor sites. Each site has one RGB mosaic and five single-band SWIR mosaics. A common-aperture system acquired 140 overlapping views. The dataset includes 840 selected source frames, 60 eight-bit TIFF mosaics, frame-to-mosaic transformations, acquisition metadata, usability and privacy masks, checksums and Python validation tools.

The five SWIR filters have nominal centre wavelengths of 1025, 1075, 1250, 1550 and 1650 nm and nominal bandwidths of 50 nm. Sequential exposures can introduce local motion. Pixel values are uncalibrated digital numbers. The data support registration, image fusion and cross-spectral image synthesis. The shared evaluation mask retains 88,861,466 pixels after excluding registered redactions and values outside the open interval (0, 250) in any channel. Five site-disjoint folds assign 5,893 overlapping windows by site.

Extract the archives into a single directory. The top-level README explains how to verify the files, inspect a paired image window, check coordinates, replay a mosaic and reproduce the alignment diagnostics. The C10 frames and mosaics were redacted separately, which can affect the replay. Version 1.0.1 corrects the C2 and C5 geometric support dimensions and the sampled frame coverage, documents mask values and adds explicit window and fold tables. The image content is unchanged from the earlier draft.

## 2　首轮评审 · Initial review

按 [Scientific Data 投稿指南](https://www.nature.com/sdata/publish/submission-guidelines)和[数据政策](https://www.nature.com/sdata/policies/data-policies)准备可用的审稿入口。

1. 为更新后的草稿生成只读共享链接，在未登录 Zenodo 的浏览器窗口中确认可查看记录、下载每个附件，且无需审稿人申请权限。
2. 将下载的压缩包解压到同一空目录。把顶层说明、许可和 `SHA256SUMS.txt` 放在该目录。有 `sha256sum` 的环境可运行 `sha256sum -c SHA256SUMS.txt`。按[复算说明](../scripts/portable_README.md)检查影像、掩膜和五折划分。对照 `metadata/validation/` 内的记录核对几何检查及拼接复算结果。
3. 在投稿系统中向编辑和审稿人提供只读链接。私链不得写入公开仓库、稿件 PDF、参考文献或本指南。预留 DOI 单独标明状态。

For initial review, provide a read-only link through the submission system. Test every download in a signed-out browser. Keep the link out of public files.

## 3　第二轮评审起 · From the second review round

在进入第二轮评审前公开数据和配套代码，按实际发布日期更新记录。用未登录的浏览器打开 [Zenodo DOI 解析地址](https://doi.org/10.5281/zenodo.24575028)，核对题名、版本、许可及下载。随后将稿件、投稿系统和[项目首页](../README.md)的草稿说明更新为已核实的公开地址，并按最终记录核对参考文献。

Make the data and accompanying code publicly accessible before a second round of review. Verify the DOI and file access, then update the manuscript, submission record and repository with the confirmed public citation.
