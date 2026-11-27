# Third-party source and research attribution

## Ultralytics

`vendor/ultralytics` is a reduced local snapshot reporting version 8.4.26 of the Ultralytics project, including the research project's modifications. The upstream source identifies its license as AGPL-3.0. The original license is retained in `LICENSE` and `vendor/LICENSE`; upstream source notices and `vendor/README.md` are preserved.

Upstream project: https://github.com/ultralytics/ultralytics

This is not an unmodified upstream distribution. Relevant changes include custom module registration, the local `new_bbox_iou.py` loss extension, and the WDR model components. No historical git commit identifier was available in the copied experiment folder; source hashes are supplied instead of inventing a commit.

## Research foundations

- Finder et al., *Wavelet Convolutions for Large Receptive Fields*, ECCV 2024. The local Haar module adapts the spatial/wavelet processing idea; it is not presented as the authors' unmodified official WTConv package.
- Wei et al., *DWRSeg: Rethinking Efficient Acquisition of Multi-scale Contextual Information for Real-time Semantic Segmentation*, arXiv:2212.01173. The local C2f_DWR integrates adapted dilation-wise residual processing within C2f.
- Ding et al., *RepVGG: Making VGG-style ConvNets Great Again*, CVPR 2021. RepDetectReg uses the RepConv implementation supplied by the bundled Ultralytics source.
- Wang et al., *ECA-Net: Efficient Channel Attention for Deep Convolutional Neural Networks*, CVPR 2020; Hu et al., *Squeeze-and-Excitation Networks*, CVPR 2018; Woo et al., *CBAM: Convolutional Block Attention Module*, ECCV 2018. The ablation wrappers are local output-attention implementations.

The data and the official pretrained initialization weights are not redistributed by this source package. Obtain them under their providers' terms. Keep upstream copyright/license notices when distributing or modifying this code. No claim is made that all components originate with the manuscript authors.
