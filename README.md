<h1 align="center">OIRC-Fuse</h1>
<p align="center"><strong>Output-Independent Relative Source Contribution Learning for Temporally Consistent Infrared and Visible Video Fusion</strong></p>
<p align="center">Xiaosong Li<sup>1</sup> · Chusheng Fang<sup>1</sup> · Xilai Li<sup>1,2</sup> · Yang Liu<sup>1</sup> · Yilin Jiang<sup>2</sup> · Haishu Tan<sup>1</sup> · Hongbin Wang<sup>3</sup></p>
<p align="center"><sup>1</sup> School of Physics and Optoelectronic Engineering, Foshan University &nbsp;·&nbsp; <sup>2</sup> The Hong Kong University of Science and Technology (Guangzhou) &nbsp;·&nbsp; <sup>3</sup> Faculty of Information Engineering and Automation, Kunming University of Science and Technology</p>
<p align="center"><strong>🏛️ AAAI 2027</strong> &nbsp;·&nbsp; <a href="#video-comparisons">🎬 Videos</a> &nbsp;·&nbsp; <a href="#method">🧩 Method</a> &nbsp;·&nbsp; <a href="weights/">💎 Weights</a> &nbsp;·&nbsp; <a href="#quick-start">🚀 Run</a></p>

## 🧭 Overview

> How much should infrared and visible frames each contribute when a scene changes? OIRC-Fuse uses structural clarity and temporal predictability in the input videos to learn a local weight for each source. These weights guide how the model combines pixels and features across frames.

### 💡 Contributions

| Contribution | What the paper shows |
| :--- | :--- |
| 🔍 Output-derived supervision | In a two-source scalar mixture, a normalized inverse-distance target exactly recovers the mixing weight that produced the output. |
| ⚖️ Input-derived contribution learning | Evidence from the inputs supervises three scales of relative source weights. These weights govern the pixel blend and every source-feature aggregation path. |
| 🎞️ Temporal modeling and reconstruction | The model tracks changes in source weights and weighted features separately, then bounds corrections to the source-weighted base. |

## Video comparisons

Each dataset shows six panels in three rows. The first panel pairs visible (upper left) and infrared (lower right) along the diagonal. The two circles in each row magnify the tracked regions in the adjacent frames. Click any preview to view the eight-second animation at full size.

<table width="100%">
<tr><th width="33%">M3SVD</th><th width="33%">HDO</th><th width="33%">VTMOT</th></tr>
<tr>
<td align="center" width="33%"><a href="assets/previews/m3svd.webp"><img src="assets/previews/m3svd.webp" width="100%" alt="M3SVD: scooter footboard, with synchronized circular close-ups"></a></td>
<td align="center" width="33%"><a href="assets/previews/hdo.webp"><img src="assets/previews/hdo.webp" width="100%" alt="HDO: rear lights, with synchronized circular close-ups"></a></td>
<td align="center" width="33%"><a href="assets/previews/vtmot.webp"><img src="assets/previews/vtmot.webp" width="100%" alt="VTMOT: helmet reflections, with synchronized circular close-ups"></a></td>
</tr>
<tr><td align="center">Scooter footboard</td><td align="center">Rear lights</td><td align="center">Helmet reflections</td></tr>
</table>

## Method

<table width="100%">
<tr><th width="46.89%">Graphical abstract</th><th width="53.11%">Model architecture</th></tr>
<tr>
<td width="46.89%" align="center" valign="middle"><a href="assets/figures/graphical-abstract.png"><img src="assets/figures/graphical-abstract-aligned.png" width="100%" alt="Output-derived supervision and the proposed input-derived target"></a></td>
<td width="53.11%" align="center" valign="middle"><a href="assets/figures/architecture.png"><img src="assets/figures/architecture-aligned.png" width="100%" alt="Three-scale contribution estimation and source-weighted reconstruction"></a></td>
</tr>
<tr><th width="46.89%">Temporal slices · video methods</th><th width="53.11%">Contribution maps: Q and R</th></tr>
<tr>
<td width="46.89%" align="center" valign="middle"><a href="assets/figures/video-slices.png"><img src="assets/figures/video-slices.png" width="100%" alt="Matched central crops of the paper’s temporal slices, rotated 90 degrees, across five video methods and three datasets"></a></td>
<td width="53.11%" align="center" valign="middle"><a href="assets/figures/contribution.png"><img src="assets/figures/contribution-aligned.png" width="100%" alt="Input-derived targets Q and learned relative source contributions R"></a></td>
</tr>
</table>

## Quick start

Use Python 3.10+ and install a PyTorch build appropriate for your device.

```bash
pip install -e .
python infer.py --visible demo/visible --infrared demo/infrared --output results/demo
```

The OIRC-Fuse weights load automatically from the three files in `weights/`.

Supply one frame directory per modality, with matching frames in the same order. The runner sorts filenames naturally and replicates boundary frames for the centered window. By default it uses the packaged OIRC-Fuse weights and restores visible chroma to the fused luminance. Output PNGs retain the visible-frame stems.

| Option | Effect |
| :--- | :--- |
| `--grayscale` | Write fused luminance. |
| `--device cpu` | Run inference on CPU. |
| `--checkpoint PATH` | Load a local checkpoint. |

## Training

Organize paired clips as `data/train/{visible,infrared}/<sequence>/` and `data/val/{visible,infrared}/<sequence>/`, or set the relative roots in the configuration. Use matching sequence names and frame order.

```bash
python train.py --config configs/train_oircfuse.yml
```

The default configuration starts a fresh run. Set `path.resume` to a checkpoint saved by the trainer to restore the training state.
