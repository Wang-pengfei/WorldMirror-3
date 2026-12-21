<p align="center"><img src="assets/brand/institutions.png" width="820" alt="Tencent Hunyuan, Institute of Automation, Chinese Academy of Sciences, The Hong Kong Polytechnic University, Peking University"></p>

<h1 align="center">WorldMirror 3.0</h1>
<p align="center">Scalable and accurate 3D reconstruction from unordered images or streaming video</p>
<p align="center">We will open-source both <strong>WorldMirror 3</strong> and <strong>Delta3R</strong> in this repository.<br>A little ⭐ <strong>Star</strong> makes our day! Hit 👀 <strong>Watch</strong> to see what’s coming!</p>

<table>
  <tr>
    <td width="50%" align="center"><span class="model-heading"><span class="method"><img src="assets/brand/worldmirror3.svg" width="26" height="26" align="absmiddle" alt=""> <strong>Bidirectional</strong></span> <span>(WorldMirror&nbsp;3)</span></span></td>
    <td width="50%" align="center"><span class="model-heading"><span class="method"><img src="assets/brand/delta3r.svg" width="26" height="26" align="absmiddle" alt=""> <strong>AutoRegressive</strong></span> <span>(Delta3R)</span></span></td>
  </tr>
  <tr>
    <td align="center"><strong>Unordered Multi-view Input</strong></td>
    <td align="center"><strong>Streaming Video Input</strong></td>
  </tr>
  <tr>
    <td align="center"><a href="https://wang-pengfei.github.io/WorldMirror3_page/"><img src="assets/buttons/worldmirror3-project.svg" alt="Project Page" height="34"></a> <a href="https://arxiv.org/abs/2612.30758"><img src="assets/buttons/worldmirror3-paper.svg" alt="WorldMirror 3 on arXiv" height="34"></a> <img src="assets/buttons/worldmirror3-model.svg" alt="Model (not yet available)" height="34"></td>
    <td align="center"><a href="https://dekuliutesla.github.io/delta3r.github.io/"><img src="assets/buttons/delta3r-project.svg" alt="Project Page" height="34"></a> <a href="https://arxiv.org/abs/2612.31363"><img src="assets/buttons/delta3r-paper.svg" alt="Delta3R on arXiv" height="34"></a> <img src="assets/buttons/delta3r-model.svg" alt="Model (not yet available)" height="34"></td>
  </tr>
  <tr>
    <td align="center" valign="middle"><a href="https://wang-pengfei.github.io/WorldMirror3_page/#architecture"><img src="assets/worldmirror3.svg" width="339" alt="Cross-view reasoning" title="View the full architecture on the project page"></a></td>
    <td align="center" valign="middle"><a href="https://dekuliutesla.github.io/delta3r.github.io/#architecture"><img src="assets/delta3r.svg" width="339" alt="Causal memory update" title="View the full architecture on the project page"></a></td>
  </tr>
  <tr>
    <td valign="top">WorldMirror 3 uses early camera and depth estimates to find patches that are close in 3D across views. This lets the model reconstruct large scenes in a single forward pass.</td>
    <td valign="top">Delta3R matches each new frame to recent views and initial anchors. It updates a fixed-size memory once per frame to retain geometric cues beyond the local window.</td>
  </tr>
<tr><td align="center" valign="top"><strong>WorldMirror 3</strong><br><a href="https://wang-pengfei.github.io/WorldMirror3_page/#results"><img width="100%" src="assets/worldmirror3-radar.svg" alt="WorldMirror 3 six-axis benchmark"></a></td><td align="center" valign="top"><strong>Delta3R · Direct</strong><br><a href="https://dekuliutesla.github.io/delta3r.github.io/#results"><img width="100%" src="assets/delta3r-radar.svg" alt="Delta3R six-axis benchmark"></a></td></tr>
</table>

<p align="center"><sub>Ranges run from center to edge. Farther out is better. Open lines show partial results. Each chart uses its own metrics.</sub></p>

<p align="center">Curious about more details about our methods and results? Check out our <strong>project pages</strong> and <strong>papers</strong>!&nbsp;😊</p>

## Citation

If you use WorldMirror 3 or Delta3R in your research, please cite the corresponding paper.

### WorldMirror 3

```bibtex
@misc{wang2026worldmirror3scalablefeedforward,
  title={WorldMirror 3: Scalable Feed-Forward 3D Reconstruction with Geometry-Aware Sparse Attention},
  author={Pengfei Wang and Zhenwei Wang and Yijia Guo and Yang Liu and Hao Yu and Junta Wu and Penghao Zhao and Jinhao Zhang and Tengfei Wang and Lei Zhang and Chunchao Guo},
  year={2026},
  eprint={2612.30758},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.30758},
}
```

### Delta3R

```bibtex
@misc{liu2026delta3rdeltamemorystreaming,
  title={Delta3R: Delta Memory for Streaming 3D Reconstruction},
  author={Yang Liu and Zhenwei Wang and Yijia Guo and Pengfei Wang and Chenjie Cao and Junta Wu and Penghao Zhao and Jinhao Zhang and Junran Peng and Tengfei Wang and Chunchao Guo and Zhaoxiang Zhang},
  year={2026},
  eprint={2612.31363},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.31363},
}
```
