<h1 align="center">
  🫀 PIAD: Prior-Internalized Adaptive Decomposition of Motion-Semantic Layers in X-ray Coronary Angiography&nbsp;Videos
</h1>

<p align="center"><strong>🎉 AAAI 2027 · Research code</strong></p>

<p align="center">
  <img src="https://img.shields.io/badge/AAAI-2027-blue" alt="AAAI 2027">
</p>

<p align="center">
  Shuang Liang<sup>1</sup> · Zhicheng Liu<sup>1</sup> · Chunyi Yang<sup>1</sup> ·
  Tianliang Yao<sup>2,3</sup> · Yu Wang<sup>1</sup> · Peng Qi<sup>2,*</sup>
</p>

<p align="center">
  <a href="#-overview">🔍 Overview</a> ·
  <a href="#-downloads">📦 Downloads</a> ·
  <a href="#-usage">🚀 Usage</a> ·
  <a href="#-cite-piad">📜 Cite PIAD</a> ·
  <a href="#-related-publications-in-this-series">📚 Related papers</a> ·
  <a href="#-contact">📬 Contact</a>
</p>

<details>
<summary>🏛️ Author affiliations</summary>

1. School of Computer Science and Technology, Tongji University, Shanghai 200092, China.
2. Department of Control Science and Engineering, College of Electronic and Information Engineering, and Shanghai Institute of Intelligent Science and Technology, Tongji University, Shanghai 200092, China.
3. Department of Electronic Engineering, The Chinese University of Hong Kong, Hong Kong SAR 999077, China.

<sup>*</sup> Correspondence to Peng Qi at [pqi@tongji.edu.cn](mailto:pqi@tongji.edu.cn).

</details>

## 🔍 Overview

PIAD uses **Rigid–Soft–Fluid (RSF) decomposition** to separate motion in X-ray coronary angiography videos into three components. The rigid, soft, and fluid layers each represent a distinct physical process.

## 📦 Downloads

| Resource | Download | Access code | Reference |
| --- | --- | :---: | --- |
| 🎞️ X-ray coronary angiography video dataset | [`xca_dataset.zip`](https://pan.xunlei.com/s/VP7tq5Vf2n6K6zbeJJ3tLRdEA1?pwd=mc7k) | `mc7k` | [DeNVeR](https://ieeexplore.ieee.org/abstract/document/11094108) |
| 🧩 Segmentation model weights | [`models_config.zip`](https://pan.xunlei.com/s/VP7tpzfzd75aqaRkhc1fJEtWA1?pwd=er5v) | `er5v` | [SSCVS](https://ieeexplore.ieee.org/abstract/document/11488688) |

📁 Place both archives in `./../DeNVeR_in` relative to the repository root and extract them there.

## 🚀 Usage

### ⚙️ 1. Set up the Conda environment

🖥️ The experiments used an NVIDIA RTX 3090. PIAD also supports parallel execution on multiple GPUs.

```bash
conda create --file environment.yml
source activate denver
```

### ▶️ 2. Run video decomposition

Experiment based on PIAD method:

```bash
python -m nir.inference
```

### ▶️ 3. Ablation experiment


```bash
python -m nir.inference without_SPI
python -m nir.inference without_DCA

python -m nir.inference without_Fluid
python -m nir.inference without_Soft

python -m nir.inference without_DynPrior
python -m nir.inference without_LogMSE

python -m nir.inference without_FastUpdate
python -m nir.inference without_Smooth-a
```

### 📊 4. Evaluate the results

```bash
python -m analysis.ana3
```

<!-- python test.py -->

#### 5. Experimental results

This is the vascular segmentation result used to calculate various indicators in the paper:
[[ExperimentalResults](https://pan.xunlei.com/s/VP7v0f6r0EnUhyrlt8WOpETSA1?pwd=2ed7)].   

## 🧱 Baseline

PIAD uses [*DeNVeR: Deformable Neural Vessel Representations for Unsupervised Video Vessel Segmentation*](https://ieeexplore.ieee.org/abstract/document/11094108) (CVPR 2025) as its baseline.

## 📬 Contact

If you are interested in our work, please feel free to contact us:

- 📧 [tlyao@link.cuhk.edu.hk](mailto:tlyao@link.cuhk.edu.hk)
- 📧 [2814255951@qq.com](mailto:2814255951@qq.com)
- 📧 [2411497@tongji.edu.cn](mailto:2411497@tongji.edu.cn)

## 📜 Cite PIAD

If you use PIAD in your research, please cite our AAAI 2027 paper.

```bibtex
@inproceedings{liang2027piad,
  author    = {Liang, Shuang and Liu, Zhicheng and Yang, Chunyi and
               Yao, Tianliang and Wang, Yu and Qi, Peng},
  title     = {{PIAD}: Prior-Internalized Adaptive Decomposition of Motion-Semantic
               Layers in {X-ray} Coronary Angiography Videos},
  booktitle = {Proceedings of the {AAAI} Conference on Artificial Intelligence},
  year      = {2027}
}
```

## 📚 Related publications in this series

### 🩻 Coronary vessel segmentation

[Self-Supervised X-Ray Coronary Angiography Segmentation with Vessel-Aware Synthesis Learning](https://ieeexplore.ieee.org/document/11488688)  
📰 *IEEE Journal of Biomedical and Health Informatics*

<details>
<summary>📋 BibTeX</summary>

```bibtex
@article{liang2026sscvs,
  author    = {Liang, Shuang and Liu, Zhicheng and Liu, Guangyuan and
               Yao, Tianliang and Yang, Chunyi and Qi, Peng},
  title     = {Self-Supervised {X-Ray} Coronary Angiography Segmentation with
               Vessel-Aware Synthesis Learning},
  journal   = {IEEE Journal of Biomedical and Health Informatics},
  year      = {2026},
  pages     = {1--11},
  doi       = {10.1109/JBHI.2026.3685986},
  note      = {Early access}
}
```

</details>

### 🤖 Image-guided robotic catheterization

[Hierarchical Learning Framework for Task-Level Autonomous Intraoperative Image-Guided Robotic Catheterization With In Vivo Validation](https://doi.org/10.1109/TRO.2026.3747246)  
📰 *IEEE Transactions on Robotics*

<details>
<summary>📋 BibTeX</summary>

```bibtex
@article{yao2026catheterization,
  author    = {Yao, Tianliang and Liu, Dong and Liu, Tao and
               Lu, Bo and Yuan, Yixuan and Seneviratne, Lakmal and
               Althoefer, Kaspar and Dai, Jian S. and Qi, Peng},
  title     = {Hierarchical Learning Framework for Task-Level Autonomous
               Intraoperative Image-Guided Robotic Catheterization With In Vivo
               Validation},
  journal   = {IEEE Transactions on Robotics},
  year      = {2026},
  volume    = {42},
  pages     = {4320--4339},
  doi       = {10.1109/TRO.2026.3747246}
}
```

</details>

### 🧠 Embodied intelligence in endovascular robotics

[Advancing Embodied Intelligence in Robotic-Assisted Endovascular Procedures: A Systematic Review of AI Solutions](https://doi.org/10.1109/RBME.2025.3641383)  
📰 *IEEE Reviews in Biomedical Engineering*

<details>
<summary>📋 BibTeX</summary>

```bibtex
@article{yao2026embodied,
  author    = {Yao, Tianliang and Lu, Bo and Kowarschik, Markus and
               Yuan, Yixuan and Zhao, Hubin and Ourselin, Sebastien and
               Althoefer, Kaspar and Ge, Junbo and Qi, Peng},
  title     = {Advancing Embodied Intelligence in Robotic-Assisted Endovascular
               Procedures: A Systematic Review of {AI} Solutions},
  journal   = {IEEE Reviews in Biomedical Engineering},
  year      = {2026},
  volume    = {19},
  pages     = {248--266},
  doi       = {10.1109/RBME.2025.3641383}
}
```

</details>
