# -
demo 
下面按你验收目标的三类需求，给出**可直接复用的 GitHub 开源代码框架**清单（尽量选“框架型/可改造”而不是单个 demo）。同时我也会说明：它更适合你做的**暗光+遮挡+稀疏异常人员**的哪一部分（单类学习、跨模态融合、语义+频谱）。

---

## 1) 单模态（RGB）异常识别框架（适合先做 RGB 正常人建模）
### A. 视频异常检测（VAD，正常行为建模→异常得分）
- NSVAD（视频异常检测框架）
  - https://github.com/fdjingliu/NSVAD  
  - 适用：监控/视频流里学习正常模式，输出异常分数；可改造为边境监控的异常人员/异常行为候选发现。

- VideoAnomalyDetection.pytorch（ConvLSTM AutoEncoder 类传统 VAD baseline）
  - https://github.com/kimphys/VideoAnomalyDetection.pytorch  
  - 适用：作为“可跑通的基线”；便于你快速构建论文对比实验。

- AnomalyDetectionCVPR2018-Pytorch（早期经典 MIL/异常检测实现）
  - https://github.com/ekosman/AnomalyDetectionCVPR2018-Pytorch  
  - 适用：经典工作复现，方便写 related work 与 baseline。

- Awesome Video Anomaly Detection（综述型代码索引，便于你继续扩展）
  - https://github.com/vt-le/Video-Anomaly-Detection  

### B. 图像异常检测（工业/通用一类学习，可迁移到人体局部异常）
如果你是“单帧图像”异常（例如遮挡、暗光下的异常人员外观），建议直接用成熟异常检测库：
- anomaly detection toolbox（综合库，涵盖多种 one-class/无监督异常检测）
  - https://github.com/nevinbaiju/anomaly-detection  
  - 适用：快速比较多种方法；但你可能需要把输入改成检测到的人体 ROI 或人体分割区域。

---

## 2) 可见光 + 热红外（RGB-T）融合相关框架（适合暗光场景的人员感知）
你这里的关键是：热红外在暗光下更稳，RGB 提供纹理语义。现实路径通常是：
- 先做 RGB-T 目标检测/人体检测（得到更可靠的人体候选框/分割）
- 再在候选 ROI 上做 one-class 异常识别（正常人建模）

### A. RGB-T 检测与融合（给你“频谱/热模态+语义”输入的基础）
- RGBT-detection（RGB+Thermal 目标检测研究代码集合/入口）
  - https://github.com/aimerykong/RGBT-detection  
  - 适用：构建暗光下行人/人员检测主干，后续把“异常识别”接在检测器后面。

- Awesome-RGBT-Fusion（RGB-T 融合、数据集、方法汇总）
  - https://github.com/yuanmaoxun/Awesome-RGBT-Fusion  
  - 适用：快速定位近期 RGB-T 融合/检测/显著性等开源实现与数据集（强烈建议用来扩展文献与代码）。

- Awesome-RGBT（更综合的 RGB-T 任务整理）
  - https://github.com/VisionVerse/Awesome-RGBT  

### B. 可见光-热红外“人”相关跨模态表征（可用于异常识别的表征学习）
- Visible-Thermal-Person-Re-Identification（可见光-热红外跨模态行人 ReID）
  - https://github.com/mangye16/Visible-Thermal-Person-Re-Identification  
  - 适用：学习跨模态一致的人体表征。你可以把它当作“语义表征 backbone”，再在表征空间做 one-class/异常评分。

---

## 3) 频谱 + 语义融合（你说的可见光+热红外融合，并显式考虑语义与频谱）
这里我建议把“频谱”和“语义”落到工程上可操作的定义：
- 频谱：热红外强度/温度分布、或多光谱/红外通道
- 语义：人体检测/人体分割/姿态/部位语义（mask、关键点、人体属性）

### A. 用基础模型把语义提出来，再做融合与异常（更符合稀疏标注）
- DIAL：遥感语义分割的交互式+主动学习（思路可迁移到你的人机协同标注/稀疏标注）
  - https://arxiv.org/abs/2201.01047  
  - 适用：如果你论文里要写“如何降低标注成本/如何交互式纠错”，这条路线有参考价值。

### B. 融合+检测（先强语义，再做异常）
- IRFS（Information Fusion 2023，红外-可见光融合并结合显著/检测）
  - https://github.com/wdhudiekou/IRFS  
  - 适用：作为“融合模块/融合网络”的候选，提升暗光与遮挡下的可见性，再接异常识别。

### C. 多传感器异常检测（更贴近你要的“异常对象”概念）
- MulSen-AD（Multi-Sensor Object Anomaly Detection，CVPR 2025 方向）
  - 入口信息（可能需要你进一步确认其代码仓库是否公开）：https://cvpr.thecvf.com/virtual/2025/poster/33045  
  - 适用：如果你后续需要扩展到更多传感器或想强调多模态异常检测的学术定位。

---

## 我建议你项目最稳的落地路线（对应验收论文）
1) **RGB-T 人员检测/分割（语义）**：用 RGB-T detection 框架得到人体候选与 mask  
2) **正常人 one-class 建模（异常检测）**：在人体 ROI/mask 上训练（正常人）表征模型 + 异常评分  
3) **遮挡与暗光增强**：热红外提供鲁棒性，RGB 提供身份/服饰纹理；可引入 ReID 表征做跨模态对齐  
4) 若必须写“频谱+语义融合”：把热红外作为频谱通道，人体 mask/关键点作为语义约束，做特征级融合 + 异常评分头

---

### 为了给你下一步筛到“最适合你数据”的 3 套框架
我需要你补充两点（越具体越能精准匹配）：
1) 你的数据是 **视频流** 还是 **单帧图像**？（有无时间维度很关键）  
2) 热红外是 **对齐好的双目同步（RGB-T paired）**，还是各自独立/有偏移？（决定能否做像素级融合或只能做特征级融合）
