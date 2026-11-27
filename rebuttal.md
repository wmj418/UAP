By Reviewer wsp2

Major Weekness:m

1.Paper's claim, "Traditional data-free UAPs rely on a single prior (P1), which limits feature diversity and leads to irregular and less structured UAPs," 
may not be very accurate. Visualizations in Figure 10 do not appear to support this claim. Does the paper use any quantitative measures to assess this?
1.论文中的说法：“传统的无数据 UAP 依赖单一先验（P1），这限制了特征多样性，并导致生成的 UAP 不规则、结构性较差”，这一点可能不够准确。
图 10 中的可视化结果似乎并不能很好地支持这一论断。论文是否使用了任何定量指标来对此进行评估？

回答： 感谢审稿人的宝贵意见。我们在此说明，我们的结论由附录中图10和图11所提供的一致性定性证据支持。图10展示了UAP在迭代过程中的整体纹理演化轨迹，
可以观察到初始阶段的不规则区域逐渐演化为更加规则且具有结构性的纹理模式。该现象在附录图11中得到进一步验证，图11从攻击性能角度对不同迭代阶段的UAP进行了对比分析。
通过联合分析图10与图11可以发现，随着扰动从不规则模式逐步转变为结构化纹理，其攻击成功率（ASR）持续提升，表明结构化纹理的形成与攻击性能之间存在明显的相关性。
此外，我们的方法在收敛到结构化模式方面表现出更高的效率。例如，在部分模型（如VGG16）上，在优化早期阶段即可观察到较为规则的纹理结构，体现出更快的收敛速度。
进一步地，与PSP-UAP相比，我们方法从初始到最终UAP的纹理变化幅度更小（见图10），表明其优化过程更加稳定，结构演化更加平滑。这一现象也与审稿人yRcD所指出的观察一致，
即我们的方法能够更快地收敛到具有结构性的扰动模式。 为了对纹理演化过程进行更加定量的分析，
我们采用多种相似性指标（包括 cosine 相似度、L2 距离、SSIM、频域相似性（FFT）以及 LPIPS 感知相似性）来度量初始扰动与最终扰动之间的差异。
同时，为了更精细地刻画扰动的局部结构性，我们将 UAP 划分为多个块，分别计算各块之间的结构和感知相似性，从而从全局与局部两个层面全面量化扰动的演化规律。
这些定量分析进一步验证了我们方法在纹理收敛性和结构演化稳定性上的优势。

We thank the reviewer for the valuable comments. Appendix Figures 10 and 11 provide consistent qualitative evidence: 
UAP textures evolve from irregular to structured patterns, with attack performance improving across iterations, consistent with Reviewer yRcD’s observation.
To quantify this evolution, we compute Cosine similarity and LPIPS between initial and final perturbations.
UAPs are split into 4 blocks, and pairwise averages of LPIPS measure local structural and perceptual similarity.
These analyses confirm our method’s advantages in texture convergence and structural stability.
UAP Similarity (Iter 400 vs Final) Across Models

| Model      | Method     | Cosine | L2 Dist | SSIM  | FFT Cos | LPIPS |
|------------|-----------|-------|---------|-------|--------|-------|
| AlexNet    | PSP-UAP   | 0.271 | 18.088 | 0.265 | 0.871  | 0.337 |
|            | HPSR-PSP  | 0.395 | 16.528 | 0.381 | 0.881  | 0.327 |
| VGG16      | PSP-UAP   | 0.558 | 13.950 | 0.551 | 0.897  | 0.169 |
|            | HPSR-PSP  | 0.651 | 12.393 | 0.648 | 0.910  | 0.063 |
| VGG19      | PSP-UAP   | 0.412 | 16.116 | 0.413 | 0.885  | 0.224 |
|            | HPSR-PSP  | 0.663 | 12.170 | 0.657 | 0.913  | 0.070 |
| ResNet152  | PSP-UAP   | 0.321 | 16.756 | 0.311 | 0.879  | 0.244 |
|            | HPSR-PSP  | 0.370 | 16.366 | 0.348 | 0.885  | 0.166 |
| GoogLeNet  | PSP-UAP   | 0.506 | 14.594 | 0.500 | 0.892  | 0.081 |
|            | HPSR-PSP  | 0.558 | 13.960 | 0.550 | 0.893  | 0.073 |

UAP Block-level Similarity (LPIPS, Iter 400 vs Final)

| Model      | Method     | Iter 400 | Final  |
|----------- |----------- |----------|--------|
| AlexNet    | PSP-UAP    | 0.5439   | 0.3511 |
|           | HPSR-PSP   | 0.5303   | 0.3247 |
| VGG16      | PSP-UAP    | 0.2724   | 0.2659 |
|           | HPSR-PSP   | 0.2069   | 0.2023 |
| VGG19      | PSP-UAP    | 0.2479   | 0.2313 |
|           | HPSR-PSP   | 0.1717   | 0.1564 |
| ResNet152  | PSP-UAP    | 0.3414   | 0.2420 |
|           | HPSR-PSP   | 0.2798   | 0.2379 |
| GoogLeNet  | PSP-UAP    | 0.2213   | 0.2051 |
|           | HPSR-PSP   | 0.2056   | 0.1959 |

2.The experimental section in the main paper content does not mention the nature or the number of priors (K) considered (I double checked;
I hope that I didn't miss it). The number of grade neighbors (M) is also important. Without that, it is difficult to assess the results presented in Tables 1 and 2.
Earlier sections of the paper mention Gaussian, Jigsaw, and Perlin priors. Authors should clarify which among these (or more) are considered in the proposed algorithm.

感谢审稿人的指正。我们在本文实验中默认使用三种先验，即高斯先验（Gaussian）、拼图先验（Jigsaw）和Perlin噪声先验（Perlin），因此对应的先验数量为K=3。
这三种先验在方法部分已有介绍，但我们同意实验部分未明确说明，可能会造成理解上的不便，后续将进行补充说明。
关于邻域采样个数，我们在 4.4 节 “Comparison of Neighborhood Sampling Strategies” 中已有说明。
在当前实验中，我们采用单个邻域点，即M=1，该设置主要是为了在保证攻击性能的同时控制计算开销。
此外，我们在附录表 7 中比较了先验数量对自适应混合先验策略的影响（Table 7. Effect of the number of priors in the adaptive hybrid-prior strategy），
其中展示了使用 HP（三种先验：Gaussian、Jigsaw、Perlin）与 HMP（增加 Voronoi-Jigsaw 共四种先验）生成的 UAP 的欺骗率差异。

We thank the reviewer for the comment. In our experiments, we use three priors by default: Gaussian, Jigsaw, and Perlin ($K$=3).
We agree that the prior information was not explicitly stated in the Experimental section, whereas the number of neighborhood samples (M) has already been described in Section 4.4,
“Comparison of Neighborhood Sampling Strategies.” In the current experiments, we use a single neighborhood point (M=1) to balance attack performance and computational cost. 
All results reported in Tables 1 and 2 are based on this unified setting (K=3,M=1). 
The effect of the number of priors is further analyzed in Appendix Table 7, comparing HP (three priors) and HMP (four priors, adding Voronoi-Jigsaw).

3.Main weakness: The proposed method is computationally very demanding - Multiple priors (K), multiple gradient neighbors (M), etc. 
The gains obtained by the proposed algorithm over the best baseline method (<2%, except for the ResNet) seem relatively small (especially given the complexity of the proposed method). 
The results in the case of blackbox attack (Table 2) do not demonstrate very great improvements over the best baseline 
(except for the basic classifiers - AlexNet and VGG 16, the average gains are only about 2%).

引入多先验（K）和邻域采样（ M）确实增加了计算开销，但与 PSP-UAP 等方法需要对每种先验独立优化不同，我们的方法在统一框架下联合优化多种先验，仅需一次训练即可完成先验融合，从而避免重复训练的额外开销。
同时，本领域主要关注多个代理模型的平均 ASR，因此约 1–2% 的提升是有意义的。附录表 4、表 5 展示了更多代理模型的实验结果，附录表 8 则表明在扰动预算较小的情况下，我们的方法仍保持优越性能。

We thank the reviewer for the comment. Introducing multiple priors (K) and neighborhood samples (M) increases computational cost; 
however, unlike PSP-UAP, our method jointly optimizes all priors in a single training process, avoiding repeated optimization. 
Importantly, the field focuses on average ASR over multiple surrogate models, so an improvement of around 1–2% is considered meaningful.
As shown in Appendix Tables 4, 5, and 8, our method maintains strong performance across additional models and even under smaller perturbation budgets.

4.The curriculum learning block in the overview figure (Fig. 2) is not discussed in the paper.

感谢审稿人的指正。我们的方法是 plug-and-play，课程学习模块原本属于 PSP-UAP 和 TRM-UAP。在 HPSR-PSP 和 HPSR-TRM 中，我们保留了该模块以更好地展示方法的有效性，
而其他基线方法中并未使用该模块。我们已在修订稿中对此进行了说明。

回复:
We thank the reviewer for the comment. Our method is plug-and-play, and the curriculum learning module is originally part of PSP-UAP and TRM-UAP. 
In HPSR-PSP and HPSR-TRM, we retained it to better demonstrate the effectiveness of our approach, while it is not applied to HPSR-GD. 
We have revised the manuscript to clarify this.

5.The paper makes the following claim: "Traditional data-free UAPs rely on a single prior (P1), which limits feature diversity and leads to irregular and less structured UAPs.
" Why should a UAP have regular and structured patterns to fool the CNN classifiers? If it has something to do with the basic operation of the CNN classifiers, the convolution,
how does the proposed method work with other classifiers, e.g., ViT?

现有 data-free UAP 方法主要针对 CNN 设计，依赖卷积特征的层级结构。将其直接迁移到 ViT 在技术上并非易事，我们尝试通过最大化 MLP 层激活来适配，但攻击成功率仅 10%–20%，表明针对自注意力机制的 UAP 设计仍需作为后续工作探索。

回答：Existing data-free UAP methods are primarily designed for CNNs, relying on the hierarchical structure of convolutional features. 
Directly transferring them to ViTs is technically non-trivial. We attempted to adapt them by maximizing the activations of MLP layers, 
but the attack success rate was only 10%–20%, indicating that designing UAPs specifically for self-attention mechanisms remains a topic for future work.

6.Lines 301-308 (left column) describe Figure 4 as it is observed in the case of an actual experiment. However, it appears to be a mere illustration. Authors can clarify.


7.Why are the medium difficulty samples more evenly spread across feature regions and tend to induce smoother decision boundaries?
8.The illustration in Figure 3: is it a low-dim projection of an actual experiment (no information is provided either in the caption or the corresponding section) or a mere illustration?
7和8一起回复


We thank the reviewer for the comment. Figure~3 presents a low-dimensional projection (via t-SNE) of actual experimental data, not a mere illustration. 
Samples are categorized by the KL deviation induced by UAP into three difficulty levels: easy, medium, and hard. 
Medium-difficulty samples cover more intermediate regions in the feature space.
Mechanistically, let the model output be $f(x)$ for sample $x$, and $\delta$ the UAP perturbation. Using a first-order Taylor expansion:

\[
f(x + \delta) \approx f(x) + \nabla_x f(x)^\top \delta + \frac{1}{2} \delta^\top H(x) \delta,
\]

where $\nabla_x f(x)$ is the gradient and $H(x)$ the Hessian. Define the perturbation-induced change as

\[
\Delta f = f(x + \delta) - f(x).
\]

The signal-to-noise ratio (SNR) can be approximated by

\[
\text{SNR} \sim \frac{\|\Delta f\|}{\|\delta\|}.
\]

Based on the gradient magnitude and Hessian, the SNR of different difficulty samples can be analyzed as follows:

\begin{itemize}
    \item \textbf{Easy samples:} $\|\nabla f\|$ is large $\Rightarrow \Delta f$ large $\Rightarrow$ SNR high.
    \item \textbf{Hard samples:} $\|\nabla f\|$ is small $\Rightarrow \Delta f$ small $\Rightarrow$ SNR high (signal weak but perturbation weak).
    \item \textbf{Medium samples:} $\|\nabla f\|$ moderate, $H(x)$ small $\Rightarrow \Delta f$ moderate but evenly distributed $\Rightarrow$ perturbation more "dispersed" $\Rightarrow$ SNR effectively reduced.
\end{itemize}

Thus, medium-difficulty samples are more evenly affected by the UAP, producing smoother and more stable decision boundaries.

9.How does the proposed gradient neighbors strategy, which is based on the previous iteration gradients, compare to using momentum (or a variant of it)? In other words, 
when we craft the UAP using a momentum variant of SGD, how does random sampling compare to the gradient neighbors?

回复：Thank you for the comment. Our gradient neighbors strategy is fundamentally different from momentum. 
While momentum smooths updates using historical gradients and may accelerate convergence, it does not explicitly improve attack success rate. 
In contrast, our method constructs neighbors along the previous gradient to penalize sharp changes and promote smoothness, 
directly targeting the loss landscape’s sharpness. As shown in Appendix Fig.18, gradient-guided neighbors outperform random-noise sampling in reducing sharpness and enhancing UAP effectiveness.