import numpy as np
import matplotlib.pyplot as plt

# 1. 设置数据维度和数值
labels = ['Dimension 1', 'Dimension 2', 'Dimension 3', 'Dimension 4', 'Dimension 5', 'Dimension 6']
stats = [7, 8, 6, 9, 7, 5]  # 对应六个方向的数值
num_vars = len(labels)

# 2. 计算角度并闭合多边形
angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
stats += stats[:1]
angles += angles[:1]

# 3. 创建画布
fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))

# 4. 画背景网格线
ax.set_theta_offset(np.pi / 2) # 设置顶点在正上方
ax.set_theta_direction(-1)     # 顺时针方向绘制

# 5. 绘制数据区域
ax.plot(angles, stats, color='#5D76CB', linewidth=2, linestyle='solid') # 外轮廓
ax.fill(angles, stats, color='#5D76CB', alpha=0.25)                      # 填充颜色

# 6. 绘制坐标轴及末端箭头
for angle in angles[:-1]:
    # 绘制从中心向外的直线
    ax.annotate('', xy=(angle, 10), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color='#5D76CB', lw=1.5))

# 7. 整理刻度和标签
ax.set_yticklabels([]) # 隐藏圈上的数字刻度
plt.xticks(angles[:-1], labels, color='grey', size=10)

# 移除极坐标最外圈的圆形线框
ax.spines['polar'].set_visible(False)

plt.show()